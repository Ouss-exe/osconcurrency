"""Pure-stdlib client for local LLMs (Ollama and local OpenAI-compatible servers).

Zero external packages, zero cloud requests, and zero API keys:
- Auto-discovers Ollama (`http://127.0.0.1:11434`) and optional local
  OpenAI-compatible servers such as LM Studio / llama.cpp (`http://127.0.0.1:1234`)
  using fast sub-second socket + HTTP probes so startup NEVER hangs.
- Ranks available local models by speed and instruction-following quality.
- Injects retrieved OS knowledge snippets and live simulation telemetry into the
  system prompt and parses optional `<<<ACTIONS>>>[...]<<<END_ACTIONS>>>` blocks.
- Raises clean typed exceptions on timeout/disconnect so `LocalAssistant` falls
  back seamlessly to the Built-in Local Offline Engine.
"""

from __future__ import annotations

import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional

from ai.actions import ActionSpec, SUPPORTED_ACTIONS, normalize_action_name


DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OPENAI_LOCAL_URL = "http://127.0.0.1:1234"
DEFAULT_PROBE_TIMEOUT = 0.8
DEFAULT_CHAT_TIMEOUT = 22.0

ACTIONS_START_TAG = "<<<ACTIONS>>>"
ACTIONS_END_TAG = "<<<END_ACTIONS>>>"

# Preference order for local models (smaller, fast, instruction-tuned models first).
PREFERRED_MODEL_PATTERNS: tuple[str, ...] = (
    "qwen2.5:3b",
    "qwen2.5:1.5b",
    "qwen2.5:7b",
    "llama3.2:3b",
    "llama3.2:1b",
    "gemma2:2b",
    "phi3:mini",
    "phi3",
    "mistral",
    "llama3.1",
    "llama3",
    "qwen2.5",
    "gemma2",
    "gemma",
)

SETUP_INSTRUCTIONS = (
    "100% local & zero API keys! The Built-in Local Engine works immediately offline.\n"
    "Optional local LLM upgrade via Ollama:\n"
    "  1. Install Ollama from https://ollama.com\n"
    "  2. Run: ollama pull qwen2.5:1.5b   (or: ollama pull qwen2.5:3b)\n"
    "  3. Click 'Detect Local Models' to connect automatically."
)

_ACTIONS_BLOCK_RE = re.compile(
    r"<<<ACTIONS>>>\s*(.*?)\s*<<<END_ACTIONS>>>",
    re.S | re.I,
)


# ---------------------------------------------------------------------------
# Exceptions & Dataclasses
# ---------------------------------------------------------------------------


class LocalLLMError(RuntimeError):
    """Base error raised when a local LLM server fails or returns bad data."""


class LocalLLMUnavailableError(LocalLLMError):
    """Raised when no local LLM server is reachable or no model is loaded."""


class LocalLLMTimeoutError(LocalLLMError):
    """Raised when a local LLM request exceeds its socket/HTTP timeout."""


@dataclass(frozen=True)
class LocalLLMStatus:
    """Snapshot of discovered local LLM availability and models."""

    available: bool
    provider: str  # "ollama", "openai_local", or "offline"
    endpoint: str
    models: tuple[str, ...]
    recommended_model: Optional[str]
    error: Optional[str] = None


@dataclass(frozen=True)
class LLMGenerationResult:
    """Parsed reply + optional structured actions returned by a local LLM."""

    text: str
    actions: tuple[ActionSpec, ...]
    model: str
    provider: str


# ---------------------------------------------------------------------------
# Model Ranking & Structured Action Parsing
# ---------------------------------------------------------------------------


def rank_local_models(models: list[str]) -> list[str]:
    """Sort available local model tags, preferring fast instruction-tuned models."""
    deduped = list(dict.fromkeys(m.strip() for m in models if m and m.strip()))

    def _score(model_name: str) -> tuple[int, int, str]:
        low = model_name.lower()
        for rank, pattern in enumerate(PREFERRED_MODEL_PATTERNS):
            if low == pattern or low.startswith(pattern + "-") or pattern in low:
                # Prefer exact prefix matches slightly over looser substring hits.
                exact_bonus = 0 if low.startswith(pattern) else 1
                return (rank, exact_bonus, low)
        return (len(PREFERRED_MODEL_PATTERNS) + 1, 0, low)

    return sorted(deduped, key=_score)


def extract_actions_block(raw_text: str) -> tuple[str, list[ActionSpec]]:
    """Extract and strip `<<<ACTIONS>>>[...]<<<END_ACTIONS>>>` from LLM output.

    Always returns clean human-facing text with the structured action block
    removed, plus a list of validated `ActionSpec` instances.
    """
    if not raw_text:
        return "", []

    actions: list[ActionSpec] = []
    matches = list(_ACTIONS_BLOCK_RE.finditer(raw_text))
    for m in matches:
        payload = m.group(1).strip()
        # Strip optional markdown code fences inside the action block.
        payload = re.sub(r"^```(?:json)?\s*", "", payload, flags=re.I)
        payload = re.sub(r"\s*```$", "", payload)
        # Tolerate trailing commas before ] or }
        payload = re.sub(r",\s*([\]}])", r"\1", payload)
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            parsed = [parsed]
        if not isinstance(parsed, list):
            continue
        for item in parsed:
            if not isinstance(item, dict):
                continue
            canonical = normalize_action_name(str(item.get("action", "")))
            if canonical is None:
                continue
            raw_params = item.get("params", {})
            params = raw_params if isinstance(raw_params, dict) else {}
            actions.append(ActionSpec(action=canonical, params=dict(params)))

    cleaned = _ACTIONS_BLOCK_RE.sub("", raw_text)
    # Also strip any dangling partial tag if a tiny model hit token limit early.
    cleaned = re.sub(r"<<<ACTIONS>>>.*$", "", cleaned, flags=re.S | re.I)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, actions


# ---------------------------------------------------------------------------
# Fast Sub-Second Local Discovery
# ---------------------------------------------------------------------------


def _tcp_port_open(base_url: str, timeout: float) -> bool:
    """Fast TCP socket check so closed localhost ports fail cleanly in <=timeout."""
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=min(0.45, max(0.1, timeout))):
            return True
    except OSError:
        return False


def _http_get_json(url: str, timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "OSConcurrencyVisualizer/1.0"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read().decode("utf-8", errors="replace")
        return json.loads(data)


def _http_post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "OSConcurrencyVisualizer/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read().decode("utf-8", errors="replace")
        return json.loads(data)


def discover_local_llm(
    ollama_url: str = DEFAULT_OLLAMA_URL,
    openai_local_url: str = DEFAULT_OPENAI_LOCAL_URL,
    timeout: float = DEFAULT_PROBE_TIMEOUT,
) -> LocalLLMStatus:
    """Probe Ollama first, then optional local OpenAI-compatible servers.

    Never raises network exceptions; returns `available=False, provider="offline"`
    fast when no local model server is running.
    """
    probe_timeout = max(0.15, min(float(timeout), 2.0))

    # 1. Probe Ollama (/api/tags)
    ollama_base = ollama_url.rstrip("/")
    if _tcp_port_open(ollama_base, probe_timeout):
        try:
            payload = _http_get_json(f"{ollama_base}/api/tags", timeout=probe_timeout)
            raw_models = [
                str(entry.get("name", ""))
                for entry in payload.get("models", [])
                if isinstance(entry, dict) and entry.get("name")
            ]
            ranked = rank_local_models(raw_models)
            if ranked:
                return LocalLLMStatus(
                    available=True,
                    provider="ollama",
                    endpoint=ollama_base,
                    models=tuple(ranked),
                    recommended_model=ranked[0],
                    error=None,
                )
            return LocalLLMStatus(
                available=False,
                provider="offline",
                endpoint=ollama_base,
                models=(),
                recommended_model=None,
                error="Ollama is running but no models are installed yet (run: ollama pull qwen2.5:1.5b).",
            )
        except Exception as exc:
            ollama_err = str(exc)
    else:
        ollama_err = "Ollama not detected on 127.0.0.1:11434"

    # 2. Probe local OpenAI-compatible server (/v1/models, e.g. LM Studio / llama.cpp)
    if openai_local_url:
        oai_base = openai_local_url.rstrip("/")
        if _tcp_port_open(oai_base, probe_timeout):
            try:
                payload = _http_get_json(f"{oai_base}/v1/models", timeout=probe_timeout)
                raw_models = [
                    str(entry.get("id", ""))
                    for entry in payload.get("data", [])
                    if isinstance(entry, dict) and entry.get("id")
                ]
                ranked = rank_local_models(raw_models)
                if ranked:
                    return LocalLLMStatus(
                        available=True,
                        provider="openai_local",
                        endpoint=oai_base,
                        models=tuple(ranked),
                        recommended_model=ranked[0],
                        error=None,
                    )
            except Exception:
                pass

    return LocalLLMStatus(
        available=False,
        provider="offline",
        endpoint="",
        models=(),
        recommended_model=None,
        error=ollama_err,
    )


# ---------------------------------------------------------------------------
# System Prompt Builder & LocalLLMClient
# ---------------------------------------------------------------------------


def _compact_telemetry_json(telemetry: dict[str, Any], max_chars: int = 1800) -> str:
    """Serialize telemetry to compact valid JSON, trimming fields structurally."""
    compact: dict[str, Any] = dict(telemetry) if isinstance(telemetry, dict) else {}

    def _dump(obj: dict[str, Any]) -> str:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

    serialized = _dump(compact)
    if len(serialized) <= max_chars:
        return serialized

    # 1. Trim recent_events progressively (5 -> 3 -> 1 -> 0)
    events = compact.get("recent_events")
    if isinstance(events, list):
        for keep_n in (5, 3, 1, 0):
            compact["recent_events"] = events[-keep_n:] if keep_n > 0 else []
            serialized = _dump(compact)
            if len(serialized) <= max_chars:
                return serialized

    # 2. Trim verbose per-process text fields while keeping state & blocking info
    procs = compact.get("processes")
    if isinstance(procs, list):
        trimmed_procs = []
        for p in procs:
            if isinstance(p, dict):
                trimmed_procs.append(
                    {
                        "pid": p.get("pid"),
                        "role": p.get("role"),
                        "state": p.get("state"),
                        "in_cs": p.get("in_critical_section"),
                        "blocked_on": p.get("blocked_on"),
                        "pc": p.get("pc"),
                        "paused": p.get("paused"),
                        "deadlocked": p.get("deadlocked"),
                        "conflict": p.get("conflict"),
                    }
                )
        compact["processes"] = trimmed_procs
        serialized = _dump(compact)
        if len(serialized) <= max_chars:
            return serialized

    # 3. Further compact semaphore details and alert_banner if still over budget
    sems = compact.get("semaphores")
    if isinstance(sems, dict):
        compact["semaphores"] = {
            name: {
                "value": s.get("value"),
                "waiting": s.get("waiting_queue", []),
                "holder": s.get("holder_id"),
                "disabled": s.get("disabled", False),
            }
            for name, s in sems.items()
            if isinstance(s, dict)
        }
        serialized = _dump(compact)
        if len(serialized) <= max_chars:
            return serialized

    if isinstance(compact.get("alert_banner"), str) and len(compact["alert_banner"]) > 160:
        compact["alert_banner"] = compact["alert_banner"][:157] + "..."
        serialized = _dump(compact)
        if len(serialized) <= max_chars:
            return serialized

    # 4. Final structural fallback: keep high-level core metrics & queues only
    minimal = {
        "step": compact.get("step"),
        "scenario": compact.get("scenario"),
        "active_pid": compact.get("active_pid"),
        "ready_queue": compact.get("ready_queue", []),
        "buffer_occupancy": compact.get("buffer_occupancy"),
        "buffer_capacity": compact.get("buffer_capacity"),
        "semaphores": compact.get("semaphores", {}),
        "metrics": compact.get("metrics", {}),
        "alert_banner": compact.get("alert_banner"),
    }
    return _dump(minimal)


def build_system_prompt(kb_context: str, telemetry: dict[str, Any]) -> str:
    """Build a focused, grounded system prompt for local OS tutoring + control."""
    allowed_actions = ", ".join(sorted(SUPPORTED_ACTIONS))
    telemetry_json = _compact_telemetry_json(telemetry, max_chars=1800)

    kb_section = kb_context.strip() if kb_context else "(No additional KB snippets.)"
    return (
        "You are the built-in local Operating Systems Concurrency Tutor & Visualizer "
        "Controller for the OS Concurrency Visualizer desktop app (Producer-Consumer "
        "Bounded Buffer with Semaphores).\n\n"
        "THREAD COLOR KEY (Single-CPU Ready / Running / Blocked Model):\n"
        "- Green (RUNNING): The single active thread currently executing on the CPU "
        "(shows 'IN CS • LOCK' badge when inside the Critical Section).\n"
        "- Yellow (READY): Runnable threads waiting in the Ready Queue for the next CPU timeslice.\n"
        "- Red (BLOCKED): Threads blocked in a FIFO queue on 'empty', 'full', or 'mutex', "
        "or manually paused / deadlocked. (Race conflicts are flagged separately as conflict=true.)\n\n"
        "GROUNDING RULES:\n"
        "- Be concise, accurate, and clear (2-6 sentences or crisp bullet points).\n"
        "- Cite exact live step, active_pid, ready_queue, thread IDs, semaphore values, and buffer occupancy from LIVE_TELEMETRY when explaining current behavior.\n"
        "- ONLY emit a structured action block when the user explicitly asks to control the simulation, speeds, threads, buffer, scenario, camera/zoom, theme, or inspector tab.\n"
        "- NEVER emit actions for pure conceptual or diagnostic questions (e.g., 'What is deadlock?', 'Why is P1 red?', 'Why is P2 yellow?').\n\n"
        f"OPTIONAL ACTION BLOCK FORMAT (put at the very end ONLY when controlling the app):\n"
        f"{ACTIONS_START_TAG}[{{\"action\": \"...\", \"params\": {{...}}}}]{ACTIONS_END_TAG}\n"
        f"Allowed action names: {allowed_actions}\n\n"
        f"REFERENCE_KNOWLEDGE:\n{kb_section}\n\n"
        f"LIVE_TELEMETRY:\n{telemetry_json}"
    )


class LocalLLMClient:
    """Thin pure-stdlib client for Ollama and local OpenAI-compatible servers."""

    def __init__(
        self,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        openai_local_url: str = DEFAULT_OPENAI_LOCAL_URL,
        probe_timeout: float = DEFAULT_PROBE_TIMEOUT,
        chat_timeout: float = DEFAULT_CHAT_TIMEOUT,
    ) -> None:
        self.ollama_url = ollama_url.rstrip("/")
        self.openai_local_url = openai_local_url.rstrip("/") if openai_local_url else ""
        self.probe_timeout = probe_timeout
        self.chat_timeout = chat_timeout
        self.status: LocalLLMStatus = LocalLLMStatus(
            available=False,
            provider="offline",
            endpoint="",
            models=(),
            recommended_model=None,
            error="Not probed yet",
        )

    def discover(self) -> LocalLLMStatus:
        """Probe localhost for Ollama or an OpenAI-compatible local LLM server."""
        self.status = discover_local_llm(
            ollama_url=self.ollama_url,
            openai_local_url=self.openai_local_url,
            timeout=self.probe_timeout,
        )
        return self.status

    def chat(
        self,
        model: str,
        user_message: str,
        kb_context: str,
        telemetry: dict[str, Any],
        history: Optional[list[dict[str, str]]] = None,
    ) -> LLMGenerationResult:
        """Send a chat completion request to the detected local LLM server."""
        if not self.status.available or not self.status.endpoint:
            raise LocalLLMUnavailableError("No local LLM server is currently available.")

        system_prompt = build_system_prompt(kb_context=kb_context, telemetry=telemetry)
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history:
            for msg in history[-6:]:
                role = msg.get("role")
                content = msg.get("content")
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": str(content)})
        messages.append({"role": "user", "content": user_message})

        if self.status.provider == "ollama":
            raw_text = self._chat_ollama(model=model, messages=messages)
        elif self.status.provider == "openai_local":
            raw_text = self._chat_openai_local(model=model, messages=messages)
        else:
            raise LocalLLMUnavailableError(f"Unsupported local provider: {self.status.provider}")

        cleaned_text, actions = extract_actions_block(raw_text)
        return LLMGenerationResult(
            text=cleaned_text,
            actions=tuple(actions),
            model=model,
            provider=self.status.provider,
        )

    def _chat_ollama(self, model: str, messages: list[dict[str, str]]) -> str:
        url = f"{self.status.endpoint}/api/chat"
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.25,
                "num_predict": 420,
            },
        }
        try:
            data = _http_post_json(url, payload, timeout=self.chat_timeout)
        except socket.timeout as exc:
            raise LocalLLMTimeoutError(f"Ollama timed out after {self.chat_timeout}s") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, socket.timeout):
                raise LocalLLMTimeoutError("Ollama request timed out") from exc
            raise LocalLLMUnavailableError(f"Ollama connection error: {exc}") from exc
        except Exception as exc:
            raise LocalLLMError(f"Ollama request failed: {exc}") from exc

        msg = data.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            return msg["content"]
        if isinstance(data.get("response"), str):
            return data["response"]
        raise LocalLLMError("Unexpected response schema from Ollama /api/chat")

    def _chat_openai_local(self, model: str, messages: list[dict[str, str]]) -> str:
        url = f"{self.status.endpoint}/v1/chat/completions"
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.25,
            "max_tokens": 420,
            "stream": False,
        }
        try:
            data = _http_post_json(url, payload, timeout=self.chat_timeout)
        except socket.timeout as exc:
            raise LocalLLMTimeoutError("Local OpenAI-compatible server timed out") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, socket.timeout):
                raise LocalLLMTimeoutError("Local OpenAI-compatible server timed out") from exc
            raise LocalLLMUnavailableError(f"Local server connection error: {exc}") from exc
        except Exception as exc:
            raise LocalLLMError(f"Local OpenAI-compatible request failed: {exc}") from exc

        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                msg = first.get("message")
                if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                    return msg["content"]
        raise LocalLLMError("Unexpected response schema from /v1/chat/completions")
