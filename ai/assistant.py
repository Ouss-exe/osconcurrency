"""Thread-safe 100% local hybrid AI assistant for OS Concurrency Visualizer.

Design overview:
- Zero external API keys and zero cloud calls.
- Trained pure-Python Multinomial Naive Bayes intent classifier
  (`data/training_data.json` -> `train_ai.py` -> `model/nb_model.json`) paired
  with deterministic command parsing, live `SimSnapshot` diagnostics, BM25
  knowledge retrieval, and optional local Ollama / LM Studio integration.
- Two-phase execution for responsive PySide6 desktop UIs:
    1. `plan_response(user_message)` runs safely on a background `QThread`:
       it reads/receives an immutable `SimSnapshot`, runs Naive Bayes intent
       classification, extracts natural-language commands, runs live diagnostic
       reasoning + knowledge retrieval, and optionally queries a local Ollama
       model (with instant fallback to the Built-in Local Engine).
    2. `apply_planned_response(planned)` runs on the Qt main thread to mutate
       `ConcurrencyEngine` and invoke `ViewportCallbacks`.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from core.models import ProcessState, ScenarioMode, SimSnapshot

if TYPE_CHECKING:
    from core.engine import ConcurrencyEngine

from ai.actions import (
    ActionExecutor,
    ActionResult,
    ActionSpec,
    ViewportCallbacks,
    friendly_target_name,
    normalize_target,
)
from ai.command_parser import diagnose_live_question, parse_commands
from ai.knowledge_base import KnowledgeEntry, KnowledgeRetriever
from ai.nb_classifier import MultinomialNaiveBayes, PredictionResult
from ai.ollama_client import (
    DEFAULT_OLLAMA_URL,
    DEFAULT_OPENAI_LOCAL_URL,
    DEFAULT_PROBE_TIMEOUT,
    LocalLLMClient,
    LocalLLMError,
    SETUP_INSTRUCTIONS,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "training_data.json"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "model" / "nb_model.json"

OFFLINE_BACKEND_LABEL = "Local Naive Bayes (Offline)"
MAX_HISTORY_MESSAGES = 16  # 8 user/assistant turns

# Map Naive Bayes concept intents to preferred KB entries when reinforcing retrieval.
_INTENT_TO_KB_IDS: dict[str, tuple[str, ...]] = {
    "explain_process_states": ("process_states_scheduling", "color_key_guide"),
    "explain_semaphores": ("semaphores_overview", "counting_vs_binary_semaphores", "fifo_queue_fairness"),
    "explain_mutex": ("mutex_vs_semaphore", "priority_inversion"),
    "explain_critical_section": ("critical_section", "atomic_operations_hardware", "pseudocode_trace_guide"),
    "explain_deadlock": ("deadlock_overview", "wait_order_inversion", "deadlock_recovery_prevention", "starvation_and_livelock"),
    "explain_race_condition": ("race_condition", "buffer_overflow", "buffer_underflow"),
    "explain_bounded_buffer": ("producer_consumer_problem", "bounded_buffer", "throughput_and_bottlenecks", "multi_producer_multi_consumer"),
    "explain_invariants": ("semaphore_invariants",),
    "explain_monitors": ("monitors_condition_variables", "busy_waiting_vs_blocking"),
    "explain_rewind": ("timeline_rewind_guide", "context_switching_interleaving"),
    "explain_unsynchronized": ("scenarios_guide", "race_condition"),
    "explain_real_threads": ("threaded_verifier_guide", "python_threading_gil"),
    "explain_ai_architecture": ("local_ai_architecture", "app_architecture", "supported_commands_guide", "ollama_setup_guide"),
}

# Fallback probe queries when Naive Bayes detects a live diagnostic intent
# whose phrasing didn't match a specific regex in diagnose_live_question().
_DIAG_INTENT_PROBES: dict[str, str] = {
    "diag_process": "which threads are blocked",
    "diag_why_blocked": "which threads are blocked",
    "diag_semaphores": "what are the semaphore values right now",
    "diag_buffer": "how full is the buffer",
    "diag_status": "what is happening right now",
    "diag_deadlock_race": "is there a deadlock or race right now",
}


@dataclass
class PlannedResponse:
    """Output of `plan_response()` — safe to pass from worker QThread to UI thread."""

    text: str
    actions: list[ActionSpec] = field(default_factory=list)
    backend_used: str = OFFLINE_BACKEND_LABEL
    suggested_followups: list[str] = field(default_factory=list)
    user_message: str = ""
    predicted_intent: str = ""
    confidence: float = 0.0


@dataclass
class AssistantReply:
    """Final assistant turn after actions are applied on the main thread."""

    text: str
    actions_executed: list[ActionResult] = field(default_factory=list)
    backend_used: str = OFFLINE_BACKEND_LABEL
    suggested_followups: list[str] = field(default_factory=list)
    predicted_intent: str = ""
    confidence: float = 0.0


class LocalAssistant:
    """100% local hybrid AI tutor and natural-language simulation controller."""

    def __init__(
        self,
        engine: ConcurrencyEngine,
        viewport: Optional[ViewportCallbacks] = None,
        auto_discover_llm: bool = True,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        openai_local_url: str = DEFAULT_OPENAI_LOCAL_URL,
        probe_timeout: float = DEFAULT_PROBE_TIMEOUT,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        dataset_path: str | Path = DEFAULT_DATASET_PATH,
    ) -> None:
        self.engine = engine
        self.executor = ActionExecutor(engine=engine, viewport=viewport)
        self.retriever = KnowledgeRetriever()
        self.llm_client = LocalLLMClient(
            ollama_url=ollama_url,
            openai_local_url=openai_local_url,
            probe_timeout=probe_timeout,
        )
        self._lock = threading.RLock()
        self._history: list[dict[str, str]] = []
        self._model_path = Path(model_path)
        self._dataset_path = Path(dataset_path)
        self._nb_model: Optional[MultinomialNaiveBayes] = None
        self._last_prediction: Optional[dict[str, Any]] = None

        # "auto" = use detected local LLM if available else offline;
        # "offline" = force Built-in Local Engine (explicit "offline");
        # "none" = force Built-in Local Engine (via set_model(None));
        # "<model_name>" = prefer that specific local model (fallback to offline on error).
        self._model_preference: str = "auto"

        self._load_or_auto_train_nb_model()
        if auto_discover_llm:
            self.refresh_local_llm()

    def _load_or_auto_train_nb_model(self) -> None:
        """Load trained `model/nb_model.json`, or auto-train from dataset if missing."""
        with self._lock:
            if self._model_path.exists():
                try:
                    self._nb_model = MultinomialNaiveBayes.load(self._model_path)
                    return
                except Exception:
                    self._nb_model = None

            if self._dataset_path.exists():
                try:
                    from train_ai import load_training_dataset
                    from ai.nb_classifier import stratified_split

                    texts, labels = load_training_dataset(self._dataset_path)
                    tr_x, tr_y, te_x, te_y = stratified_split(
                        texts, labels, test_ratio=0.2, seed=42
                    )
                    eval_clf = MultinomialNaiveBayes(alpha=1.0).fit(tr_x, tr_y)
                    tr_acc = eval_clf.evaluate(tr_x, tr_y)["accuracy"]
                    te_acc = eval_clf.evaluate(te_x, te_y)["accuracy"]

                    full_clf = MultinomialNaiveBayes(alpha=1.0).fit(texts, labels)
                    full_clf.metadata = {
                        "dataset_size": len(texts),
                        "num_intents": len(full_clf.classes),
                        "vocab_size": full_clf.vocab_size,
                        "train_accuracy": float(tr_acc),
                        "test_accuracy": float(te_acc),
                        "trained_at": "in-memory-fallback",
                    }
                    self._nb_model = full_clf
                except Exception:
                    self._nb_model = None

    def model_info(self) -> dict[str, Any]:
        """Return trained Naive Bayes model metrics and last prediction details."""
        with self._lock:
            clf = self._nb_model
            meta = dict(clf.metadata) if clf is not None else {}
            return {
                "trained": bool(clf is not None and clf.is_fitted),
                "model_path": str(self._model_path),
                "dataset_size": int(meta.get("dataset_size", 0)),
                "num_intents": int(
                    meta.get("num_intents", len(clf.classes) if clf else 0)
                ),
                "vocab_size": int(
                    meta.get("vocab_size", clf.vocab_size if clf else 0)
                ),
                "train_accuracy": float(meta.get("train_accuracy", 0.0)),
                "test_accuracy": float(meta.get("test_accuracy", 0.0)),
                "trained_at": str(meta.get("trained_at", "")),
                "last_prediction": (
                    dict(self._last_prediction)
                    if self._last_prediction is not None
                    else None
                ),
            }

    def retrain_model(self) -> dict[str, Any]:
        """Retrain the Naive Bayes model on disk and reload weights cleanly."""
        from train_ai import train_and_save_model

        train_and_save_model(
            dataset_path=self._dataset_path,
            model_path=self._model_path,
            verbose=False,
        )
        with self._lock:
            self._nb_model = MultinomialNaiveBayes.load(self._model_path)
            return self.model_info()

    # -----------------------------------------------------------------------
    # Configuration & Local LLM Discovery
    # -----------------------------------------------------------------------

    def set_viewport(self, viewport: Optional[ViewportCallbacks]) -> None:
        """Attach or replace the GUI viewport callbacks."""
        with self._lock:
            self.executor.set_viewport(viewport)

    def refresh_local_llm(self) -> dict[str, Any]:
        """Probe localhost for Ollama / LM Studio and return updated status."""
        status = self.llm_client.discover()
        with self._lock:
            if (
                self._model_preference not in {"auto", "offline", "none"}
                and status.available
                and self._model_preference not in status.models
            ):
                # Keep user selection valid if model was removed locally.
                self._model_preference = "auto"
            return self.status_summary()

    def set_model(self, model_name: Optional[str]) -> None:
        """Select a local LLM model, 'auto', or None/'offline' for built-in engine."""
        with self._lock:
            if model_name is None:
                self._model_preference = "none"
                return
            cleaned = str(model_name).strip()
            low = cleaned.lower()
            if not cleaned:
                self._model_preference = "none"
            elif low in {
                "offline",
                "local",
                "built-in",
                "builtin",
                "local engine",
                "offline engine",
            }:
                self._model_preference = "offline"
            elif low == "auto":
                self._model_preference = "auto"
            else:
                self._model_preference = cleaned

    def status_summary(self) -> dict[str, Any]:
        """Return structured local AI status for the chat header and setup dialog."""
        with self._lock:
            llm_status = self.llm_client.status
            active_model = self._resolve_active_llm_model()
            if active_model is not None and llm_status.available:
                provider_title = (
                    "Ollama"
                    if llm_status.provider == "ollama"
                    else "Local LLM"
                )
                mode_label = f"{provider_title}: {active_model}"
                provider = llm_status.provider
                reported_selected: Optional[str] = active_model
            else:
                mode_label = "Local Engine (Offline Ready)"
                provider = "offline"
                reported_selected = (
                    "offline" if self._model_preference == "offline" else None
                )

            return {
                "available": llm_status.available,
                "provider": provider,
                "detected_provider": llm_status.provider,
                "endpoint": llm_status.endpoint,
                "models": list(llm_status.models),
                "selected_model": reported_selected,
                "preference": self._model_preference,
                "mode_label": mode_label,
                "error": llm_status.error,
                "setup_instructions": SETUP_INSTRUCTIONS,
            }

    def clear_history(self) -> None:
        """Reset conversational turn memory."""
        with self._lock:
            self._history.clear()

    # -----------------------------------------------------------------------
    # Two-Phase Thread-Safe Execution + Synchronous Wrapper
    # -----------------------------------------------------------------------

    def plan_response(
        self,
        user_message: str,
        snapshot: Optional[SimSnapshot] = None,
        telemetry: Optional[dict[str, Any]] = None,
    ) -> PlannedResponse:
        """Plan text + actions without mutating engine or UI (QThread-safe)."""
        prompt = (user_message or "").strip()
        if not prompt:
            return PlannedResponse(
                text=(
                    "Ask me anything about **semaphores, mutexes, deadlocks, race "
                    "conditions, or Ready/Running/Blocked states**, inquire about the "
                    "live simulation (e.g. `\"Why is P1 red right now?\"`), or give "
                    "commands like `\"Slow down producers and zoom in on the buffer\"`!"
                ),
                actions=[],
                backend_used=OFFLINE_BACKEND_LABEL,
                suggested_followups=[
                    "Slow down producers and speed up consumers",
                    "Zoom in on the buffer",
                    "Explain semaphores",
                ],
                user_message="",
                predicted_intent="",
                confidence=0.0,
            )

        # Read live simulation state immutably (or use caller-provided snapshot).
        if snapshot is None:
            snapshot = self.engine.current_snapshot()
        if telemetry is None:
            telemetry = self.engine.build_telemetry_summary()

        # 1. Run trained Multinomial Naive Bayes intent classification.
        nb_pred: Optional[PredictionResult] = None
        with self._lock:
            clf = self._nb_model
        if clf is not None and clf.is_fitted:
            nb_pred = clf.predict(prompt, top_k_tokens=5)
            with self._lock:
                self._last_prediction = {
                    "intent": nb_pred.intent,
                    "confidence": nb_pred.confidence,
                    "top_tokens": list(nb_pred.top_tokens),
                    "prompt": prompt,
                }

        predicted_intent = nb_pred.intent if nb_pred is not None else ""
        confidence = nb_pred.confidence if nb_pred is not None else 0.0

        # 2. Run deterministic command parsing + live snapshot diagnostic reasoning.
        parsed_actions = parse_commands(prompt, snapshot)
        diagnostic = diagnose_live_question(prompt, self.engine, snapshot=snapshot)
        if (
            diagnostic is None
            and not parsed_actions
            and predicted_intent in _DIAG_INTENT_PROBES
            and confidence >= 0.45
        ):
            diagnostic = diagnose_live_question(
                _DIAG_INTENT_PROBES[predicted_intent],
                self.engine,
                snapshot=snapshot,
            )

        # 3. Retrieve knowledge entries (guided by Naive Bayes intent when helpful).
        kb_hits = self.retriever.search(prompt, top_k=3)
        kb_hits = self._augment_kb_with_intent(kb_hits, predicted_intent, confidence)
        kb_entries = [entry for entry, _score in kb_hits]

        # 4. Attempt local Ollama/LM Studio if available and selected; fall back gracefully.
        with self._lock:
            active_model = self._resolve_active_llm_model()
            history_copy = list(self._history)

        if active_model is not None:
            try:
                kb_context = self.retriever.format_context(kb_entries, max_chars=2000)
                if diagnostic:
                    kb_context = f"LIVE_DIAGNOSTIC_FACTS:\n{diagnostic}\n\n{kb_context}"
                llm_res = self.llm_client.chat(
                    model=active_model,
                    user_message=prompt,
                    kb_context=kb_context,
                    telemetry=telemetry,
                    history=history_copy,
                )
                merged_actions = self._merge_actions(
                    llm_actions=list(llm_res.actions),
                    parsed_actions=parsed_actions,
                    prompt=prompt,
                )
                provider_label = (
                    "Ollama" if llm_res.provider == "ollama" else "Local LLM"
                )
                text = llm_res.text or self._build_offline_text(
                    prompt=prompt,
                    actions=merged_actions,
                    diagnostic=diagnostic,
                    kb_hits=kb_hits,
                    snapshot=snapshot,
                )
                followups = self._build_followups(snapshot, merged_actions, kb_entries)
                return PlannedResponse(
                    text=text,
                    actions=merged_actions,
                    backend_used=f"{provider_label} ({llm_res.model})",
                    suggested_followups=followups,
                    user_message=prompt,
                    predicted_intent=predicted_intent,
                    confidence=confidence,
                )
            except LocalLLMError:
                # Graceful zero-crash fallback to Built-in Trained Naive Bayes Engine.
                pass

        # 5. Built-in Trained Naive Bayes + Live Diagnostics Offline Engine
        offline_text = self._build_offline_text(
            prompt=prompt,
            actions=parsed_actions,
            diagnostic=diagnostic,
            kb_hits=kb_hits,
            snapshot=snapshot,
        )
        followups = self._build_followups(snapshot, parsed_actions, kb_entries)
        return PlannedResponse(
            text=offline_text,
            actions=parsed_actions,
            backend_used=OFFLINE_BACKEND_LABEL,
            suggested_followups=followups,
            user_message=prompt,
            predicted_intent=predicted_intent,
            confidence=confidence,
        )

    def apply_planned_response(self, planned: PlannedResponse) -> AssistantReply:
        """Execute planned actions on the main thread and record conversation history."""
        results = self.executor.execute_all(planned.actions)
        final_text = planned.text.strip()

        if not final_text and results:
            final_text = "Done: " + "; ".join(r.summary for r in results) + "."

        # Surface any clamped/rejected action failures cleanly so the user knows why.
        failed = [r for r in results if not r.ok]
        if failed:
            notes = "; ".join(r.summary for r in failed)
            final_text = f"{final_text}\n\n*Note: {notes}.*" if final_text else notes

        with self._lock:
            if planned.user_message:
                self._history.append({"role": "user", "content": planned.user_message})
                self._history.append({"role": "assistant", "content": final_text})
                if len(self._history) > MAX_HISTORY_MESSAGES:
                    self._history = self._history[-MAX_HISTORY_MESSAGES:]

        return AssistantReply(
            text=final_text,
            actions_executed=results,
            backend_used=planned.backend_used,
            suggested_followups=list(planned.suggested_followups),
            predicted_intent=planned.predicted_intent,
            confidence=planned.confidence,
        )

    def _augment_kb_with_intent(
        self,
        kb_hits: list[tuple[KnowledgeEntry, float]],
        predicted_intent: str,
        confidence: float,
    ) -> list[tuple[KnowledgeEntry, float]]:
        """Promote KB entries matching the Naive Bayes predicted intent when helpful."""
        target_ids = _INTENT_TO_KB_IDS.get(predicted_intent, ())
        if not target_ids or confidence < 0.35:
            return kb_hits
        existing_ids = {entry.id for entry, _ in kb_hits}
        if kb_hits and kb_hits[0][0].id in target_ids and kb_hits[0][1] >= 4.0:
            return kb_hits

        augmented = list(kb_hits)
        if not augmented or (augmented[0][1] < 4.5 and augmented[0][0].id not in target_ids):
            primary_entry = self.retriever.get_by_id(target_ids[0])
            if primary_entry is not None and primary_entry.id not in existing_ids:
                augmented.insert(0, (primary_entry, round(4.5 * confidence + 1.0, 4)))
        return augmented[:3]

    def ask(self, user_message: str) -> AssistantReply:
        """Synchronous convenience wrapper: plan + execute in one call."""
        planned = self.plan_response(user_message)
        return self.apply_planned_response(planned)

    # -----------------------------------------------------------------------
    # Internal Composition & Safety Helpers
    # -----------------------------------------------------------------------

    def _resolve_active_llm_model(self) -> Optional[str]:
        """Determine whether to route to a local LLM or stay on Built-in Engine."""
        if self._model_preference in {"offline", "none"}:
            return None
        status = self.llm_client.status
        if not status.available or not status.models:
            return None
        if self._model_preference == "auto":
            return status.recommended_model
        if self._model_preference in status.models:
            return self._model_preference
        # Allow explicitly requested model name when server is reachable.
        return self._model_preference

    def _merge_actions(
        self,
        llm_actions: list[ActionSpec],
        parsed_actions: list[ActionSpec],
        prompt: str,
    ) -> list[ActionSpec]:
        """Combine deterministic parser actions with LLM actions safely.

        1. Deterministic `parsed_actions` are ALWAYS preserved so explicit
           commands like "Zoom in on the buffer" never get missed by small models.
        2. If `parsed_actions` is empty and the prompt is clearly a pure question,
           discard hallucinated LLM actions to avoid accidental mutations.
        3. Deduplicate by canonical action + parameters.
        """
        if not parsed_actions and _looks_purely_informational(prompt):
            return []

        combined: list[ActionSpec] = []
        seen: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
        # Deterministic parsed actions first (most accurate parameter binding),
        # then any additional valid actions proposed by the LLM.
        for spec in [*parsed_actions, *llm_actions]:
            sig = (
                spec.action,
                tuple(sorted((k, repr(v)) for k, v in spec.params.items())),
            )
            if sig not in seen:
                seen.add(sig)
                combined.append(spec)
        return combined

    def _build_offline_text(
        self,
        prompt: str,
        actions: list[ActionSpec],
        diagnostic: Optional[str],
        kb_hits: list[tuple[KnowledgeEntry, float]],
        snapshot: SimSnapshot,
    ) -> str:
        """Compose a crisp, accurate, student-friendly response completely offline."""
        sections: list[str] = []

        if actions:
            sections.append(self._describe_actions_educationally(actions, snapshot))

        if diagnostic:
            sections.append(diagnostic)

        # Include textbook/project KB explanation when user asked a concept/guide
        # question (not pure control-only commands, and not fully answered by live
        # diagnostics unless a strong distinct concept was also asked).
        if not actions and not diagnostic:
            if kb_hits:
                top_entry, top_score = kb_hits[0]
                body = f"**{top_entry.title}**\n\n{top_entry.explanation}"
                # Add a brief related tip if a second hit is also strongly relevant.
                if len(kb_hits) > 1 and kb_hits[1][1] >= max(3.5, top_score * 0.72):
                    sec = kb_hits[1][0]
                    body += f"\n\n**Related — {sec.title}**: {sec.summary}"
                sections.append(body)
            else:
                sections.append(
                    "I didn't match an exact command or concurrency topic for that prompt. "
                    "I can:\n"
                    "- **Explain OS concepts**: e.g. *\"What is a semaphore?\"*, "
                    "*\"Explain wait(mutex) before wait(empty)\"*, *\"Mutex vs semaphore\"*.\n"
                    "- **Diagnose the live simulation**: e.g. *\"Why is P1 red right now?\"*, "
                    "*\"What happened in the last 3 steps?\"*, *\"What is happening right now?\"*.\n"
                    "- **Control the simulation & camera**: e.g. *\"Slow down producers and speed "
                    "up consumers\"*, *\"Zoom in on the buffer\"*, *\"Rewind 5 steps\"*, "
                    "*\"Show deadlock demo\"*."
                )
        elif actions and not diagnostic and "?" in prompt and kb_hits and kb_hits[0][1] >= 4.0:
            # Mixed command + concept question ("Show deadlock and explain Coffman conditions?")
            top_entry = kb_hits[0][0]
            sections.append(f"**{top_entry.title}**\n{top_entry.summary}")

        return "\n\n".join(sections)

    def _describe_actions_educationally(
        self,
        actions: list[ActionSpec],
        snapshot: SimSnapshot,
    ) -> str:
        """Provide a brief OS-grounded explanation accompanying executed actions."""
        names = {a.action for a in actions}
        notes: list[str] = []

        # Scenario transitions deserve crisp OS context.
        for act in actions:
            if act.action == "set_scenario":
                sc = str(act.params.get("scenario", "")).lower()
                if "deadlock" in sc:
                    notes.append(
                        "Switched to **Deadlock Demo (Wait-Order Inversion)**. Producers "
                        "now execute `wait(mutex)` **before** `wait(empty)` — press **Play** "
                        "or step forward until the buffer fills (`empty = 0`) to see a "
                        "circular wait freeze every thread in **Red**."
                    )
                elif "unsync" in sc or "race" in sc:
                    notes.append(
                        "Switched to **Unsynchronized Mode** (semaphores `OFF` / disabled). Watch "
                        "the Critical Section for concurrent access **Race Conflicts**, buffer "
                        "overflows, and underflows."
                    )
                elif "producer_heavy" in sc:
                    notes.append(
                        "Switched to **Fast Producers (Overflow Protection)**. Producers "
                        "will fill the buffer until `empty = 0`, then block safely in "
                        "**Red (`BLOCKED` on `empty`)** with zero overflows."
                    )
                elif "consumer_heavy" in sc:
                    notes.append(
                        "Switched to **Fast Consumers (Underflow Protection)**. Consumers "
                        "will drain the buffer until `full = 0`, then block safely in "
                        "**Red (`BLOCKED` on `full`)** with zero underflows."
                    )
                else:
                    notes.append(
                        "Restored **Synchronized Mode** with `empty`, `full`, and `mutex` "
                        "enforcing mutual exclusion and bounded-buffer safety."
                    )

        # Compound speed imbalance commentary
        if "set_producer_speed" in names and "set_consumer_speed" in names:
            p_act = next(a for a in actions if a.action == "set_producer_speed")
            c_act = next(a for a in actions if a.action == "set_consumer_speed")
            if p_act.params.get("relative") == "slower" and c_act.params.get("relative") == "faster":
                notes.append(
                    "Adjusted producer and consumer speeds. With consumers outpacing "
                    "producers, watch `full` trend toward `0` and consumers block safely "
                    "in **Red** until new items arrive."
                )
            elif p_act.params.get("relative") == "faster" and c_act.params.get("relative") == "slower":
                notes.append(
                    "Adjusted producer and consumer speeds. With producers outpacing "
                    "consumers, watch `empty` trend toward `0` and excess producers block "
                    "safely in **Red** (backpressure)."
                )
            else:
                notes.append("Updated both producer and consumer execution speeds.")
        elif "set_producer_speed" in names or "set_consumer_speed" in names:
            notes.append("Updated thread execution speed as requested.")

        # Camera focus commentary
        for act in actions:
            if act.action == "focus_target":
                target = normalize_target(act.params.get("target")) or str(
                    act.params.get("target", "")
                )
                label = friendly_target_name(target)
                if target == "buffer":
                    notes.append(
                        f"Focusing the canvas on the **{label}** (`{snapshot.metrics.buffer_occupancy}/"
                        f"{snapshot.buffer_capacity}` slots filled, `in={snapshot.in_ptr}`, "
                        f"`out={snapshot.out_ptr}`)."
                    )
                elif target == "semaphores":
                    notes.append(
                        f"Focusing on the **{label}** to inspect live `empty`, `mutex`, "
                        "and `full` counters along with their FIFO waiting queues."
                    )
                else:
                    notes.append(f"Focusing the canvas camera on **{label}**.")

        if not notes:
            if "step_backward" in names or "seek" in names:
                notes.append(
                    "Moved along the deterministic snapshot timeline so you can inspect "
                    "the exact semaphore counters and thread states at that step."
                )
            elif "step_forward" in names:
                notes.append("Advanced the simulation timeline to inspect the next interleaving.")
            elif "pause" in names:
                notes.append("Paused the simulation so you can examine each thread's state and code line.")
            elif "play" in names:
                notes.append("Resumed live simulation playback.")
            elif "set_theme" in names:
                mode = next(a for a in actions if a.action == "set_theme").params.get("mode", "")
                notes.append(f"Switched the interface theme to **{str(mode).title()} Mode**.")
            elif "set_buffer_capacity" in names:
                notes.append("Updated the bounded buffer capacity and re-synchronized semaphore bounds.")
            else:
                notes.append("Applied your requested changes to the visualizer.")

        return " ".join(notes)

    def _build_followups(
        self,
        snapshot: SimSnapshot,
        actions: list[ActionSpec],
        kb_entries: list[KnowledgeEntry],
    ) -> list[str]:
        """Generate up to 3 relevant contextual follow-up prompt suggestions."""
        suggestions: list[str] = []

        if snapshot.metrics.deadlock_detected:
            suggestions.extend(
                [
                    "Explain this deadlock",
                    "Fix synchronization",
                    "Rewind 5 steps",
                ]
            )
        elif snapshot.scenario == ScenarioMode.UNSYNCHRONIZED:
            suggestions.extend(
                [
                    "Is there a race condition right now?",
                    "Fix synchronization",
                    "Zoom in on the buffer",
                ]
            )
        else:
            for entry in kb_entries[:1]:
                suggestions.extend(entry.related_commands)

        blocked_threads = [p for p in snapshot.processes if p.state == ProcessState.BLOCKED]
        ready_threads = [p for p in snapshot.processes if p.state == ProcessState.READY]
        if blocked_threads:
            suggestions.append(f"Why is {blocked_threads[0].pid} red right now?")
        elif ready_threads:
            suggestions.append(f"Why is {ready_threads[0].pid} yellow right now?")

        defaults = [
            "What is happening right now?",
            "Slow down producers and speed up consumers",
            "Zoom in on the buffer",
            "Show deadlock demo",
        ]
        for item in defaults:
            if len(suggestions) >= 3:
                break
            suggestions.append(item)

        # Deduplicate preserving order, return top 3
        deduped = list(dict.fromkeys(suggestions))
        return deduped[:3]


def _looks_purely_informational(prompt: str) -> bool:
    """Return True if prompt clearly asks a conceptual/diagnostic question."""
    low = prompt.strip().lower()
    starters = (
        "what ",
        "what's ",
        "why ",
        "why's ",
        "how ",
        "when ",
        "where ",
        "who ",
        "which ",
        "explain ",
        "describe ",
        "define ",
        "compare ",
        "tell me ",
        "is there ",
        "are there ",
        "does ",
        "do ",
        "can you explain",
        "could you explain",
        "summarize ",
    )
    return low.startswith(starters)
