"""Multi-intent natural-language command parser and live state diagnostic reasoner.

This module powers two 100% deterministic, zero-API-key capabilities:
1. `parse_commands(text, snapshot)` — splits compound user requests into typed
   `ActionSpec` lists (thread speeds, counts, buffer size, playback, rewind,
   scenarios, zoom/focus/highlight, theme, inspector) while carefully avoiding
   false triggers on pure conceptual or diagnostic questions.
2. `diagnose_live_question(text, engine)` — inspects the live `SimSnapshot` and
   recent `SimEvent` timeline to explain exact thread colors/states, semaphore
   queues, buffer fullness/emptiness, recent steps, deadlocks, and race alerts.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Optional

from core.models import (
    ProcessRole,
    ProcessSnapshot,
    ProcessState,
    SCENARIO_LABELS,
    ScenarioMode,
    SimEvent,
    SimSnapshot,
)

from ai.actions import ActionSpec, normalize_pid, normalize_target

if TYPE_CHECKING:
    from core.engine import ConcurrencyEngine


# ---------------------------------------------------------------------------
# Text Normalization & Clause Splitting Helpers
# ---------------------------------------------------------------------------

_WORD_NUMBERS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "single": 1,
    "once": 1,
    "two": 2,
    "twice": 2,
    "double": 2,
    "couple": 2,
    "three": 3,
    "thrice": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}

# Polite prefixes stripped before distinguishing questions from commands.
_POLITE_PREFIX_RE = re.compile(
    r"^(?:(?:please|kindly)\s+|"
    r"(?:can|could|would|will)\s+you\s+(?:please\s+)?|"
    r"(?:help\s+me\s+(?:to\s+)?)|"
    r"(?:i\s+(?:want|would\s+like|'d\s+like)\s+(?:you\s+)?to\s+)|"
    r"(?:let'?s\s+)|"
    r"(?:go\s+ahead\s+and\s+))+",
    re.I,
)

# Leading words/phrases that signal an informational or diagnostic question.
_QUESTION_PREFIX_RE = re.compile(
    r"^(?:what|why|how|when|where|who|which|explain|describe|define|"
    r"compare|tell\s+me|difference\s+between|summarize|summarise|"
    r"is\s+(?:there|this|it|p[1-6]|c[1-6]|producer|consumer|the)|"
    r"are\s+(?:there|any|the|producers|consumers|threads)|"
    r"does\s+|do\s+|did\s+|can\s+a\s+|why'?s\s+|what'?s\s+)\b",
    re.I,
)

# Clear imperative action verbs that can begin a command clause even after a question.
_IMPERATIVE_START_RE = re.compile(
    r"^(?:play|pause|stop|freeze|halt|resume|unpause|start|run|continue|"
    r"step|next|advance|forward|rewind|back|go\s+back|go\s+to|jump\s+to|seek|"
    r"reset|restart|slow|speed|increase|decrease|reduce|lower|raise|boost|"
    r"make|set|change|resize|adjust|add|spawn|create|remove|delete|drop|"
    r"zoom|fit|focus|center|look\s+at|inspect|highlight|"
    r"switch|toggle|enable|disable|turn\s+on|turn\s+off|fix|restore|"
    r"show|demonstrate|demo|trigger|simulate|open|use)\b",
    re.I,
)

# Clause splitters for compound natural-language commands.
_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:;\s*|,\s*(?:and\s+then|and|then)\s+|\s+and\s+then\s+|\s+then\s+|,\s+|\s+&\s+)",
    re.I,
)

# Phrases where "and" belongs inside a single phrase rather than separating clauses.
_PROTECTED_AND_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bproducer\s+and\s+consumer\b", "producer_AND_consumer"),
    (r"\b(?:the\s+)?producers?\s+and\s+(?:the\s+)?consumers?\b", "producers_AND_consumers"),
    (r"\b(?:the\s+)?consumers?\s+and\s+(?:the\s+)?producers?\b", "consumers_AND_producers"),
    (r"\bwait\s*\(\s*mutex\s*\)\s+and\s+wait\s*\(\s*empty\s*\)", "wait_mutex_AND_wait_empty"),
    (r"\bempty\s+and\s+full\b", "empty_AND_full"),
    (r"\bmutex\s+and\s+semaphore\b", "mutex_AND_semaphore"),
    (r"\blight\s+and\s+dark\b", "light_AND_dark"),
    (r"\bhold\s+and\s+wait\b", "hold_AND_wait"),
    (r"\btest\s+and\s+set\b", "test_AND_set"),
    (r"\bcompare\s+and\s+swap\b", "compare_AND_swap"),
    (r"\bcode\s+and\s+metrics\b", "code_AND_metrics"),
    (r"\btimeline\s+and\s+metrics\b", "timeline_AND_metrics"),
)

_PID_EXTRACT_RE = re.compile(
    r"\b(?:(p)([1-6])|(c)([1-6])|producer\s*#?\s*([1-6])|consumer\s*#?\s*([1-6]))\b",
    re.I,
)


def _strip_polite(clause: str) -> str:
    return _POLITE_PREFIX_RE.sub("", clause.strip()).strip()


def _is_question_clause(clause: str) -> bool:
    stripped = _strip_polite(clause)
    return bool(_QUESTION_PREFIX_RE.match(stripped))


def _parse_int_token(raw: Optional[str], default: int = 1) -> int:
    if not raw:
        return default
    token = raw.strip().lower()
    if token.isdigit():
        return int(token)
    return _WORD_NUMBERS.get(token, default)


def _extract_pid(text: str) -> Optional[str]:
    m = _PID_EXTRACT_RE.search(text)
    if not m:
        return None
    if m.group(1) and m.group(2):
        return f"P{m.group(2)}"
    if m.group(3) and m.group(4):
        return f"C{m.group(4)}"
    if m.group(5):
        return f"P{m.group(5)}"
    if m.group(6):
        return f"C{m.group(6)}"
    return None


def _split_into_clauses(text: str) -> list[str]:
    """Split a compound command cleanly into ordered clauses."""
    masked = text.strip()
    replacements: list[tuple[str, str]] = []
    for idx, (pattern, placeholder) in enumerate(_PROTECTED_AND_PATTERNS):
        tag = f"__PROTECTED_{idx}__"
        def _sub(match: re.Match[str], t: str = tag) -> str:
            replacements.append((t, match.group(0)))
            return t
        masked = re.sub(pattern, _sub, masked, flags=re.I)

    # First split on semicolons, commas, "then", "&".
    first_pass = [c.strip() for c in _CLAUSE_SPLIT_RE.split(masked) if c.strip()]

    # Second pass: split on " and " when the right side looks like another clause.
    clauses: list[str] = []
    for part in first_pass:
        subparts = re.split(r"\s+\band\b\s+", part, flags=re.I)
        if len(subparts) == 1:
            clauses.append(part)
            continue
        merged = [subparts[0].strip()]
        for nxt in subparts[1:]:
            nxt_clean = nxt.strip()
            nxt_stripped = _strip_polite(nxt_clean)
            # Split if right-hand side begins with an imperative, question,
            # or contains a standalone command keyword (zoom, theme, step, etc.).
            # Avoid splitting bare role nouns ("and consumers", "and the producers")
            # or bare PIDs without a verb so e.g. "slow down producers and consumers"
            # keeps its shared verb across both roles.
            has_standalone_cmd = bool(
                re.search(
                    r"\b(?:zoom|dark\s+(?:mode|theme)|light\s+(?:mode|theme)|deadlock|"
                    r"unsync(?:hronized)?|step\s+(?:forward|back)|rewind|pause|play|"
                    r"reset|speed\s+(?:up|to)|slow\s+down|fit\s+view)\b",
                    nxt_clean,
                    re.I,
                )
            )
            if (
                _IMPERATIVE_START_RE.match(nxt_stripped)
                or _is_question_clause(nxt_clean)
                or has_standalone_cmd
            ):
                merged.append(nxt_clean)
            elif _extract_pid(nxt_clean) is not None and re.fullmatch(
                r"(?:the\s+)?(?:p[1-6]|c[1-6]|producer\s*#?\s*[1-6]|consumer\s*#?\s*[1-6])",
                nxt_clean,
                re.I,
            ):
                # Inherit the leading verb from the left clause for bare PIDs like "pause P1 and P2".
                verb_match = re.match(
                    r"^((?:slow\s+down|speed\s+up|pause|resume|unpause|stop|freeze|halt|focus\s+on)\b)",
                    _strip_polite(merged[-1]),
                    re.I,
                )
                if verb_match:
                    merged.append(f"{verb_match.group(1)} {nxt_clean}")
                else:
                    merged[-1] = f"{merged[-1]} and {nxt_clean}"
            else:
                merged[-1] = f"{merged[-1]} and {nxt_clean}"
        clauses.extend(merged)

    # Restore protected phrases
    restored: list[str] = []
    for clause in clauses:
        out = clause
        for tag, original in replacements:
            out = out.replace(tag, original)
        cleaned = out.strip(" .!?")
        if cleaned:
            restored.append(cleaned)
    return restored


def _dedupe_actions(actions: list[ActionSpec]) -> list[ActionSpec]:
    seen: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
    unique: list[ActionSpec] = []
    for act in actions:
        sig = (
            act.action,
            tuple(sorted((k, repr(v)) for k, v in act.params.items())),
        )
        if sig not in seen:
            seen.add(sig)
            unique.append(act)
    return unique


# ---------------------------------------------------------------------------
# Multi-Intent Natural Language Command Parser
# ---------------------------------------------------------------------------


def parse_commands(text: str, snapshot: Optional[SimSnapshot] = None) -> list[ActionSpec]:
    """Parse one or more simulation/camera commands from natural-language text.

    Pure conceptual or live-state questions (e.g. "What is a deadlock?",
    "How does rewind work?", "Why is P1 yellow?") return an empty list so
    informational questions never cause unintended side effects.
    """
    raw = (text or "").strip()
    if not raw:
        return []

    clauses = _split_into_clauses(raw)
    if not clauses:
        return []

    # Guard: if the opening clause is a pure informational question and no later
    # clause starts with a clear imperative action verb, emit zero commands.
    if _is_question_clause(clauses[0]) and not any(
        _IMPERATIVE_START_RE.match(_strip_polite(c)) for c in clauses[1:]
    ):
        return []

    actions: list[ActionSpec] = []
    for clause in clauses:
        if _is_question_clause(clause):
            continue
        parsed = _parse_single_clause(_strip_polite(clause), snapshot)
        actions.extend(parsed)

    return _dedupe_actions(actions)


def _extract_focus_target_from_phrase(phrase: str) -> Optional[str]:
    """Resolve a target noun phrase after 'zoom in on', 'focus on', 'highlight'."""
    cleaned = phrase.strip(" .!?,;:")
    # Strip trailing filler like "please", "right now", "card", "node", "area"
    cleaned = re.sub(
        r"\b(?:please|now|right\s+now|card|node|section\s+area|panel|box|view)\b",
        "",
        cleaned,
        flags=re.I,
    ).strip(" .!?,;:")
    cleaned = re.sub(r"^(?:the|on|to|at|into|in)\s+", "", cleaned, flags=re.I).strip()

    direct = normalize_target(cleaned)
    if direct is not None:
        return direct

    pid = _extract_pid(cleaned)
    if pid is not None:
        return pid

    # Substring fallback for phrases like "the shared bounded buffer"
    lowered = cleaned.lower()
    for phrase_key, canonical in (
        ("critical section", "critical_section"),
        ("semaphore", "semaphores"),
        ("buffer", "buffer"),
        ("mutex", "mutex"),
        ("empty", "empty"),
        ("full", "full"),
        ("producer", "producers"),
        ("consumer", "consumers"),
    ):
        if phrase_key in lowered:
            return canonical
    return None


def _parse_single_clause(
    clause: str,
    _snapshot: Optional[SimSnapshot],
) -> list[ActionSpec]:
    """Parse a single normalized imperative clause into 0..N ActionSpecs."""
    if not clause:
        return []
    low = clause.lower().strip()

    # 1. ZOOM / CAMERA / FOCUS / HIGHLIGHT ----------------------------------
    # "zoom in on the buffer" / "zoom into P1" / "zoom on semaphores"
    m_zoom_on = re.search(
        r"\bzoom\s+(?:in\s+)?(?:on|into|onto|to\s+the)\s+(.+)$", low
    )
    if m_zoom_on:
        target = _extract_focus_target_from_phrase(m_zoom_on.group(1))
        if target is not None:
            return [ActionSpec("focus_target", {"target": target, "zoom": True})]

    # "zoom to 150%" / "set zoom 120%" / "150% zoom"
    m_zoom_pct = re.search(
        r"\b(?:set\s+)?zoom(?:\s+(?:level|to))?\s+(\d+(?:\.\d+)?)\s*%", low
    ) or re.search(r"\b(\d+(?:\.\d+)?)\s*%\s*zoom\b", low)
    if m_zoom_pct:
        return [ActionSpec("set_zoom", {"percent": float(m_zoom_pct.group(1))})]

    # "reset zoom" / "fit to screen" / "fit view" / "fit all" / "show everything"
    if re.search(
        r"\b(?:reset\s+zoom|zoom\s+reset|fit\s+(?:to\s+screen|view|all|canvas|everything)|"
        r"auto\s*fit|show\s+(?:everything|full\s+canvas|entire\s+canvas|overview))\b",
        low,
    ):
        return [ActionSpec("fit_view", {})]

    # "zoom in [2x / twice / 3 times]"
    m_zoom_in = re.search(
        r"\bzoom\s+in(?:\s+(?:by\s+)?(\d+|once|twice|thrice|one|two|three|four|five)(?:\s*(?:x|times?|steps?))?)?\b",
        low,
    )
    if m_zoom_in:
        steps = _parse_int_token(m_zoom_in.group(1), default=1)
        return [ActionSpec("zoom_in", {"steps": steps})]

    # "zoom out [2x / twice / 3 times]"
    m_zoom_out = re.search(
        r"\bzoom\s+out(?:\s+(?:by\s+)?(\d+|once|twice|thrice|one|two|three|four|five)(?:\s*(?:x|times?|steps?))?)?\b",
        low,
    )
    if m_zoom_out:
        steps = _parse_int_token(m_zoom_out.group(1), default=1)
        return [ActionSpec("zoom_out", {"steps": steps})]

    # "highlight <target>"
    m_hl = re.search(r"\bhighlight\s+(.+)$", low)
    if m_hl:
        target = _extract_focus_target_from_phrase(m_hl.group(1))
        if target is not None:
            return [ActionSpec("highlight_target", {"target": target})]

    # "focus on <target>" / "center on <target>" / "look at <target>" / "inspect <target>"
    m_focus = re.search(
        r"\b(?:focus(?:\s+on)?|center(?:\s+on)?|look\s+at|inspect|pan\s+to)\s+(.+)$",
        low,
    )
    if m_focus:
        target = _extract_focus_target_from_phrase(m_focus.group(1))
        if target is not None:
            return [ActionSpec("focus_target", {"target": target})]

    # 2. THEME TOGGLE -------------------------------------------------------
    if re.search(r"\b(?:dark\s+(?:mode|theme)|switch\s+to\s+dark|enable\s+dark|use\s+dark)\b", low):
        return [ActionSpec("set_theme", {"mode": "dark"})]
    if re.search(r"\b(?:light\s+(?:mode|theme)|switch\s+to\s+light|enable\s+light|use\s+light)\b", low):
        return [ActionSpec("set_theme", {"mode": "light"})]

    # 3. INSPECTOR TABS -----------------------------------------------------
    if re.search(
        r"\b(?:code\s+trace|pseudocode|code\s+tab|live\s+code)\b", low
    ) and re.search(r"\b(?:show|open|switch|view|display|go\s+to)\b|^code\s+trace$", low):
        return [ActionSpec("open_inspector", {"tab": "code"})]
    if re.search(
        r"\b(?:event\s+log|events?\s+tab|timeline(?:\s+tab|\s+&\s+metrics)?|metrics(?:\s+tab)?)\b",
        low,
    ) and re.search(r"\b(?:show|open|switch|view|display|go\s+to)\b|^(?:event\s+log|metrics)$", low):
        return [ActionSpec("open_inspector", {"tab": "events"})]
    if re.search(
        r"\b(?:verifier|real\s+threads?(?:\s+tab|\s+verifier)?|stress\s+test|threading\s+verifier)\b",
        low,
    ) and re.search(r"\b(?:show|open|switch|view|display|go\s+to|run)\b|^(?:verifier|real\s+threads)$", low):
        return [ActionSpec("open_inspector", {"tab": "verifier"})]

    # 4. SCENARIOS ----------------------------------------------------------
    scenario_action = _parse_scenario_clause(low)
    if scenario_action is not None:
        return [scenario_action]

    # 5. INDIVIDUAL PROCESS COMMANDS (pause/resume/speed for P1..P6, C1..C6)
    pid = _extract_pid(low)
    if pid is not None:
        if re.search(r"\b(?:pause|stop|freeze|halt)\b", low):
            return [ActionSpec("pause_process", {"pid": pid})]
        if re.search(r"\b(?:resume|unpause|start|continue|wake)\b", low):
            return [ActionSpec("resume_process", {"pid": pid})]
        m_proc_val = re.search(
            r"(?:speed(?:\s+to)?|to|at)\s+(\d+(?:\.\d+)?)\s*x?\b", low
        )
        if m_proc_val and re.search(r"\b(?:speed|set|rate|make)\b", low):
            return [
                ActionSpec(
                    "set_process_speed",
                    {"pid": pid, "speed": float(m_proc_val.group(1))},
                )
            ]
        if re.search(r"\b(?:slow(?:\s+down)?|slower|decrease|reduce|lower)\b", low):
            return [ActionSpec("set_process_speed", {"pid": pid, "relative": "slower"})]
        if re.search(r"\b(?:speed\s+up|faster|increase|boost|raise|accelerate)\b", low):
            return [ActionSpec("set_process_speed", {"pid": pid, "relative": "faster"})]

    # 6. PRODUCER / CONSUMER GROUP SPEED ------------------------------------
    speed_actions = _parse_group_speed_clause(low)
    if speed_actions:
        return speed_actions

    # 7. ADD / REMOVE PRODUCERS OR CONSUMERS --------------------------------
    count_action = _parse_thread_count_clause(low)
    if count_action is not None:
        return [count_action]

    # 8. BUFFER CAPACITY ----------------------------------------------------
    m_buf = (
        re.search(
            r"\b(?:set\s+|change\s+|resize\s+|make\s+)?(?:the\s+)?(?:shared\s+|bounded\s+)?buffer"
            r"(?:\s+(?:size|capacity|length|slots?))?\s*(?:to|=|of)?\s*(\d+|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b",
            low,
        )
        or re.search(
            r"\b(\d+|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+buffer\s+slots?\b",
            low,
        )
    )
    if m_buf:
        cap = _parse_int_token(m_buf.group(1), default=6)
        return [ActionSpec("set_buffer_capacity", {"capacity": cap})]

    # 9. PLAYBACK & TIMELINE CONTROLS ---------------------------------------
    # "rewind to start" / "go to step 10" / "seek 5" / "jump to step 12"
    if re.search(
        r"\b(?:rewind\s+to\s+(?:the\s+)?(?:start|beginning|0|zero)|"
        r"back\s+to\s+(?:the\s+)?(?:start|beginning|step\s+0))\b",
        low,
    ):
        return [ActionSpec("seek", {"step": 0})]

    m_seek = re.search(r"\b(?:go\s+to|jump\s+to|seek(?:\s+to)?)\s+(?:step\s+)?(\d+)\b", low)
    if m_seek:
        return [ActionSpec("seek", {"step": int(m_seek.group(1))})]

    # "rewind 5 steps" / "step back 3" / "go back 2 steps" / "previous step"
    m_back = re.search(
        r"\b(?:rewind|step\s+back(?:ward)?|go\s+back|back|previous\s+step)"
        r"(?:\s+(?:by\s+)?(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s*(?:steps?|times?)?)?\b",
        low,
    )
    if m_back and not re.search(r"\b(?:reset|back\s+to\s+normal)\b", low):
        steps = _parse_int_token(m_back.group(1), default=1)
        return [ActionSpec("step_backward", {"steps": steps})]

    # "step forward 3 steps" / "next 3 steps" / "advance 5 steps" / "single step"
    m_fwd = (
        re.search(
            r"\b(?:step\s+forward|advance|forward|step)\s+(?:by\s+)?"
            r"(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s*(?:steps?|times?)?\b",
            low,
        )
        or re.search(
            r"\bnext\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+steps?\b",
            low,
        )
        or re.search(r"\b(?:step\s+forward|next\s+step|single\s+step|one\s+step)\b", low)
    )
    if m_fwd:
        raw_n = m_fwd.group(1) if m_fwd.lastindex else None
        steps = _parse_int_token(raw_n, default=1)
        return [ActionSpec("step_forward", {"steps": steps})]

    # "reset simulation" / "restart" / "start over"
    if re.search(r"\b(?:reset(?:\s+simulation|\s+sim)?|restart(?:\s+simulation)?|start\s+over)\b", low):
        return [ActionSpec("reset", {})]

    # Playback speed: "2x speed", "playback speed 2x", "slow motion", "half speed"
    if re.search(r"\b(?:slow\s+motion|half\s+speed|0\.5x\s+speed)\b", low):
        return [ActionSpec("set_playback_speed", {"multiplier": 0.5})]
    if re.search(r"\bnormal\s+(?:playback\s+)?speed\b", low):
        return [ActionSpec("set_playback_speed", {"multiplier": 1.0})]
    m_play_spd = re.search(
        r"\b(?:playback\s+speed(?:\s+to)?\s+(\d+(?:\.\d+)?)\s*x?|"
        r"(\d+(?:\.\d+)?)\s*x\s*(?:playback\s+)?speed|"
        r"speed\s+(?:to\s+)?(\d+(?:\.\d+)?)\s*x)\b",
        low,
    )
    if m_play_spd and not re.search(r"\b(?:producer|consumer)\b", low):
        val = float(m_play_spd.group(1) or m_play_spd.group(2) or m_play_spd.group(3))
        return [ActionSpec("set_playback_speed", {"multiplier": val})]

    # Pause / Play
    if re.search(r"\b(?:pause|stop|freeze|halt)(?:\s+(?:the\s+)?(?:simulation|sim|playback))?\b", low):
        return [ActionSpec("pause", {})]
    if re.search(r"\b(?:play|resume|start|run|continue)(?:\s+(?:the\s+)?(?:simulation|sim|playback))?\b", low):
        return [ActionSpec("play", {})]

    # "show <target>" fallback for e.g. "show critical section", "show semaphores"
    m_show_target = re.search(r"\bshow\s+(?:me\s+)?(?:the\s+)?(.+)$", low)
    if m_show_target:
        target = _extract_focus_target_from_phrase(m_show_target.group(1))
        if target is not None:
            return [ActionSpec("focus_target", {"target": target})]

    return []


def _parse_scenario_clause(low: str) -> Optional[ActionSpec]:
    """Match explicit scenario-switching commands."""
    # Deadlock swap demo
    if re.search(
        r"\b(?:deadlock_swap|swap\s+wait(?:\s+order)?|swapped\s+wait|"
        r"(?:show|demo|demonstrate|switch\s+to|enable|trigger|run|start|load|activate|simulate|try)"
        r"\s+(?:me\s+)?(?:a\s+|the\s+)?deadlock(?:\s+(?:demo|mode|scenario))?|"
        r"deadlock\s+(?:demo|mode|scenario))\b",
        low,
    ):
        return ActionSpec("set_scenario", {"scenario": ScenarioMode.DEADLOCK_SWAP.value})

    # Unsynchronized / Race condition demo
    if re.search(
        r"\b(?:unsynchronized|unsync|disable\s+semaphores?|turn\s+off\s+semaphores?|"
        r"remove\s+(?:locks?|semaphores?)|no\s+locks?\s+mode|"
        r"(?:show|demo|demonstrate|switch\s+to|enable|trigger|run|start|load|simulate|try)"
        r"\s+(?:me\s+)?(?:a\s+|the\s+)?(?:race\s+conditions?|unsafe\s+mode|unsynchronized)|"
        r"race\s+condition\s+(?:demo|mode|scenario))\b",
        low,
    ):
        return ActionSpec("set_scenario", {"scenario": ScenarioMode.UNSYNCHRONIZED.value})

    # Overflow protection / Fast producers scenario
    if re.search(
        r"\b(?:producer_heavy|producer\s+heavy|overflow\s+(?:demo|protection(?:\s+demo)?|mode|scenario)|"
        r"fast\s+producers?\s+(?:demo|mode|scenario))\b",
        low,
    ):
        return ActionSpec("set_scenario", {"scenario": ScenarioMode.PRODUCER_HEAVY.value})

    # Underflow protection / Fast consumers scenario
    if re.search(
        r"\b(?:consumer_heavy|consumer\s+heavy|underflow\s+(?:demo|protection(?:\s+demo)?|mode|scenario)|"
        r"fast\s+consumers?\s+(?:demo|mode|scenario))\b",
        low,
    ):
        return ActionSpec("set_scenario", {"scenario": ScenarioMode.CONSUMER_HEAVY.value})

    # Synchronized / Safe mode
    if re.search(
        r"\b(?:fix\s+(?:synchronization|sync|deadlock|races?)|"
        r"restore\s+(?:synchronization|semaphores?)|"
        r"enable\s+semaphores?|turn\s+on\s+semaphores?|"
        r"(?:safe|synchronized|normal|balanced)\s+(?:mode|scenario)|"
        r"switch\s+to\s+(?:safe|synchronized|normal|balanced))\b",
        low,
    ):
        return ActionSpec("set_scenario", {"scenario": ScenarioMode.SYNCHRONIZED.value})

    return None


def _parse_group_speed_clause(low: str) -> list[ActionSpec]:
    """Match producer/consumer group speed commands (exact or relative)."""
    results: list[ActionSpec] = []
    has_producer = bool(re.search(r"\bproducers?\b", low))
    has_consumer = bool(re.search(r"\bconsumers?\b", low))
    if not (has_producer or has_consumer):
        return results

    # Avoid stealing "add 2 producers" or "remove a consumer"
    if re.search(r"\b(?:add|spawn|create|remove|delete|drop)\b", low) and not re.search(
        r"\b(?:speed|slow|fast|rate)\b", low
    ):
        return results

    def _match_role(role_word: str, action_name: str) -> Optional[ActionSpec]:
        # Exact numeric speed: "set producer speed to 2.0", "producer speed 0.5x"
        m_exact = re.search(
            rf"\b{role_word}s?(?:\s+threads?)?(?:\s+speed)?\s*(?:to|=|at)?\s*(\d+(?:\.\d+)?)\s*x?\b",
            low,
        ) or re.search(
            rf"\bspeed\s+(?:of\s+)?(?:the\s+)?{role_word}s?(?:\s+threads?)?\s*(?:to|=|at)\s*(\d+(?:\.\d+)?)\s*x?\b",
            low,
        )
        if m_exact and re.search(r"\b(?:speed|set|rate|make|x)\b|\d+\.\d+", low):
            return ActionSpec(action_name, {"speed": float(m_exact.group(1))})

        # Relative slower
        if re.search(
            r"\b(?:slow(?:\s+down)?|slower|decrease|reduce|lower|throttle|decelerate)\b",
            low,
        ):
            return ActionSpec(action_name, {"relative": "slower"})

        # Relative faster
        if re.search(
            r"\b(?:speed\s+up|faster|increase|boost|raise|accelerate|quicker)\b",
            low,
        ):
            return ActionSpec(action_name, {"relative": "faster"})

        return None

    if has_producer:
        act = _match_role("producer", "set_producer_speed")
        if act is not None:
            results.append(act)
    if has_consumer:
        act = _match_role("consumer", "set_consumer_speed")
        if act is not None:
            results.append(act)

    return results


def _parse_thread_count_clause(low: str) -> Optional[ActionSpec]:
    """Match add/remove producer/consumer count commands."""
    num_pat = r"(\d+|a|an|one|two|three|four|five)"
    m_add_p = re.search(
        rf"\b(?:add|spawn|create|more)\s+(?:{num_pat}\s+)?(?:more\s+)?producers?\b", low
    )
    if m_add_p:
        return ActionSpec("add_producer", {"count": _parse_int_token(m_add_p.group(1), 1)})

    m_rem_p = re.search(
        rf"\b(?:remove|delete|drop|fewer)\s+(?:{num_pat}\s+)?producers?\b", low
    )
    if m_rem_p:
        return ActionSpec("remove_producer", {"count": _parse_int_token(m_rem_p.group(1), 1)})

    m_add_c = re.search(
        rf"\b(?:add|spawn|create|more)\s+(?:{num_pat}\s+)?(?:more\s+)?consumers?\b", low
    )
    if m_add_c:
        return ActionSpec("add_consumer", {"count": _parse_int_token(m_add_c.group(1), 1)})

    m_rem_c = re.search(
        rf"\b(?:remove|delete|drop|fewer)\s+(?:{num_pat}\s+)?consumers?\b", low
    )
    if m_rem_c:
        return ActionSpec("remove_consumer", {"count": _parse_int_token(m_rem_c.group(1), 1)})

    return None


# ---------------------------------------------------------------------------
# Live State Diagnostic Reasoner
# ---------------------------------------------------------------------------

_STATE_COLOR_LABELS: dict[ProcessState, str] = {
    ProcessState.RUNNING: "Green (Running)",
    ProcessState.READY: "Yellow (Ready)",
    ProcessState.BLOCKED: "Red (Blocked)",
}


def diagnose_live_question(
    text: str,
    engine: Optional[ConcurrencyEngine],
    snapshot: Optional[SimSnapshot] = None,
) -> Optional[str]:
    """Answer live simulation questions directly from real engine telemetry.

    Accepts an optional pre-captured frozen `SimSnapshot` so background worker
    threads can diagnose state without racing against `ConcurrencyEngine`.
    Returns `None` when the query is a general OS concept question (e.g.
    "What is a semaphore?") so the caller routes it to the KnowledgeRetriever.
    """
    raw = (text or "").strip()
    if not raw:
        return None
    low = raw.lower()
    if snapshot is not None:
        snap = snapshot
    elif engine is not None:
        snap = engine.current_snapshot()
    else:
        return None

    # 1. Specific Process Query ("Why is P1 red?", "What is Producer 2 doing?")
    pid = _extract_pid(raw)
    if pid is not None and _looks_like_live_process_question(low):
        return _diagnose_process(pid, low, snap)

    # 2. Recent Steps / Event History ("What happened in the last 3 steps?")
    if re.search(
        r"\b(?:last\s+(?:\d+\s+)?(?:steps?|events?)|recent\s+(?:steps?|events?)|"
        r"what\s+(?:just\s+)?happened|explain\s+the\s+last\s+(?:step|event)|"
        r"previous\s+(?:\d+\s+)?steps?)\b",
        low,
    ):
        return _diagnose_recent_events(low, snap, None if snapshot is not None else engine)

    # 3. Live Deadlock / Race / Overflow / Underflow Check
    if _looks_like_live_anomaly_question(low, snap):
        return _diagnose_anomalies(low, snap)

    # 4. General Blocked / Ready / Running / Color / CPU / CS Holder Live Query
    if re.search(
        r"\b(?:why\s+(?:is|are)\s+(?:a\s+|the\s+|any\s+|all\s+)?(?:process(?:es)?|threads?|producers?|consumers?)\s+"
        r"(?:blocked|waiting|ready|yellow|red|green|running|stuck|paused|stopped)|"
        r"which\s+(?:process(?:es)?|threads?|producers?|consumers?)\s+(?:is|are)\s+"
        r"(?:blocked|waiting|ready|yellow|red|green|running|in\s+cs|in\s+the\s+ready\s+queue|on\s+(?:the\s+)?cpu)|"
        r"who\s+(?:is|holds?)\s+(?:blocked|waiting|ready|in\s+the\s+critical\s+section|in\s+cs|holding\s+mutex|running|on\s+(?:the\s+)?cpu)|"
        r"list\s+(?:the\s+)?(?:ready|blocked|running)\b|"
        r"(?:who|which\s+\w+)\s+is\s+in\s+the\s+ready\s+queue)\b",
        low,
    ):
        return _diagnose_blocked_and_active(snap)

    # 5. Live Buffer Full/Empty or Live Semaphore Values
    if re.search(
        r"\b(?:why\s+is\s+the\s+buffer\s+(?:full|empty)|"
        r"how\s+(?:full|empty)\s+is\s+the\s+buffer|"
        r"are\s+semaphores\s+disabled|"
        r"what\s+(?:are|is)\s+(?:the\s+)?(?:current\s+)?(?:semaphore\s+(?:values?|queues?|status)|empty|full|mutex)(?:\s+right\s+now|\s+now|\s+currently)?\??$|"
        r"semaphore\s+(?:values?|queues?)\s*(?:right\s+now|now)?\??$)\b",
        low,
    ):
        return _diagnose_buffer_and_semaphores(low, snap)

    # 6. General Live State Summary ("What is happening right now?", "Current status")
    if re.search(
        r"\b(?:what(?:'s|\s+is)\s+(?:happening|going\s+on)(?:\s+right\s+now|\s+now)?|"
        r"summarize\s+(?:the\s+)?(?:current\s+)?(?:state|simulation|status)|"
        r"current\s+(?:state|status|snapshot)|"
        r"live\s+(?:state|status|summary)|"
        r"^status\??$|"
        r"where\s+are\s+we(?:\s+at)?\??$)\b",
        low,
    ):
        return _diagnose_full_summary(snap)

    return None


def _looks_like_live_process_question(low: str) -> bool:
    """True if the prompt asks about a specific thread's live state/activity."""
    if re.search(
        r"\b(?:why|what|status|doing|state|color|colour|yellow|red|green|"
        r"blocked|waiting|ready|running|paused|deadlocked|conflict|explain|"
        r"tell\s+me\s+about|how\s+is|how\s+many|check|line|pc|critical\s+section)\b",
        low,
    ):
        return True
    return False


def _looks_like_live_anomaly_question(low: str, snap: SimSnapshot) -> bool:
    """Distinguish live status queries ('Is there a deadlock?') from concepts ('What is deadlock?')."""
    if re.search(
        r"\b(?:is\s+there\s+(?:a\s+|any\s+)?(?:deadlock|race|overflow|underflow|conflict)|"
        r"are\s+there\s+(?:any\s+)?(?:deadlocks?|races?|race\s+conditions?|overflows?|underflows?)|"
        r"have\s+any\s+(?:race|conflict|overflow|underflow)|"
        r"did\s+(?:a\s+)?(?:buffer\s+)?(?:overflow|underflow|race|deadlock)\s+happen|"
        r"explain\s+(?:this|the\s+current|the)\s+(?:deadlock|race|alert|conflict|banner)|"
        r"why\s+did\s+(?:this|the|it)\s+(?:deadlock|freeze|hang|race|conflict))\b",
        low,
    ):
        return True
    if (snap.metrics.deadlock_detected or snap.alert_banner) and re.search(
        r"\b(?:right\s+now|currently|this\s+step|frozen|stuck|alert)\b", low
    ):
        return True
    return False


def _find_process_in_snapshot(snap: SimSnapshot, pid: str) -> Optional[ProcessSnapshot]:
    normalized = pid.strip().upper()
    for proc in snap.processes:
        if proc.pid.upper() == normalized:
            return proc
    return None


def _diagnose_process(
    pid: str,
    low: str,
    snap: SimSnapshot,
) -> str:
    proc = _find_process_in_snapshot(snap, pid)
    if proc is None:
        active_pids = ", ".join(p.pid for p in snap.processes)
        return (
            f"**{pid}** is not currently active in the simulation (step {snap.step}). "
            f"Active threads are: `{active_pids}`."
        )

    color_label = _STATE_COLOR_LABELS.get(proc.state, proc.state.value)
    lines: list[str] = [
        f"**{proc.name} ({proc.pid})** at **Step {snap.step}** is currently **{color_label}**."
    ]

    asked_color = None
    for c_word, expected_state in (
        ("yellow", ProcessState.READY),
        ("red", ProcessState.BLOCKED),
        ("green", ProcessState.RUNNING),
    ):
        if re.search(rf"\b{c_word}\b", low) and proc.state != expected_state:
            asked_color = c_word
            break
    if asked_color:
        lines.append(
            f"- Note: You asked why `{proc.pid}` is {asked_color}, and right now at "
            f"step {snap.step} it is actually **{color_label}**."
        )

    lines.append(f"- **Current line (`pc={proc.pc}`)**: `{proc.pc_label}`")
    lines.append(f"- **Detail**: {proc.state_detail}")

    if proc.conflict:
        holders = ", ".join(snap.metrics.active_cs_holders) or proc.pid
        lines.append(
            f"- **Race Conflict Alert**: In **Unsynchronized** mode (semaphores `OFF`), "
            f"multiple threads ({holders}) accessed the shared buffer or pointers without "
            "`mutex` protection — flagged as a **Race Conflict** while remaining runnable."
        )

    if proc.paused:
        lines.append(
            f"- **Why Red (Paused)**: `{proc.pid}` is manually paused (`BLOCKED`). "
            f"Say `\"resume {proc.pid}\"` to return it to the Ready Queue."
        )
    elif proc.deadlocked:
        mutex_sem = snap.semaphores.get("mutex")
        empty_sem = snap.semaphores.get("empty")
        holder = mutex_sem.holder_id if mutex_sem else None
        lines.append(
            f"- **Why Red (Deadlocked)**: `{proc.pid}` is caught in a circular wait! "
            f"`mutex` is held by `{holder or 'none'}` while `empty = "
            f"{empty_sem.value if empty_sem else '?'}` and the buffer is "
            f"{snap.metrics.buffer_occupancy}/{snap.buffer_capacity} full."
        )
    elif proc.state == ProcessState.BLOCKED:
        sem_name = proc.blocked_on or "mutex"
        sem = snap.semaphores.get(sem_name)
        if sem_name == "mutex":
            holder = sem.holder_id if sem else None
            queue_str = (
                ", ".join(sem.waiting_queue)
                if sem and sem.waiting_queue
                else proc.pid
            )
            lines.append(
                f"- **Why Red (Blocked on `mutex`)**: `{proc.pid}` called `wait(mutex)`, "
                f"but `mutex = 0` (locked by **`{holder or 'another thread'}`**). "
                f"FIFO `mutex` queue: `[{queue_str}]`. Once `{holder or 'the holder'}` calls "
                "`signal(mutex)`, the next queued thread moves from **Blocked -> Ready (Yellow)**."
            )
        elif sem is not None:
            pos = (
                f"position #{sem.waiting_queue.index(proc.pid) + 1} of {len(sem.waiting_queue)}"
                if proc.pid in sem.waiting_queue
                else f"queue={list(sem.waiting_queue)}"
            )
            reason = (
                f"the shared buffer is full ({snap.metrics.buffer_occupancy}/{snap.buffer_capacity} slots), "
                "so a Consumer must remove an item and call `signal(empty)` to move it to **Ready**"
                if sem_name == "empty"
                else f"the shared buffer is empty ({snap.metrics.buffer_occupancy}/{snap.buffer_capacity} slots), "
                "so a Producer must insert an item and call `signal(full)` to move it to **Ready**"
            )
            lines.append(
                f"- **Why Red (Blocked on `{sem_name}`)**: `{proc.pid}` called `wait({sem_name})` "
                f"while `{sem_name} = {sem.value}/{sem.max_value}` ({pos} in FIFO queue: "
                f"`{list(sem.waiting_queue)}`). Specifically, {reason}."
            )
        else:
            lines.append(
                f"- **Why Red (Blocked)**: `{proc.pid}` is blocked on `{sem_name}`."
            )
    elif proc.state == ProcessState.READY:
        rq_list = list(snap.ready_queue)
        if proc.pid in rq_list:
            pos_txt = f" (position #{rq_list.index(proc.pid) + 1} of {len(rq_list)} in Ready Queue)"
        else:
            pos_txt = ""
        cpu_txt = (
            f"while `{snap.active_pid}` holds the CPU"
            if snap.active_pid
            else "awaiting first CPU dispatch (Step 0)"
        )
        lines.append(
            f"- **Why Yellow (`READY`)**: `{proc.pid}` is runnable and waiting in the "
            f"**Ready Queue**{pos_txt} {cpu_txt}. Ready Queue: `{rq_list}`."
        )
    else:
        cs_note = (
            " It is currently **inside the Critical Section (`IN CS • LOCK`)** holding `mutex`!"
            if proc.in_critical_section
            else ""
        )
        lines.append(
            f"- **Why Green (`RUNNING`)**: `{proc.pid}` is the single active thread "
            f"executing on the CPU (`active_pid={snap.active_pid or proc.pid}`) at "
            f"`{proc.speed:.1f}x` speed ({proc.items_processed} items processed so far).{cs_note}"
        )

    return "\n".join(lines)


def _diagnose_recent_events(
    low: str,
    snap: SimSnapshot,
    engine: Optional[ConcurrencyEngine],
) -> str:
    m_num = re.search(
        r"\b(?:last|previous)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:steps?|events?)\b",
        low,
    )
    if m_num:
        count = max(1, min(15, _parse_int_token(m_num.group(1), 5)))
    elif re.search(r"\b(?:last\s+(?:step|event)|what\s+just\s+happened)\b", low):
        count = 1
    else:
        count = 5

    if engine is not None:
        events: list[SimEvent] = list(engine.get_events(last_n=max(count * 3, 15)))
    else:
        events = list(snap.recent_events)

    if not events:
        return (
            f"We are at **Step {snap.step}** ({SCENARIO_LABELS.get(snap.scenario, snap.scenario.value)}) "
            "and no simulation events have been recorded yet. Press **Play** or say "
            "`\"step forward 5 steps\"` to begin!"
        )

    if re.search(r"\bsteps?\b", low):
        min_step = max(0, snap.step - count + 1)
        selected = [ev for ev in events if ev.step >= min_step]
        if not selected:
            selected = events[-count:]
        heading = f"**Recent Timeline (Steps {min_step}–{snap.step}):**"
    else:
        selected = events[-count:]
        noun = "Event" if len(selected) == 1 else "Events"
        heading = f"**Last {len(selected)} {noun} (up to Step {snap.step}):**"

    lines = [heading]
    for ev in selected[-12:]:
        lines.append(f"- **Step {ev.step}** (`{ev.actor_id}`): {ev.message}")

    empty_s = snap.semaphores.get("empty")
    full_s = snap.semaphores.get("full")
    mutex_s = snap.semaphores.get("mutex")
    if empty_s and empty_s.disabled:
        sem_line = "Semaphores `OFF` (Unsynchronized mode)"
    else:
        empty_v = empty_s.value if empty_s else "?"
        full_v = full_s.value if full_s else "?"
        mutex_desc = (
            f"0 (held by {mutex_s.holder_id})"
            if mutex_s and mutex_s.holder_id
            else (str(mutex_s.value) if mutex_s else "?")
        )
        sem_line = f"`empty={empty_v}`, `mutex={mutex_desc}`, `full={full_v}`"

    lines.append(
        f"\n**Now at Step {snap.step}**: CPU=`{snap.active_pid or 'Idle'}`, "
        f"Buffer `{snap.metrics.buffer_occupancy}/{snap.buffer_capacity}`, {sem_line}."
    )
    return "\n".join(lines)


def _diagnose_anomalies(low: str, snap: SimSnapshot) -> str:
    m = snap.metrics
    scenario_name = SCENARIO_LABELS.get(snap.scenario, snap.scenario.value)
    lines: list[str] = []

    asking_deadlock = bool(re.search(r"\b(?:deadlock|frozen|stuck|hang)\b", low))
    asking_race = bool(re.search(r"\b(?:race|overflow|underflow|conflict)\b", low))

    if m.deadlock_detected:
        mutex_sem = snap.semaphores.get("mutex")
        empty_sem = snap.semaphores.get("empty")
        holder = mutex_sem.holder_id if mutex_sem else None
        deadlocked_ids = [p.pid for p in snap.processes if p.deadlocked]
        lines.append(
            f"**Yes — Deadlock Detected at Step {snap.step}!** ({scenario_name})"
        )
        if snap.alert_banner:
            lines.append(f"- **Alert**: {snap.alert_banner}")
        lines.append(
            f"- **Circular Wait**: `{holder or 'a Producer'}` holds **`mutex = 0`** while "
            f"blocked on **`wait(empty)`** (`empty = {empty_sem.value if empty_sem else 0}`, "
            f"buffer `{m.buffer_occupancy}/{snap.buffer_capacity}` full)."
        )
        lines.append(
            f"- **Deadlocked Threads (Red)**: `{', '.join(deadlocked_ids) or 'all active threads'}` — "
            "Consumers cannot enter the Critical Section to free a slot because they are "
            "blocked on `mutex`!"
        )
        lines.append(
            "- **How to Fix**: Say `\"fix synchronization\"` to restore safe wait ordering "
            "(`wait(empty)` before `wait(mutex)`)."
        )
        return "\n".join(lines)

    if asking_deadlock and not asking_race:
        mutex_sem = snap.semaphores.get("mutex")
        running = [p.pid for p in snap.processes if p.state == ProcessState.RUNNING]
        ready = [p.pid for p in snap.processes if p.state == ProcessState.READY]
        blocked = [p.pid for p in snap.processes if p.state == ProcessState.BLOCKED]
        lines.append(
            f"**No deadlock is currently detected at Step {snap.step}** ({scenario_name})."
        )
        lines.append(
            f"- CPU (`RUNNING` Green): `{', '.join(running) or 'Idle'}` | "
            f"Ready Queue (`READY` Yellow): `{ready}` | "
            f"Blocked (Red): `{blocked}`."
        )
        if mutex_sem and mutex_sem.disabled:
            lines.append("- Semaphores are currently **OFF** (Unsynchronized mode).")
        else:
            lines.append(
                f"- `mutex = {mutex_sem.value if mutex_sem else '?'}`"
                + (
                    f" (held by `{mutex_sem.holder_id}`)"
                    if mutex_sem and mutex_sem.holder_id
                    else " (free)"
                )
                + "."
            )
        if snap.scenario != ScenarioMode.DEADLOCK_SWAP:
            lines.append(
                "- Want to see a real deadlock happen? Say `\"show deadlock demo\"`!"
            )
        else:
            lines.append(
                "- You are in **Deadlock Demo** mode — keep stepping forward until the "
                "buffer fills (`empty = 0`) while a Producer holds `mutex`!"
            )
        return "\n".join(lines)

    total_bugs = m.race_conditions + m.overflows + m.underflows
    if total_bugs > 0:
        lines.append(
            f"**Yes — Synchronization Faults Detected by Step {snap.step}** ({scenario_name}):"
        )
        lines.append(
            f"- **Race Conditions**: `{m.race_conditions}` | **Buffer Overflows**: "
            f"`{m.overflows}` | **Buffer Underflows**: `{m.underflows}`"
        )
        if snap.alert_banner:
            lines.append(f"- **Active Alert**: {snap.alert_banner}")
        if m.active_cs_holders:
            lines.append(
                f"- **Current Critical Section Holders**: `{', '.join(m.active_cs_holders)}`"
            )
        lines.append(
            "- Say `\"fix synchronization\"` to re-enable `empty`, `full`, and `mutex`!"
        )
    else:
        lines.append(
            f"**Zero synchronization errors at Step {snap.step}** ({scenario_name}): "
            "`0` race conditions, `0` overflows, `0` underflows, and no deadlock."
        )
        if snap.scenario != ScenarioMode.UNSYNCHRONIZED:
            lines.append(
                "- To observe what happens without semaphores, say `\"show race condition demo\"`."
            )
    return "\n".join(lines)


def _diagnose_blocked_and_active(snap: SimSnapshot) -> str:
    running = [p for p in snap.processes if p.state == ProcessState.RUNNING]
    ready = [p for p in snap.processes if p.state == ProcessState.READY]
    blocked = [p for p in snap.processes if p.state == ProcessState.BLOCKED]
    in_cs = [p for p in snap.processes if p.in_critical_section]
    conflicted = [p for p in snap.processes if p.conflict]

    lines: list[str] = [f"**Live Thread States at Step {snap.step}:**"]
    if running:
        run_str = ", ".join(
            f"`{p.pid}` (`{p.pc_label}`{' • IN CS' if p.in_critical_section else ''})"
            for p in running
        )
        lines.append(f"- **Green — Running on CPU ({len(running)})**: {run_str}")
    else:
        lines.append(
            f"- **Green — Running on CPU**: Idle (`active_pid={snap.active_pid or 'none'}`)"
        )

    if in_cs:
        cs_list = ", ".join(f"`{p.pid}` (`{p.pc_label}`)" for p in in_cs)
        lines.append(f"- **In Critical Section**: {cs_list}")
    else:
        mutex_s = snap.semaphores.get("mutex")
        if mutex_s and not mutex_s.disabled and mutex_s.holder_id:
            lines.append(
                f"- **In Critical Section**: None (though `mutex` is held by `{mutex_s.holder_id}`)."
            )

    if ready:
        rq_str = ", ".join(f"`{p.pid}`" for p in ready)
        lines.append(
            f"- **Yellow — Ready Queue ({len(ready)})**: {rq_str} "
            f"(order: `{list(snap.ready_queue)}`)"
        )
    else:
        lines.append("- **Yellow — Ready Queue**: Empty right now.")

    if blocked:
        items = []
        for p in blocked:
            if p.blocked_on:
                sem = snap.semaphores.get(p.blocked_on)
                q_str = f", queue={list(sem.waiting_queue)}" if sem else ""
                items.append(f"`{p.pid}` blocked on `{p.blocked_on}` (`{p.pc_label}`{q_str})")
            else:
                items.append(f"`{p.pid}` ({p.state_detail})")
        lines.append(f"- **Red — Blocked ({len(blocked)})**: " + "; ".join(items))
    else:
        lines.append("- **Red — Blocked**: None right now.")

    if conflicted:
        c_str = ", ".join(f"`{p.pid}`" for p in conflicted)
        lines.append(f"- **Race Conflict Alert**: {c_str} colliding without `mutex`.")

    return "\n".join(lines)


def _diagnose_buffer_and_semaphores(low: str, snap: SimSnapshot) -> str:
    m = snap.metrics
    empty_s = snap.semaphores.get("empty")
    full_s = snap.semaphores.get("full")
    mutex_s = snap.semaphores.get("mutex")

    lines = [
        f"**Buffer & Semaphores at Step {snap.step}** "
        f"({SCENARIO_LABELS.get(snap.scenario, snap.scenario.value)}):",
        f"- **Shared Buffer**: `{m.buffer_occupancy} / {snap.buffer_capacity}` slots occupied "
        f"(`in={snap.in_ptr}`, `out={snap.out_ptr}`).",
    ]
    if empty_s and empty_s.disabled:
        lines.append(
            "- **Semaphores (`empty`, `mutex`, `full`)**: **`-- / OFF` (DISABLED)** "
            "in Unsynchronized mode — threads access the buffer without semaphore guards."
        )
    else:
        if empty_s:
            q = f", FIFO queue: `{list(empty_s.waiting_queue)}`" if empty_s.waiting_queue else ""
            lines.append(f"- **`empty` (free slots)**: `{empty_s.value} / {empty_s.max_value}`{q}")
        if mutex_s:
            holder = f"locked by `{mutex_s.holder_id}`" if mutex_s.holder_id else "free"
            q = f", FIFO queue: `{list(mutex_s.waiting_queue)}`" if mutex_s.waiting_queue else ""
            lines.append(f"- **`mutex` (binary lock)**: `{mutex_s.value}` ({holder}){q}")
        if full_s:
            q = f", FIFO queue: `{list(full_s.waiting_queue)}`" if full_s.waiting_queue else ""
            lines.append(f"- **`full` (ready items)**: `{full_s.value} / {full_s.max_value}`{q}")

    if m.buffer_occupancy >= snap.buffer_capacity:
        lines.append(
            f"\n**Why Full**: Producers (`{snap.producer_speed:.1f}x`) have filled all "
            f"`{snap.buffer_capacity}` slots faster than Consumers (`{snap.consumer_speed:.1f}x`) "
            "drained them"
            + (
                ", bringing `empty` to `0` so incoming producers block in **Red**."
                if not (empty_s and empty_s.disabled)
                else " (semaphores are disabled, risking overflow!)."
            )
        )
    elif m.buffer_occupancy == 0:
        lines.append(
            f"\n**Why Empty**: Consumers (`{snap.consumer_speed:.1f}x`) have drained all items "
            f"faster than Producers (`{snap.producer_speed:.1f}x`) produced them (or simulation "
            "just started)"
            + (
                ", leaving `full = 0` so incoming consumers block in **Red**."
                if not (full_s and full_s.disabled)
                else " (semaphores are disabled, risking underflow!)."
            )
        )
    elif "full" in low or "empty" in low:
        lines.append(
            f"\nRight now the buffer is partially filled (`{m.buffer_occupancy}/{snap.buffer_capacity}`), "
            f"with producer speed `{snap.producer_speed:.1f}x` vs consumer speed `{snap.consumer_speed:.1f}x`."
        )
    return "\n".join(lines)


def _diagnose_full_summary(snap: SimSnapshot) -> str:
    m = snap.metrics
    scenario_name = SCENARIO_LABELS.get(snap.scenario, snap.scenario.value)
    green = [p for p in snap.processes if p.state == ProcessState.RUNNING]
    yellow = [p for p in snap.processes if p.state == ProcessState.READY]
    red = [p for p in snap.processes if p.state == ProcessState.BLOCKED]

    empty_s = snap.semaphores.get("empty")
    full_s = snap.semaphores.get("full")
    mutex_s = snap.semaphores.get("mutex")
    if empty_s and empty_s.disabled:
        sem_summary = "`empty=OFF`, `mutex=OFF`, `full=OFF` (disabled)"
    else:
        mutex_str = (
            f"0 (held by {mutex_s.holder_id})"
            if mutex_s and mutex_s.holder_id
            else (f"{mutex_s.value} (free)" if mutex_s else "?")
        )
        sem_summary = (
            f"`empty={empty_s.value if empty_s else '?'}`, "
            f"`mutex={mutex_str}`, `full={full_s.value if full_s else '?'}`"
        )

    lines = [
        f"**Live Simulation State — Step {snap.step}** (`{scenario_name}`):",
        f"- **CPU & Ready Queue**: CPU=`{snap.active_pid or 'Idle'}`, "
        f"Ready Queue=`{list(snap.ready_queue)}`.",
        f"- **Buffer**: `{m.buffer_occupancy}/{snap.buffer_capacity}` slots filled "
        f"(`in={snap.in_ptr}`, `out={snap.out_ptr}`) | Speeds: Producers `{snap.producer_speed:.1f}x`, "
        f"Consumers `{snap.consumer_speed:.1f}x`.",
        f"- **Semaphores**: {sem_summary}.",
        f"- **Threads**: "
        f"**{len(green)} Green** (Running: {', '.join(p.pid for p in green) or 'none'}), "
        f"**{len(yellow)} Yellow** (Ready: {', '.join(p.pid for p in yellow) or 'none'}), "
        f"**{len(red)} Red** (Blocked: {', '.join(p.pid for p in red) or 'none'}).",
        f"- **Throughput & Safety**: Produced `{m.total_produced}`, Consumed `{m.total_consumed}`, "
        f"Races `{m.race_conditions}`, Overflows `{m.overflows}`, Underflows `{m.underflows}`, "
        f"Deadlock `{'YES' if m.deadlock_detected else 'No'}`.",
    ]
    if snap.alert_banner:
        lines.append(f"- **Active Alert**: {snap.alert_banner}")
    return "\n".join(lines)
