"""Comprehensive automated tests for the 100% local AI Assistant package."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.actions import ViewportCallbacks
from ai.assistant import LocalAssistant
from ai.command_parser import parse_commands
from ai.nb_classifier import MultinomialNaiveBayes
from ai.ollama_client import build_system_prompt
from core.engine import ConcurrencyEngine
from core.models import ProcessState, ScenarioMode
from train_ai import train_and_save_model


def _make_mock_viewport() -> tuple[ViewportCallbacks, list[tuple[str, object]]]:
    """Create a ViewportCallbacks recorder to assert camera/UI invocations."""
    calls: list[tuple[str, object]] = []
    vp = ViewportCallbacks(
        play=lambda: calls.append(("play", None)),
        pause=lambda: calls.append(("pause", None)),
        step_forward=lambda steps=1: calls.append(("step_forward", steps)),
        step_backward=lambda steps=1: calls.append(("step_backward", steps)),
        seek=lambda step: calls.append(("seek", step)),
        reset=lambda: calls.append(("reset", None)),
        set_playback_speed=lambda mult: calls.append(("set_playback_speed", mult)),
        zoom_in=lambda: calls.append(("zoom_in", None)),
        zoom_out=lambda: calls.append(("zoom_out", None)),
        set_zoom=lambda pct: calls.append(("set_zoom", pct)),
        fit_all=lambda: calls.append(("fit_all", None)),
        focus_target=lambda target: calls.append(("focus_target", target)),
        highlight_target=lambda target: calls.append(("highlight_target", target)),
        set_theme=lambda mode: calls.append(("set_theme", mode)),
        open_inspector_tab=lambda tab: calls.append(("open_inspector_tab", tab)),
        set_scenario=lambda mode: calls.append(("set_scenario", mode)),
    )
    return vp, calls


def _make_offline_assistant(
    scenario: ScenarioMode = ScenarioMode.SYNCHRONIZED,
    buffer_capacity: int | None = None,
    model_path: Path | None = None,
) -> tuple[ConcurrencyEngine, LocalAssistant, list[tuple[str, object]]]:
    engine = ConcurrencyEngine(
        num_producers=3,
        num_consumers=3,
        buffer_capacity=buffer_capacity,
        scenario=scenario,
        seed=42,
    )
    vp, calls = _make_mock_viewport()
    kwargs = {"model_path": model_path} if model_path is not None else {}
    assistant = LocalAssistant(engine, viewport=vp, auto_discover_llm=False, **kwargs)
    assistant.set_model("offline")
    return engine, assistant, calls


class TestCompoundAndControlCommands:
    def test_compound_command_slow_producers_speed_up_consumers(self) -> None:
        engine, assistant, _ = _make_offline_assistant()
        initial_p_speed = engine.current_snapshot().producer_speed
        initial_c_speed = engine.current_snapshot().consumer_speed

        prompt = "Slow down the producer threads and increase the speed of the consumer threads"
        actions = parse_commands(prompt, engine.current_snapshot())
        action_names = [a.action for a in actions]
        assert "set_producer_speed" in action_names
        assert "set_consumer_speed" in action_names

        reply = assistant.ask(prompt)
        assert len(reply.actions_executed) >= 2
        assert all(r.ok for r in reply.actions_executed)

        updated = engine.current_snapshot()
        assert updated.producer_speed < initial_p_speed
        assert updated.consumer_speed > initial_c_speed

    def test_compound_slow_down_producers_and_consumers_updates_both(self) -> None:
        engine, assistant, _ = _make_offline_assistant()
        initial_p_speed = engine.current_snapshot().producer_speed
        initial_c_speed = engine.current_snapshot().consumer_speed

        prompt = "slow down producers and consumers"
        actions = parse_commands(prompt, engine.current_snapshot())
        action_names = [a.action for a in actions]
        assert "set_producer_speed" in action_names
        assert "set_consumer_speed" in action_names

        reply = assistant.ask(prompt)
        assert len(reply.actions_executed) >= 2
        assert all(r.ok for r in reply.actions_executed)

        updated = engine.current_snapshot()
        assert updated.producer_speed < initial_p_speed
        assert updated.consumer_speed < initial_c_speed

    def test_zoom_focus_rewind_pause_deadlock_theme_commands(self) -> None:
        engine, assistant, calls = _make_offline_assistant()
        for _ in range(15):
            engine.step_forward()

        # Zoom in on the buffer
        calls.clear()
        reply = assistant.ask("zoom in on the buffer")
        assert reply.actions_executed and all(r.ok for r in reply.actions_executed)
        called_names = {c[0] for c in calls}
        assert called_names & {"zoom_in", "focus_target"}, f"Expected zoom/focus call, got {calls}"

        # Zoom out
        calls.clear()
        reply = assistant.ask("zoom out")
        assert any(c[0] == "zoom_out" for c in calls), f"Expected zoom_out call, got {calls}"

        # Focus on P1
        calls.clear()
        reply = assistant.ask("focus on P1")
        assert any(c[0] == "focus_target" and str(c[1]).upper() == "P1" for c in calls), (
            f"Expected focus_target('P1'), got {calls}"
        )

        # Rewind 5 steps
        step_before = engine.current_step
        calls.clear()
        reply = assistant.ask("rewind 5 steps")
        assert reply.actions_executed
        rewound = (engine.current_step == step_before - 5) or any(
            c[0] == "step_backward" and c[1] == 5 for c in calls
        )
        assert rewound, f"Expected rewind by 5 steps; engine={engine.current_step}, calls={calls}"

        # Pause
        calls.clear()
        reply = assistant.ask("pause")
        assert any(c[0] == "pause" for c in calls), f"Expected pause call, got {calls}"

        # Switch to dark mode
        calls.clear()
        reply = assistant.ask("switch to dark mode")
        assert any(c[0] == "set_theme" and c[1] == "dark" for c in calls), (
            f"Expected set_theme('dark'), got {calls}"
        )

        # Show deadlock via ViewportCallbacks.set_scenario when wired
        calls.clear()
        reply = assistant.ask("show deadlock")
        assert any(
            c[0] == "set_scenario" and c[1] == ScenarioMode.DEADLOCK_SWAP for c in calls
        )


class TestConceptualQuestionsDoNotMutate:
    @pytest.mark.parametrize(
        "question,expected_keywords",
        [
            ("What is a semaphore?", ["semaphore", "wait", "signal"]),
            ("Explain deadlock", ["deadlock", "mutex", "wait"]),
            ("How does this project's rewind work?", ["snapshot", "rewind", "step"]),
            ("Why does wait(mutex) before wait(empty) cause deadlock?", ["mutex", "empty", "deadlock"]),
        ],
    )
    def test_conceptual_question_no_unintended_mutation(
        self, question: str, expected_keywords: list[str]
    ) -> None:
        engine, assistant, calls = _make_offline_assistant()
        for _ in range(5):
            engine.step_forward()
        before = engine.current_snapshot()
        calls.clear()

        reply = assistant.ask(question)

        assert reply.actions_executed == [], (
            f"Conceptual question {question!r} unexpectedly executed actions: {reply.actions_executed}"
        )
        assert calls == [], f"Conceptual question {question!r} unexpectedly triggered viewport: {calls}"
        assert engine.current_snapshot() == before
        assert len(reply.text.strip()) >= 60

        lower_text = reply.text.lower()
        matches = sum(1 for kw in expected_keywords if kw in lower_text)
        assert matches >= 2, f"Expected keywords {expected_keywords} in answer: {reply.text[:250]}"


class TestLiveStateDiagnostics:
    def test_why_is_thread_yellow_and_red_and_current_state_and_recent_steps(self) -> None:
        engine, assistant, _ = _make_offline_assistant(ScenarioMode.PRODUCER_HEAVY)

        # Advance until we have both a READY (Yellow) and a BLOCKED (Red) thread
        ready_pid: str | None = None
        blocked_pid: str | None = None
        for _ in range(180):
            snap = engine.step_forward()
            r_list = [p.pid for p in snap.processes if p.state == ProcessState.READY]
            b_list = [p.pid for p in snap.processes if p.state == ProcessState.BLOCKED]
            if r_list and b_list:
                ready_pid = r_list[0]
                blocked_pid = b_list[0]
                break

        assert ready_pid is not None and blocked_pid is not None
        snap = engine.current_snapshot()

        reply_yellow = assistant.ask(f"Why is {ready_pid} yellow right now?")
        assert reply_yellow.actions_executed == []
        low_y = reply_yellow.text.lower()
        assert ready_pid.lower() in low_y
        assert any(tok in low_y for tok in ("ready", "yellow", "queue", "cpu"))

        reply_red = assistant.ask(f"Why is {blocked_pid} red right now?")
        assert reply_red.actions_executed == []
        low_r = reply_red.text.lower()
        assert blocked_pid.lower() in low_r
        assert any(tok in low_r for tok in ("blocked", "red", "empty", "full", "mutex"))

        # Current state summary
        reply_now = assistant.ask("What is happening right now?")
        assert reply_now.actions_executed == []
        low_now = reply_now.text.lower()
        assert f"{snap.metrics.buffer_occupancy}/{snap.buffer_capacity}" in reply_now.text or (
            "buffer" in low_now and "empty" in low_now and "full" in low_now and "mutex" in low_now
        )

        # Recent steps narration
        reply_recent = assistant.ask("What happened in the last 3 steps?")
        assert reply_recent.actions_executed == []
        assert len(reply_recent.text.strip()) > 40
        assert any(word in reply_recent.text.lower() for word in ("step", "p1", "p2", "p3", "c1", "c2", "c3", "mutex", "empty", "full"))

    def test_deadlock_live_diagnostic(self) -> None:
        engine, assistant, _ = _make_offline_assistant(ScenarioMode.DEADLOCK_SWAP)
        for _ in range(100):
            if engine.step_forward().metrics.deadlock_detected:
                break
        assert engine.current_snapshot().metrics.deadlock_detected

        reply = assistant.ask("Is there a deadlock right now?")
        assert reply.actions_executed == []
        low = reply.text.lower()
        assert "deadlock" in low
        assert "mutex" in low


class TestNaiveBayesTrainingAndModelInfo:
    def test_train_ai_holdout_accuracy_and_save_load(self, tmp_path: Path) -> None:
        out_model = tmp_path / "nb_model.json"
        metrics = train_and_save_model(model_path=out_model, verbose=False)

        assert metrics["dataset_size"] >= 400
        assert metrics["num_intents"] >= 20
        assert metrics["vocab_size"] > 100
        assert metrics["test_accuracy"] >= 0.85, (
            f"Holdout accuracy {metrics['test_accuracy']:.2%} below 85% requirement"
        )
        assert out_model.exists()

        loaded = MultinomialNaiveBayes.load(out_model)
        assert loaded.is_fitted
        pred = loaded.predict("Why is P1 blocked on mutex?")
        assert pred.intent in loaded.classes
        assert 0.0 < pred.confidence <= 1.0

    def test_local_assistant_model_info_and_retrain_model(self, tmp_path: Path) -> None:
        tmp_model = tmp_path / "nb_model.json"
        train_and_save_model(model_path=tmp_model, verbose=False)
        _engine, assistant, _ = _make_offline_assistant(model_path=tmp_model)

        info = assistant.model_info()
        assert info["trained"] is True
        assert info["dataset_size"] >= 400
        assert info["test_accuracy"] >= 0.85
        assert info["last_prediction"] is None

        reply = assistant.ask("Explain semaphores")
        assert reply.predicted_intent
        assert reply.confidence > 0.0

        info_after = assistant.model_info()
        assert info_after["last_prediction"] is not None
        assert info_after["last_prediction"]["intent"] == reply.predicted_intent

        retrained_info = assistant.retrain_model()
        assert retrained_info["trained"] is True
        assert retrained_info["test_accuracy"] >= 0.85


class TestOllamaPromptAndHooks:
    def test_build_system_prompt_contains_valid_json_telemetry_and_new_color_key(self) -> None:
        engine = ConcurrencyEngine(num_producers=6, num_consumers=6, buffer_capacity=8, seed=42)
        for _ in range(30):
            engine.step_forward()
        telemetry = engine.build_telemetry_summary()

        prompt = build_system_prompt(kb_context="Mutex ensures mutual exclusion.", telemetry=telemetry)
        assert "Green (RUNNING)" in prompt
        assert "Yellow (READY)" in prompt
        assert "Red (BLOCKED)" in prompt
        assert "LIVE_TELEMETRY:\n" in prompt

        json_part = prompt.split("LIVE_TELEMETRY:\n", 1)[1].strip()
        parsed = json.loads(json_part)
        assert parsed["step"] == 30
        assert "active_pid" in parsed
        assert "ready_queue" in parsed
        assert len(json_part) <= 1800

    def test_unreachable_ollama_falls_back_quickly_without_crash(self) -> None:
        engine = ConcurrencyEngine(seed=42)
        vp, _ = _make_mock_viewport()

        with patch("urllib.request.urlopen", side_effect=OSError("Connection refused")):
            t0 = time.perf_counter()
            assistant = LocalAssistant(engine, viewport=vp)
            status = assistant.refresh_local_llm()
            planned = assistant.plan_response("What is a mutex?")
            reply = assistant.apply_planned_response(planned)
            elapsed = time.perf_counter() - t0

        assert elapsed < 3.0, f"Offline fallback took too long: {elapsed:.2f}s"
        assert status["available"] is False
        assert reply.text and "mutex" in reply.text.lower()
        assert reply.backend_used

    def test_mocked_ollama_discovery_and_chat_action_execution(self) -> None:
        engine = ConcurrencyEngine(seed=42)
        vp, calls = _make_mock_viewport()

        tags_payload = {"models": [{"name": "qwen2.5:1.5b"}, {"name": "llama3.2:3b"}]}
        chat_payload = {
            "message": {
                "content": (
                    "Pausing the simulation now.\n"
                    '<<<ACTIONS>>>[{"action": "pause", "params": {}}]<<<END_ACTIONS>>>'
                )
            }
        }

        with (
            patch("ai.ollama_client._tcp_port_open", return_value=True),
            patch("ai.ollama_client._http_get_json", return_value=tags_payload),
            patch("ai.ollama_client._http_post_json", return_value=chat_payload),
        ):
            assistant = LocalAssistant(engine, viewport=vp, auto_discover_llm=True)
            status = assistant.status_summary()
            assert status["available"] is True
            assert status["provider"] == "ollama"
            assert "qwen2.5:1.5b" in status["models"]

            reply = assistant.ask("Please pause the simulation")
            assert "Ollama" in reply.backend_used
            assert "<<<ACTIONS>>>" not in reply.text
            assert any(r.action == "pause" and r.ok for r in reply.actions_executed)
            assert any(c[0] == "pause" for c in calls)
