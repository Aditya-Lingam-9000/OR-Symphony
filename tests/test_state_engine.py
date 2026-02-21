"""
Unit tests for Phase 4: MedGemma State Engine.

Covers:
  - LLMEngine (mock mode, auto fallback, stats, generate)
  - PromptTemplates (build, format, parse, validate)
  - StateEngine (ingest, inference, state tracking, reset)

All tests run locally in mock mode — no GPU or model file required.
"""

import json
import time
import pytest

from src.state.llm_engine import LLMEngine
from src.state.prompt_templates import (
    SYSTEM_PROMPT,
    VALID_PHASES,
    build_state_prompt,
    build_context_prompt,
    build_full_prompt,
    format_for_gemma,
    format_for_llama,
    format_for_generic,
    parse_llm_response,
    _validate_state,
    _default_state,
)
from src.state.state_engine import StateEngine


# ============================================================
# LLMEngine Tests
# ============================================================


class TestLLMEngineMock:
    """Test LLMEngine in mock mode."""

    def test_mock_mode_init(self):
        engine = LLMEngine(mode="mock")
        assert engine.mode == "mock"
        assert not engine.is_real

    def test_auto_mode_no_model(self):
        engine = LLMEngine(mode="auto")
        assert engine.mode == "mock"

    def test_auto_mode_missing_file(self):
        engine = LLMEngine(model_path="/nonexistent/model.gguf", mode="auto")
        assert engine.mode == "mock"

    def test_real_mode_no_path_raises(self):
        with pytest.raises(ValueError):
            LLMEngine(mode="real")

    def test_real_mode_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            LLMEngine(model_path="/nonexistent.gguf", mode="real")

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError, match="Unknown mode"):
            LLMEngine(mode="invalid")

    def test_mock_generate_returns_dict(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate("test prompt")
        assert isinstance(result, dict)
        assert "text" in result
        assert "tokens_generated" in result
        assert "latency_s" in result
        assert result["mode"] == "mock"

    def test_mock_generate_returns_json(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate("administer propofol, beginning induction")
        parsed = json.loads(result["text"])
        assert "surgical_phase" in parsed
        assert "medications_active" in parsed

    def test_mock_detects_induction(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate("beginning induction, propofol 200mg IV push")
        parsed = json.loads(result["text"])
        assert parsed["surgical_phase"] == "induction"
        assert "propofol" in parsed["medications_active"]

    def test_mock_detects_incision(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate("skin incision at midline, bovie on 30 watts")
        parsed = json.loads(result["text"])
        assert parsed["surgical_phase"] == "incision"
        assert "electrocautery" in parsed["devices_active"]

    def test_mock_detects_closing(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate("beginning closure of fascia with vicryl suture")
        parsed = json.loads(result["text"])
        assert parsed["surgical_phase"] == "closing"

    def test_mock_detects_emergence(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate("sugammadex for reversal, patient waking up")
        parsed = json.loads(result["text"])
        assert parsed["surgical_phase"] == "emergence"
        assert "sugammadex" in parsed["medications_active"]

    def test_mock_detects_vitals_hr(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate("heart rate 72, blood pressure 120/80")
        parsed = json.loads(result["text"])
        vitals = parsed["vitals_status"]
        assert vitals.get("heart_rate") == 72
        assert vitals.get("blood_pressure") == "120/80"

    def test_mock_detects_risks(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate("significant blood loss, estimated EBL 800ml")
        parsed = json.loads(result["text"])
        assert "high_blood_loss" in parsed["risk_flags"]

    def test_mock_unknown_phase(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate("the weather is nice today")
        parsed = json.loads(result["text"])
        assert parsed["surgical_phase"] == "unknown"

    def test_stats(self):
        engine = LLMEngine(mode="mock")
        assert engine.stats["mode"] == "mock"
        assert engine.stats["total_calls"] == 0

        engine.generate("test")
        assert engine.stats["total_calls"] == 1

    def test_multiple_generates(self):
        engine = LLMEngine(mode="mock")
        for i in range(5):
            engine.generate(f"test prompt {i}")
        assert engine.stats["total_calls"] == 5

    def test_unload(self):
        engine = LLMEngine(mode="mock")
        engine.generate("test")
        engine.unload()
        assert engine.mode == "mock"

    def test_repr(self):
        engine = LLMEngine(mode="mock")
        r = repr(engine)
        assert "mock" in r

    def test_mock_predict_next_step(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate("induction with propofol")
        parsed = json.loads(result["text"])
        assert "predicted_next_step" in parsed
        assert len(parsed["predicted_next_step"]) > 0

    def test_mock_devices(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate("suction ready, bovie on cautery mode, laparoscope in")
        parsed = json.loads(result["text"])
        assert "suction" in parsed["devices_active"]
        assert "electrocautery" in parsed["devices_active"]
        assert "laparoscope" in parsed["devices_active"]

    def test_mock_multiple_medications(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate(
            "fentanyl 100mcg, rocuronium 50mg, propofol 200mg, cefazolin 2g"
        )
        parsed = json.loads(result["text"])
        meds = parsed["medications_active"]
        assert "fentanyl" in meds
        assert "rocuronium" in meds
        assert "propofol" in meds
        assert "cefazolin" in meds

    def test_mock_vitals_concerning(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate("patient is tachycardic, blood pressure dropping")
        parsed = json.loads(result["text"])
        assert parsed["vitals_status"]["overall_status"] == "concerning"

    def test_mock_vitals_critical(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate("patient in v-fib arrest, starting code")
        parsed = json.loads(result["text"])
        assert parsed["vitals_status"]["overall_status"] == "critical"


# ============================================================
# Prompt Template Tests
# ============================================================


class TestPromptTemplates:
    """Test prompt construction and parsing."""

    def test_system_prompt_exists(self):
        assert len(SYSTEM_PROMPT) > 100
        assert "surgical_phase" in SYSTEM_PROMPT
        assert "JSON" in SYSTEM_PROMPT

    def test_valid_phases_count(self):
        assert len(VALID_PHASES) == 12
        assert "unknown" in VALID_PHASES
        assert "induction" in VALID_PHASES

    def test_build_state_prompt_basic(self):
        prompt = build_state_prompt("patient is stable heart rate 72")
        assert "TRANSCRIPT:" in prompt
        assert "patient is stable heart rate 72" in prompt

    def test_build_state_prompt_empty(self):
        prompt = build_state_prompt("")
        assert "no speech detected" in prompt

    def test_build_state_prompt_with_events(self):
        events = [
            {"category": "vital_sign", "type": "heart_rate", "value": "72"},
            {"category": "medication", "type": "drug_admin", "value": "propofol"},
        ]
        prompt = build_state_prompt("heart rate 72, propofol given", events=events)
        assert "PRE-EXTRACTED EVENTS" in prompt
        assert "heart_rate" in prompt
        assert "propofol" in prompt

    def test_build_state_prompt_with_metadata(self):
        prompt = build_state_prompt(
            "test text", window_s=120, entry_count=5
        )
        assert "120s" in prompt
        assert "5 segments" in prompt

    def test_build_context_prompt(self):
        context = {
            "transcript": "incision at midline",
            "events": [{"category": "procedure", "type": "incision"}],
            "window_s": 180.0,
            "entry_count": 10,
        }
        prompt = build_context_prompt(context)
        assert "incision at midline" in prompt
        assert "180s" in prompt

    def test_format_for_gemma(self):
        formatted = format_for_gemma("system text", "user text")
        assert "<start_of_turn>user" in formatted
        assert "system text" in formatted
        assert "user text" in formatted
        assert "<end_of_turn>" in formatted
        assert "<start_of_turn>model" in formatted

    def test_format_for_llama(self):
        formatted = format_for_llama("system text", "user text")
        assert "[INST]" in formatted
        assert "<<SYS>>" in formatted
        assert "system text" in formatted
        assert "user text" in formatted
        assert "[/INST]" in formatted

    def test_format_for_generic(self):
        formatted = format_for_generic("system text", "user text")
        assert "### System:" in formatted
        assert "### User:" in formatted
        assert "### Assistant:" in formatted

    def test_build_full_prompt_gemma(self):
        context = {"transcript": "test", "events": [], "window_s": 180, "entry_count": 1}
        prompt = build_full_prompt(context, model_format="gemma")
        assert "<start_of_turn>" in prompt
        assert "surgical_phase" in prompt  # from SYSTEM_PROMPT

    def test_build_full_prompt_llama(self):
        context = {"transcript": "test", "events": [], "window_s": 180, "entry_count": 1}
        prompt = build_full_prompt(context, model_format="llama")
        assert "[INST]" in prompt

    def test_build_full_prompt_generic(self):
        context = {"transcript": "test", "events": [], "window_s": 180, "entry_count": 1}
        prompt = build_full_prompt(context, model_format="generic")
        assert "### Assistant:" in prompt

    def test_build_full_prompt_invalid_format(self):
        with pytest.raises(ValueError, match="Unknown model_format"):
            build_full_prompt({}, model_format="chatgpt")

    # ── Response Parsing ──────────────────────────────────

    def test_parse_valid_json(self):
        text = json.dumps({
            "surgical_phase": "induction",
            "phase_confidence": 0.9,
            "medications_active": ["propofol"],
            "vitals_status": {"overall_status": "stable"},
            "devices_active": [],
            "risk_flags": [],
            "predicted_next_step": "Secure airway",
            "time_in_phase_estimate_s": 120,
        })
        result = parse_llm_response(text)
        assert result["surgical_phase"] == "induction"
        assert result["phase_confidence"] == 0.9
        assert "propofol" in result["medications_active"]

    def test_parse_json_with_markdown(self):
        text = '```json\n{"surgical_phase": "closing", "phase_confidence": 0.8}\n```'
        result = parse_llm_response(text)
        assert result["surgical_phase"] == "closing"

    def test_parse_json_with_extra_text(self):
        text = 'Here is the result:\n{"surgical_phase": "incision"}\nDone.'
        result = parse_llm_response(text)
        assert result["surgical_phase"] == "incision"

    def test_parse_invalid_json(self):
        result = parse_llm_response("this is not json at all")
        assert result["surgical_phase"] == "unknown"
        assert result["phase_confidence"] == 0.0

    def test_parse_empty_string(self):
        result = parse_llm_response("")
        assert result["surgical_phase"] == "unknown"

    def test_parse_invalid_phase(self):
        text = json.dumps({"surgical_phase": "teleporting"})
        result = parse_llm_response(text)
        assert result["surgical_phase"] == "unknown"

    def test_parse_confidence_clamped(self):
        text = json.dumps({"phase_confidence": 1.5})
        result = parse_llm_response(text)
        assert result["phase_confidence"] == 1.0

    def test_parse_confidence_negative(self):
        text = json.dumps({"phase_confidence": -0.5})
        result = parse_llm_response(text)
        assert result["phase_confidence"] == 0.0

    def test_validate_state_fills_defaults(self):
        result = _validate_state({})
        assert result["surgical_phase"] == "unknown"
        assert result["medications_active"] == []
        assert result["risk_flags"] == []
        assert result["vitals_status"]["overall_status"] == "stable"

    def test_validate_state_normalizes_types(self):
        result = _validate_state({
            "medications_active": "propofol",  # string instead of list
            "devices_active": 42,              # int instead of list
        })
        assert result["medications_active"] == []  # invalid type → empty
        assert result["devices_active"] == []

    def test_default_state(self):
        state = _default_state()
        assert state["surgical_phase"] == "unknown"
        assert state["phase_confidence"] == 0.0
        assert state["predicted_next_step"] == "Awaiting more context"

    def test_parse_preserves_vitals(self):
        text = json.dumps({
            "surgical_phase": "main_procedure",
            "vitals_status": {
                "overall_status": "stable",
                "heart_rate": 72,
                "blood_pressure": "120/80",
                "spo2": 99,
            },
        })
        result = parse_llm_response(text)
        assert result["vitals_status"]["heart_rate"] == 72
        assert result["vitals_status"]["blood_pressure"] == "120/80"
        assert result["vitals_status"]["spo2"] == 99

    def test_parse_time_estimate_int(self):
        text = json.dumps({"time_in_phase_estimate_s": 300})
        result = parse_llm_response(text)
        assert result["time_in_phase_estimate_s"] == 300

    def test_parse_time_estimate_invalid(self):
        text = json.dumps({"time_in_phase_estimate_s": "soon"})
        result = parse_llm_response(text)
        assert result["time_in_phase_estimate_s"] is None


# ============================================================
# StateEngine Tests
# ============================================================


class TestStateEngine:
    """Test the StateEngine orchestrator."""

    def test_init_mock_mode(self):
        engine = StateEngine(mode="mock")
        assert engine.llm_mode == "mock"

    def test_init_auto_no_model(self):
        engine = StateEngine(mode="auto")
        assert engine.llm_mode == "mock"

    def test_ingest_text(self):
        engine = StateEngine(mode="mock", inference_interval_s=0)
        result = engine.ingest("heart rate 72, patient stable")
        assert "events" in result
        assert isinstance(result["events"], list)
        assert result["inference_triggered"] is True

    def test_ingest_empty_text(self):
        engine = StateEngine(mode="mock")
        result = engine.ingest("")
        assert result["events"] == []
        assert result["inference_triggered"] is False

    def test_ingest_none_text(self):
        engine = StateEngine(mode="mock")
        result = engine.ingest(None)
        assert result["events"] == []

    def test_ingest_whitespace(self):
        engine = StateEngine(mode="mock")
        result = engine.ingest("   ")
        assert result["events"] == []

    def test_ingest_triggers_inference(self):
        engine = StateEngine(mode="mock", inference_interval_s=0)
        engine.ingest("propofol 200mg IV push induction")
        state = engine.current_state
        assert state["surgical_phase"] != "unknown" or state["medications_active"]

    def test_ingest_respects_interval(self):
        engine = StateEngine(mode="mock", inference_interval_s=999)
        result1 = engine.ingest("test text one")
        result2 = engine.ingest("test text two")
        # First should trigger (no previous inference)
        assert result1["inference_triggered"] is True
        # Second should NOT trigger (interval not met)
        assert result2["inference_triggered"] is False

    def test_force_inference(self):
        engine = StateEngine(mode="mock", inference_interval_s=999)
        engine.ingest("propofol 200mg induction beginning")
        state = engine.force_inference()
        assert "surgical_phase" in state

    def test_get_state_has_meta(self):
        engine = StateEngine(mode="mock", inference_interval_s=0)
        engine.ingest("test")
        state = engine.get_state()
        assert "_meta" in state
        assert state["_meta"]["llm_mode"] == "mock"

    def test_get_context(self):
        engine = StateEngine(mode="mock")
        engine.ingest("heart rate 72")
        context = engine.get_context()
        assert "transcript" in context
        assert "heart rate 72" in context["transcript"]

    def test_get_prompt(self):
        engine = StateEngine(mode="mock")
        engine.ingest("incision at midline")
        prompt = engine.get_prompt()
        assert "incision at midline" in prompt
        assert "surgical_phase" in prompt  # from system prompt

    def test_get_state_history(self):
        engine = StateEngine(mode="mock", inference_interval_s=0)
        engine.ingest("induction with propofol")
        engine.ingest("heart rate 72")
        time.sleep(0.01)  # ensure interval passes
        engine.force_inference()
        history = engine.get_state_history()
        assert len(history) >= 1

    def test_get_stats(self):
        engine = StateEngine(mode="mock", inference_interval_s=0)
        engine.ingest("test text")
        stats = engine.get_stats()
        assert "llm" in stats
        assert "buffer" in stats
        assert "state_engine" in stats

    def test_reset(self):
        engine = StateEngine(mode="mock", inference_interval_s=0)
        engine.ingest("propofol 200mg")
        engine.ingest("heart rate 72")
        engine.reset()
        assert engine.inference_count == 0
        state = engine.current_state
        assert state["surgical_phase"] == "unknown"

    def test_full_pipeline_induction(self):
        """Simulate a full induction sequence."""
        engine = StateEngine(mode="mock", inference_interval_s=0)

        # Induction (no pre-op text to avoid phase confusion)
        engine.ingest("beginning induction, administering propofol 200mg IV")
        engine.ingest("fentanyl 100 mcg IV given")
        engine.ingest("rocuronium 50mg for intubation")
        state = engine.force_inference()

        assert state["surgical_phase"] == "induction"
        meds = state["medications_active"]
        assert "propofol" in meds
        assert "fentanyl" in meds
        assert "rocuronium" in meds

    def test_full_pipeline_surgery(self):
        """Simulate a surgical procedure sequence."""
        engine = StateEngine(mode="mock", inference_interval_s=0)

        engine.ingest("skin incision at midline with 10 blade")
        engine.ingest("bovie on 30 watts for cautery")
        engine.ingest("suction please, heart rate 68")
        state = engine.force_inference()

        assert state["surgical_phase"] == "incision"
        assert "electrocautery" in state["devices_active"]
        assert "suction" in state["devices_active"]

    def test_full_pipeline_closing(self):
        """Simulate closing phase."""
        engine = StateEngine(mode="mock", inference_interval_s=0)

        engine.ingest("beginning closure of fascia")
        engine.ingest("subcuticular suture with monocryl")
        state = engine.force_inference()

        assert state["surgical_phase"] == "closing"

    def test_full_pipeline_emergence(self):
        """Simulate emergence/recovery."""
        engine = StateEngine(mode="mock", inference_interval_s=0)

        engine.ingest("giving sugammadex for reversal")
        engine.ingest("patient is waking up, spontaneous breathing")
        state = engine.force_inference()

        assert state["surgical_phase"] == "emergence"
        assert "sugammadex" in state["medications_active"]

    def test_repr(self):
        engine = StateEngine(mode="mock")
        r = repr(engine)
        assert "mock" in r

    def test_concurrent_ingest(self):
        """Test thread safety of concurrent ingestion."""
        import threading

        engine = StateEngine(mode="mock", inference_interval_s=0.1)
        errors = []

        def ingest_worker(text, n):
            try:
                for i in range(n):
                    engine.ingest(f"{text} iteration {i}")
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=ingest_worker, args=("propofol", 10)),
            threading.Thread(target=ingest_worker, args=("heart rate 72", 10)),
            threading.Thread(target=ingest_worker, args=("bovie on", 10)),
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        state = engine.get_state()
        assert "surgical_phase" in state

    def test_inference_count_increments(self):
        engine = StateEngine(mode="mock", inference_interval_s=0)
        assert engine.inference_count == 0
        engine.ingest("test text")
        assert engine.inference_count == 1
        engine.force_inference()
        assert engine.inference_count == 2

    def test_events_extracted_on_ingest(self):
        engine = StateEngine(mode="mock")
        result = engine.ingest("propofol 200mg IV push")
        # Should have medication events from the rule-based extractor
        assert len(result["events"]) > 0
        categories = [e["category"] for e in result["events"]]
        assert "medication" in categories


# ============================================================
# JSON Schema Validation Tests
# ============================================================


class TestJSONSchema:
    """Validate that mock output matches the expected schema."""

    def test_schema_fields_present(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate("induction with propofol")
        parsed = json.loads(result["text"])

        required_fields = [
            "surgical_phase",
            "phase_confidence",
            "medications_active",
            "vitals_status",
            "devices_active",
            "risk_flags",
            "predicted_next_step",
            "time_in_phase_estimate_s",
        ]
        for field in required_fields:
            assert field in parsed, f"Missing field: {field}"

    def test_schema_types(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate("induction propofol heart rate 72 bovie on")
        parsed = json.loads(result["text"])

        assert isinstance(parsed["surgical_phase"], str)
        assert isinstance(parsed["phase_confidence"], (int, float))
        assert isinstance(parsed["medications_active"], list)
        assert isinstance(parsed["vitals_status"], dict)
        assert isinstance(parsed["devices_active"], list)
        assert isinstance(parsed["risk_flags"], list)
        assert isinstance(parsed["predicted_next_step"], str)
        assert isinstance(parsed["time_in_phase_estimate_s"], (int, type(None)))

    def test_schema_phase_valid(self):
        engine = LLMEngine(mode="mock")
        for phase_kw in ["induction", "incision", "closing", "emergence", "recovery"]:
            result = engine.generate(phase_kw)
            parsed = json.loads(result["text"])
            assert parsed["surgical_phase"] in VALID_PHASES

    def test_schema_confidence_range(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate("test")
        parsed = json.loads(result["text"])
        assert 0.0 <= parsed["phase_confidence"] <= 1.0

    def test_vitals_schema(self):
        engine = LLMEngine(mode="mock")
        result = engine.generate("heart rate 72 blood pressure 120/80 spo2 99")
        parsed = json.loads(result["text"])
        vitals = parsed["vitals_status"]
        assert "overall_status" in vitals
        assert vitals["overall_status"] in ["stable", "concerning", "critical"]
