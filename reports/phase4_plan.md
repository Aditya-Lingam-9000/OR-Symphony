# Phase 4: MedGemma State Engine (GGUF)

> **Status**: 🔄 IN PROGRESS  
> **Started**: 2026-02-21  
> **Depends on**: Phase 3 (Rolling Buffer + Event Extractor)

---

## Objective

Build the LLM inference layer that converts rolling transcript context + extracted
events into a structured JSON surgical state using MedGemma 4B (GGUF Q3_K_M)
via llama-cpp-python.

---

## Model Details

| Property | Value |
|----------|-------|
| Repo | `unsloth/medgemma-4b-it-GGUF` |
| File | `medgemma-4b-it-Q3_K_M.gguf` |
| Size | 2.098 GB |
| Params | 4B |
| Quantization | Q3_K_M (3-bit, medium) |
| Runtime | `llama-cpp-python` v0.2.26 (CPU basic) |
| Context length | 8192 tokens (model default) |
| n_ctx used | 2048 (to save RAM) |
| n_threads | 4 (all cores) |
| n_gpu_layers | 0 (CPU only) |

## RAM Impact

| Before Phase 4 | After Phase 4 |
|----------------|---------------|
| OS ~3.0 GB | OS ~3.0 GB |
| MedASR ~0.5 GB | MedASR ~0.5 GB |
| Python ~0.3 GB | Python ~0.3 GB |
| — | MedGemma ~2.5 GB |
| **~3.8 GB** | **~6.3 GB** |

Fits in 8GB with ~1.7GB headroom.

---

## Architecture

```
RollingBuffer.get_context_for_llm()
         │
         ▼
  ┌──────────────┐
  │ PromptBuilder │  ← builds system + user prompt from context + events
  │  (prompt_builder.py) │
  └──────┬───────┘
         │  formatted prompt string
         ▼
  ┌──────────────┐
  │ MedGemmaEngine│  ← loads GGUF, calls llama-cpp-python
  │  (medgemma_engine.py)│
  └──────┬───────┘
         │  raw LLM text output
         ▼
  ┌──────────────┐
  │ ResponseParser│  ← extracts + validates JSON from LLM output
  │  (response_parser.py)│
  └──────┬───────┘
         │  SurgicalState dict
         ▼
    FastAPI (Phase 5)
```

---

## Files to Create

| File | Purpose |
|------|---------|
| `schemas/surgical_state.json` | JSON Schema for the structured output |
| `src/llm/__init__.py` | Package init |
| `src/llm/prompt_builder.py` | Build prompts from rolling buffer context |
| `src/llm/medgemma_engine.py` | GGUF model loading + inference |
| `src/llm/response_parser.py` | Parse and validate LLM JSON output |
| `scripts/medgemma_test.py` | Manual test script |
| `tests/test_llm.py` | Unit tests |

---

## Output JSON Schema (simplified)

```json
{
  "surgical_phase": "induction",
  "phase_confidence": 0.9,
  "vitals": {
    "heart_rate": {"value": 72, "unit": "bpm", "status": "normal"},
    "blood_pressure": {"systolic": 120, "diastolic": 80, "unit": "mmHg", "status": "normal"},
    "spo2": {"value": 98, "unit": "%", "status": "normal"}
  },
  "medications": [
    {"name": "propofol", "dose": "200mg", "route": "IV push"}
  ],
  "devices": ["bovie", "suction"],
  "alerts": [
    {"type": "blood_loss", "detail": "EBL 350ml", "severity": "moderate"}
  ],
  "predicted_next": ["Monitor vitals", "Continue dissection"],
  "summary": "Patient in maintenance phase. Vitals stable."
}
```

---

## Performance Expectations (CPU-only, Ryzen 3)

- **Prompt tokens**: ~500-800 (context + events + system)
- **Output tokens**: ~150-300 (compact JSON)
- **Inference speed**: ~3-5 tok/s on Q3_K_M CPU
- **Estimated inference time**: 30-90s per cycle
- **Target cycle**: Every 60-90s (adjusted from spec's 15s — CPU-realistic)

> **Note**: The original spec targets 15s cycles. On CPU-only Ryzen 3, this
> is not achievable with a 4B model. Real performance will be measured and
> the cycle time will be set to actual_inference_time + 5s buffer. Lightning AI
> GPU (T4) can hit sub-10s if needed.

---

## Sanity Checks

| # | Check | Status |
|---|-------|--------|
| 1 | Model downloaded to `models/medgemma/` | ⬜ |
| 2 | `Llama(model_path=...)` loads without crash | ⬜ |
| 3 | RAM stays under 7GB with model loaded | ⬜ |
| 4 | PromptBuilder formats context correctly | ⬜ |
| 5 | LLM generates valid JSON output | ⬜ |
| 6 | ResponseParser validates and extracts state | ⬜ |
| 7 | All unit tests pass | ⬜ |
| 8 | Manual test script runs end-to-end | ⬜ |

---

## Completion Report

- **Tests**: —/— pass
- **Inference time**: — s/cycle
- **RAM usage**: — GB
- **Git commit**: —
