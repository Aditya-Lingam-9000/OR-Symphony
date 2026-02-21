# OR-Symphony: Implementation Tracker

> **Project**: OR-Symphony — The Predictive Surgical State Engine  
> **Start Date**: 2026-02-21  
> **Hardware**: AMD Ryzen 3, 8GB RAM, No GPU  
> **Status**: 🔄 IN PROGRESS

---

## Overview

Convert live OR audio → structured JSON tracking surgical phase, device states, medications, and predicted next steps using MedASR (ONNX INT8) + MedGemma 4B (GGUF Q3_K_M via llama-cpp-python).

## End-to-End Flow

```
Microphone
  │
  ▼
[Phase 1] Audio Capture (sounddevice, 7s chunks, 2s overlap)
  │
  ▼
[Phase 2] MedASR (ONNX INT8, ~105MB, CPU) → Raw Transcript
  │
  ▼
[Phase 3] Rolling Buffer (3 min window) + Rule-Based Event Extractor
  │
  ▼
[Phase 4] MedGemma 4B (GGUF Q3_K_M, ~2.1GB, llama-cpp-python) → Structured JSON
  │
  ▼
[Phase 5] FastAPI (/state, /override, /metrics, WebSocket)
  │
  ▼
[Phase 6] React Frontend (Visual OR Digital Twin)
  │
  ▼
[Phase 7] Testing Matrix (Unit → Integration → System)
  │
  ▼
[Phase 8] Logging, Safety, Audit
  │
  ▼
[Phase 9] CI/CD + GitHub Workflow
```

---

## Phase Status

| Phase | Name | Status | Started | Completed | Notes |
|-------|------|--------|---------|-----------|-------|
| 0 | Repo + Environment | ✅ COMPLETE | 2026-02-21 | 2026-02-21 | All deps installed, 15/15 imports pass |
| 1 | Audio Capture & Preprocessing | ✅ COMPLETE | 2026-02-21 | 2026-02-21 | 30/30 tests pass, 4 files created |
| 2 | MedASR Pipeline (ONNX INT8) | ✅ COMPLETE | 2026-02-21 | 2026-02-21 | 38/38 tests pass, sherpa-onnx v1.12.25, model 154MB |
| 3 | Rolling Memory + Event Extractor | ✅ COMPLETE | 2026-02-21 | 2026-02-21 | 67/67 tests pass, 6 event categories, ~100 regex patterns |
| 4 | MedGemma State Engine (GGUF) | ✅ COMPLETE | 2026-02-21 | 2026-02-21 | 80/80 tests pass, mock mode local, real mode Kaggle/Lightning AI |
| 5 | API Layer (FastAPI) | ⬜ NOT STARTED | — | — | |
| 6 | Frontend (React Visual OR) | ⬜ NOT STARTED | — | — | |
| 7 | Testing Matrix | ⬜ NOT STARTED | — | — | Lightning AI for integration |
| 8 | Logging, Safety, Audit | ⬜ NOT STARTED | — | — | |
| 9 | CI/CD + GitHub Workflow | ⬜ NOT STARTED | — | — | |

---

## Hardware Constraints

- **CPU**: AMD Ryzen 3 (supports AVX2)
- **RAM**: 8GB total (~4.5-5.5GB available for app)
- **GPU**: None locally
- **Lightning AI**: Free GPU credits (T4) — used sparingly at Phase 4 benchmark + Phase 7 integration only
- **OS**: Windows

## RAM Budget

| Component | Estimated RAM |
|-----------|--------------|
| OS + background | ~3.0 GB |
| MedASR ONNX INT8 | ~0.5 GB |
| MedGemma GGUF Q3_K_M | ~2.5 GB |
| Python + FastAPI + buffers | ~0.5 GB |
| **Total** | **~6.5 GB** |

## Key Technical Decisions

1. **MedASR**: Pre-quantized ONNX INT8 from `csukuangfj/sherpa-onnx-medasr-ctc-en-int8-2025-12-25` (~105MB)
2. **MedGemma**: GGUF Q3_K_M from `unsloth/medgemma-4b-it-GGUF` (~2.1GB) via `llama-cpp-python` (ONNX not feasible for 4B autoregressive LLM)
3. **Audio**: `sounddevice` (not PyAudio — cleaner Windows install)
4. **Transformers**: Must install from GitHub (`>= 5.0.0` for MedASR compatibility)
5. **Architecture**: Sequential processes — MedASR + MedGemma fit together in 8GB RAM

---

## File Tree (updated per phase)

```
d:\OR-Symphony\
├── IMPLEMENTATION_TRACKER.md       ← this file
├── README.md
├── LICENSE
├── .gitignore
├── .env.example
├── pyproject.toml
├── requirements.txt
├── reports/
│   ├── phase0_plan.md
│   ├── phase1_plan.md
│   └── phase2_plan.md
├── src/
│   ├── __init__.py
│   ├── ingest/
│   │   ├── __init__.py
│   │   ├── mic_stream.py
│   │   └── audio_preprocess.py
│   ├── asr/
│   │   ├── __init__.py
│   │   ├── medasr_pipeline.py
│   │   └── postprocess.py
│   ├── state/
│   │   ├── __init__.py
│   │   ├── rolling_buffer.py
│   │   ├── event_extractor.py
│   │   ├── llm_engine.py
│   │   ├── prompt_templates.py
│   │   └── state_engine.py
│   ├── api/
│   │   └── __init__.py
│   └── utils/
│       ├── __init__.py
│       └── device.py
├── tests/
│   ├── __init__.py
│   ├── test_audio_ingest.py
│   ├── test_asr.py
│   ├── test_state.py
│   └── test_state_engine.py
├── scripts/
│   ├── mic_test.py
│   ├── asr_test.py
│   ├── buffer_test.py
│   └── live_phase2_phase3_test.py
├── examples/
│   └── samples/
├── schemas/
├── onnx_models/
├── models/
└── frontend/
```

---

## Changelog

### 2026-02-21
- **Phase 0 started**: Creating repo skeleton, dependencies, and environment setup.
- **Phase 0 completed**: 22 files, 15/15 imports pass, git commit `73e3759`.
  - **Note**: `llama-cpp-python` installed v0.2.26 from pre-built wheel (GCC 6.3 too old for source build). Functional for GGUF inference.
  - **System**: AMD64 Family 23 Model 24, 4 cores, CPU-only, Python 3.11.9.
- **Phase 1 started**: Audio Capture & Preprocessing.
- **Phase 1 completed**: 4 source files, 30/30 unit tests pass.
  - `src/ingest/mic_stream.py` — MicrophoneStream with 7s chunks, 2s overlap, callback-based capture.
  - `src/ingest/audio_preprocess.py` — normalize, resample, silence detection, WAV I/O.
  - `scripts/mic_test.py` — CLI mic recorder with WAV output.
  - `tests/test_audio_ingest.py` — 30 tests covering chunking, overlap, normalization, silence detection, WAV round-trip, conversions.
- **Phase 2 started**: MedASR Pipeline (ONNX INT8).
- **Phase 2 completed**: 4 source files, 38/38 unit tests pass.
  - Installed `sherpa-onnx` v1.12.25 (official runtime for MedASR ONNX).
  - Downloaded model: `model.int8.onnx` (154MB) + `tokens.txt` to `onnx_models/medasr/`.
  - `src/asr/medasr_pipeline.py` — MedASRPipeline class using sherpa-onnx OfflineRecognizer.
  - `src/asr/postprocess.py` — Spoken punctuation → real punctuation, whitespace normalization, sentence capitalization.
  - `scripts/asr_test.py` — CLI live-record or WAV-file transcription test.
  - `tests/test_asr.py` — 38 tests: 24 post-processing + 14 model-based (incl. RTF < 1.0 check).
- **Phase 3 started**: Rolling Memory + Event Extractor.
- **Phase 3 completed**: 4 source files, 67/67 unit tests pass.
  - `src/state/rolling_buffer.py` — RollingBuffer with 3-min sliding window, timestamped entries, thread-safe, LLM context builder.
  - `src/state/event_extractor.py` — EventExtractor with 6 categories (medication, vital_sign, procedure, phase, device, alert), ~100 regex patterns.
  - `scripts/buffer_test.py` — Simulated surgical transcript stream demonstrating buffer + events.
  - `tests/test_state.py` — 67 tests: 20 buffer, 31 extractor, 8 general, 4 integration, 4 threading.
- **Phase 4 started**: MedGemma State Engine.
- **Phase 4 completed**: 3 source files, 80/80 unit tests pass. Total: 215/215.
  - **Blocker**: `llama-cpp-python` v0.3.2 (latest pre-built) lacks Gemma 3 support. No pre-built Windows wheel exists with Gemma 3. Source build requires CMake/MSVC.
  - **Solution**: Mock mode for local development. Real inference on Kaggle (free GPU) / Lightning AI.
  - `src/state/llm_engine.py` — LLMEngine with real/mock/auto modes. Mock: keyword-based phase detection with rfind (latest-keyword-wins), medication/vital/device/risk extraction, next-step prediction.
  - `src/state/prompt_templates.py` — SYSTEM_PROMPT, 12 valid surgical phases, build_state_prompt(), build_context_prompt(), Gemma/Llama/generic chat format templates, parse_llm_response() with JSON extraction + validation.
  - `src/state/state_engine.py` — StateEngine orchestrator: ingest() → extract events → buffer → LLM inference (configurable interval). Thread-safe, state history, stats tracking.
  - `tests/test_state_engine.py` — 80 tests: 24 LLM engine mock, 24 prompt templates, 22 state engine, 5 JSON schema + 5 pipeline integration.
