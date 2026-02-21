# Phase 0: Repo + Environment — Detailed Implementation Plan

> **Status**: ✅ COMPLETE  
> **Started**: 2026-02-21  
> **Completed**: 2026-02-21  
> **Goal**: Create a clean, reproducible project skeleton with all dependencies installed and verified.

---

## What We Are Doing

Phase 0 sets the **foundation** for the entire OR-Symphony project. No models, no audio, no AI — just a properly structured Python project that every subsequent phase builds on top of.

### Specifically:
1. **Folder structure**: Create all directories (`src/`, `tests/`, `scripts/`, `schemas/`, `onnx_models/`, `models/`, `frontend/`, `reports/`, `examples/`)
2. **Project config**: `pyproject.toml`, `requirements.txt`, `.gitignore`, `LICENSE`, `README.md`, `.env.example`
3. **Source stubs**: Empty `__init__.py` files in all Python packages (`src/ingest/`, `src/asr/`, `src/state/`, `src/api/`, `src/utils/`)
4. **Device utility**: `src/utils/device.py` — CPU/CUDA detection helper used throughout the project
5. **Virtual environment**: Create `.venv`, install all dependencies, verify imports work

## What Comes Next (Phase 1)

Phase 1 will implement the **audio capture layer** — using `sounddevice` to capture live microphone audio in 7-second overlapping chunks. Phase 0 ensures `sounddevice` and all other dependencies are installed and importable.

## How This Fits in the End-to-End Flow

```
[Phase 0] ← YOU ARE HERE
    │
    │  Creates the skeleton and installs:
    │  - sounddevice (for Phase 1: audio capture)
    │  - onnxruntime (for Phase 2: MedASR inference)
    │  - llama-cpp-python (for Phase 4: MedGemma inference)
    │  - fastapi/uvicorn (for Phase 5: API)
    │  - pytest (for Phase 7: testing)
    │
    ▼
[Phase 1] Audio Capture (will use sounddevice from this phase's install)
```

---

## Step-by-Step Tasks

### Task 0.1: Create folder structure
- [x] `reports/`
- [ ] `src/ingest/`, `src/asr/`, `src/state/`, `src/api/`, `src/utils/`
- [ ] `tests/`
- [ ] `scripts/`
- [ ] `examples/samples/`
- [ ] `schemas/`
- [ ] `onnx_models/`
- [ ] `models/`
- [ ] `frontend/`

### Task 0.2: Create project files
- [x] `IMPLEMENTATION_TRACKER.md`
- [x] `reports/phase0_plan.md` (this file)
- [ ] `README.md` — project description + research-only disclaimer
- [ ] `LICENSE` — Apache 2.0
- [ ] `.gitignore` — Python, Node, models, .env, .venv
- [ ] `pyproject.toml` — project metadata and tool configs
- [ ] `requirements.txt` — all Python dependencies
- [ ] `.env.example` — configuration template

### Task 0.3: Create source stubs
- [ ] `src/__init__.py`
- [ ] `src/ingest/__init__.py`
- [ ] `src/asr/__init__.py`
- [ ] `src/state/__init__.py`
- [ ] `src/api/__init__.py`
- [ ] `src/utils/__init__.py`
- [ ] `src/utils/device.py` — CPU/CUDA auto-detection
- [ ] `tests/__init__.py`

### Task 0.4: Setup virtual environment
- [ ] `python -m venv .venv`
- [ ] Activate venv
- [ ] `pip install --upgrade pip setuptools wheel`
- [ ] `pip install -r requirements.txt`

### Task 0.5: Sanity check
- [ ] Run: `python -c "import onnxruntime, sounddevice, soundfile; print('ok')"`
- [ ] Verify all imports pass
- [ ] Document any issues

### Task 0.6: Git init + first commit
- [ ] `git init`
- [ ] `git add .`
- [ ] `git commit -m "phase0: repo skeleton & deps"`

---

## Dependencies (requirements.txt)

| Package | Purpose | Phase Used |
|---------|---------|------------|
| `sounddevice` | Microphone capture | 1 |
| `soundfile` | WAV read/write | 1, 2 |
| `librosa` | Audio resampling | 1, 2 |
| `onnxruntime` | MedASR ONNX inference | 2 |
| `onnx` | ONNX model inspection | 2 |
| `huggingface_hub` | Model download | 2, 4 |
| `transformers` | MedASR processor/tokenizer | 2 |
| `llama-cpp-python` | MedGemma GGUF inference | 4 |
| `fastapi` | REST API | 5 |
| `uvicorn[standard]` | ASGI server | 5 |
| `websockets` | WebSocket support | 5 |
| `aiofiles` | Async file I/O | 5 |
| `jsonschema` | JSON validation | 3, 4 |
| `python-dotenv` | .env loading | All |
| `pytest` | Testing | 7 |
| `pytest-cov` | Coverage | 7 |
| `pytest-asyncio` | Async test support | 7 |
| `httpx` | API testing | 7 |
| `black` | Code formatting | All |
| `ruff` | Linting | All |
| `numpy` | Array ops | All |

---

## Sanity Check Criteria

| Check | Expected | Status |
|-------|----------|--------|
| `import onnxruntime` | No error | ✅ PASS |
| `import sounddevice` | No error | ✅ PASS |
| `import soundfile` | No error | ✅ PASS |
| `import librosa` | No error | ✅ PASS |
| `import fastapi` | No error | ✅ PASS |
| `import jsonschema` | No error | ✅ PASS |
| `import llama_cpp` | No error | ✅ PASS |
| `import numpy` | No error | ✅ PASS |
| Python version >= 3.10 | Yes | ✅ PASS (3.11.9) |

---

## Known Risks / Notes

- `llama-cpp-python` on Windows may need C++ build tools (MSVC). If install fails, we'll use pre-built wheels.
- `transformers >= 5.0.0` needed for MedASR — must install from GitHub.
- `sounddevice` bundles PortAudio on Windows — should install cleanly via pip.
- Total install size estimated: ~2-3 GB (mostly PyTorch if pulled as transitive dep — we'll try to avoid it).

---

## Completion Report

- **Files created**: 22 files (README.md, LICENSE, .gitignore, pyproject.toml, requirements.txt, .env.example, src/__init__.py, src/ingest/__init__.py, src/asr/__init__.py, src/state/__init__.py, src/api/__init__.py, src/utils/__init__.py, src/utils/device.py, tests/__init__.py, 6x .gitkeep, IMPLEMENTATION_TRACKER.md, reports/phase0_plan.md)
- **Commands executed**: `python -m venv .venv`, `pip install --upgrade pip setuptools wheel`, `pip install sounddevice soundfile librosa numpy`, `pip install onnxruntime onnx huggingface_hub`, `pip install fastapi uvicorn[standard] websockets aiofiles jsonschema python-dotenv`, `pip install pytest pytest-cov pytest-asyncio httpx black ruff`, `pip install llama-cpp-python` (pre-built wheel v0.2.26), `git init`, `git commit`
- **Tests run**: 15/15 import sanity checks (ALL PASSED), device.py system info test (PASSED)
- **Artifacts**: Git commit `73e3759` on `main` branch
- **Issues encountered**: `llama-cpp-python` failed source build (GCC 6.3 too old, no MSVC). Resolved by using pre-built wheel v0.2.26 from jllllll/llama-cpp-python-cuBLAS-wheels.
- **System detected**: AMD64 Family 23 Model 24, 4 cores, Windows 10, Python 3.11.9, CPU-only, ONNX CPUExecutionProvider
- **Next**: Phase 1 (Audio Capture & Preprocessing)

**PHASE 0 COMPLETE.** Files: 22. Commands: 8. Tests: 15/15 (PASS). Artifacts: git commit 73e3759. Next: feature/phase1.
