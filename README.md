# OR-Symphony: The Predictive Surgical State Engine

> **⚠️ RESEARCH PROTOTYPE ONLY — NOT FOR CLINICAL USE**  
> This project is a research prototype. It has NOT been validated for clinical decision-making, is NOT approved by any regulatory body (FDA, CE, etc.), and MUST NOT be integrated with real medical device control loops without regulatory approvals and clinical trials. All inferred recommendations require manual human confirmation before any clinical action.

---

## Overview

OR-Symphony converts an unstructured, live audio stream of surgical chatter into a highly structured, dynamically updating JSON file that tracks:

- **Current surgical phase** (Phase 0–6 of the surgical workflow)
- **Parallel/sequential device states** (ECG, SpO2, Ventilator, ESU, BP cuff, etc.)
- **Medication schedules** with timing and status
- **Timeline of actions** with actor attribution
- **Predicted next steps** based on a surgical coordination ruleset

It creates a **Digital Twin** of the operating room by using:
- **MedASR** (Google) — a 105M-parameter Conformer-based medical speech-to-text model
- **MedGemma 4B** (Google) — a medical-domain LLM used as a structured state inference engine

## Architecture

```
Microphone → Audio Chunks (7s, 2s overlap)
    → MedASR (ONNX INT8, CPU) → Transcript
    → Rolling Buffer (3 min window) + Event Extractor
    → MedGemma 4B (GGUF Q3_K_M, CPU) → Structured JSON
    → FastAPI (/state endpoint)
    → React Frontend (Visual OR Dashboard)
```

## Hardware Requirements

| Component | Minimum |
|-----------|---------|
| CPU | AMD Ryzen 3 or equivalent |
| RAM | 8 GB |
| GPU | None required (CPU inference) |
| Storage | ~5 GB (models + dependencies) |
| OS | Windows 10/11, Linux, macOS |

## Quick Start

```bash
git clone <repo-url>
cd OR-Symphony
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Project Structure

```
OR-Symphony/
├── src/
│   ├── ingest/      # Audio capture & preprocessing
│   ├── asr/         # MedASR ONNX inference
│   ├── state/       # Rolling buffer, event extraction, MedGemma engine
│   ├── api/         # FastAPI service
│   └── utils/       # Device detection, helpers
├── tests/           # Unit & integration tests
├── scripts/         # Utility scripts (download models, benchmarks)
├── schemas/         # JSON schemas for surgery state & ruleset
├── onnx_models/     # MedASR ONNX INT8 model files
├── models/          # MedGemma GGUF model files
├── frontend/        # React visual orchestrator
├── examples/        # Sample audio & config
├── reports/         # Phase implementation plans & reports
└── requirements.txt
```

## Models Used

### MedASR (google/medasr)
- **Architecture**: Conformer CTC (105M parameters)
- **Input**: 16kHz mono audio
- **Output**: Medical transcript text
- **Runtime**: ONNX INT8 (~105MB) via onnxruntime CPUExecutionProvider
- **WER**: 4.6% on radiology dictation (with 6-gram LM)

### MedGemma 4B IT (google/medgemma-4b-it)
- **Architecture**: Gemma 3 decoder-only transformer (4B parameters)
- **Input**: System prompt (surgical ruleset) + rolling transcript
- **Output**: Structured JSON (surgery state, device matrix, medications, predictions)
- **Runtime**: GGUF Q3_K_M (~2.1GB) via llama-cpp-python
- **Usage**: Structured data extraction, NOT open conversation

## License

Apache License 2.0 — See [LICENSE](LICENSE)

## Disclaimer

This software is provided "as is" for research and educational purposes only. The authors and contributors are not responsible for any clinical decisions made based on the output of this system. Always consult qualified medical professionals for clinical decision-making.

## References

- [MedASR on HuggingFace](https://huggingface.co/google/medasr)
- [MedGemma on HuggingFace](https://huggingface.co/google/medgemma-4b-it)
- [Health AI Developer Foundations](https://developers.google.com/health-ai-developer-foundations)
