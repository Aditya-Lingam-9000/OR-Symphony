# Kaggle Setup Guide — OR-Symphony Phase 4 Test

> Test MedGemma 4B real inference on Kaggle's free T4 GPU.  
> This guide covers **cloning → setup → model download → running the full pipeline**.

---

## Prerequisites

- A [Kaggle account](https://www.kaggle.com/) (free)
- Create a new **Notebook** with:
  - **Accelerator**: GPU T4 ×2 (or T4 ×1)
  - **Internet**: ON (needed for pip installs and model download)
  - **Persistence**: ON (recommended)

---

## Step-by-Step Instructions

### Step 1: Clone the Repository

```python
# In a Kaggle notebook cell:
!git clone https://github.com/<YOUR_USERNAME>/OR-Symphony.git
%cd OR-Symphony
```

### Step 2: Install Dependencies

```python
# Install core dependencies (skip sounddevice — no mic on Kaggle)
!pip install -q sherpa-onnx>=1.12.0 numpy>=1.24.0 soundfile>=0.12.1

# Check CUDA version
!nvidia-smi

# Install llama-cpp-python WITH CUDA support for T4 GPU
# Option A: Pre-built wheel (fast, ~30s) — TRY THIS FIRST
!pip install llama-cpp-python \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124

# If Option A fails (CUDA version mismatch), try cu121:
# !pip install llama-cpp-python \
#     --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121

# Option B: Build from source (~5-8 min, use if pre-built wheels fail)
# !CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --no-cache-dir --force-reinstall
```

```python
# CRITICAL: Verify GPU support is working
import llama_cpp
print(f"llama-cpp-python version: {llama_cpp.__version__}")

lib = getattr(llama_cpp, "llama_cpp", None)
if lib and hasattr(lib, "llama_supports_gpu_offload"):
    gpu_ok = lib.llama_supports_gpu_offload()
    print(f"GPU offload support: {gpu_ok}")
    if not gpu_ok:
        print("ERROR: CUDA not available! Try Option B (build from source)")
else:
    print("GPU offload: cannot determine (try Option B)")
```

```python
# Verify sherpa-onnx
!python -c "import sherpa_onnx; print('sherpa-onnx OK')"
```

> **IMPORTANT**: The GPU verification MUST show `GPU offload support: True`.  
> If it shows `False`, your inference will run on CPU only (very slow, ~100s per call).  
> Use Option B (build from source) if pre-built wheels don't have CUDA support.

### Step 3: Download the MedGemma GGUF Model

```python
# Download MedGemma 4B IT GGUF (~2 GB)
!pip install -q huggingface_hub

from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    repo_id="unsloth/medgemma-4b-it-GGUF",
    filename="medgemma-4b-it-Q3_K_M.gguf",
    local_dir="models/medgemma"
)
print(f"Model downloaded to: {model_path}")
```

### Step 4: Download the MedASR Model (for WAV processing)

> Skip this step if using `--simulate` mode (simulated transcript).

```python
# Download MedASR ONNX INT8 model (~154 MB)
import subprocess, os

os.makedirs("onnx_models/medasr", exist_ok=True)

# Model
hf_hub_download(
    repo_id="csukuangfj/sherpa-onnx-medasr-ctc-en-int8-2025-12-25",
    filename="model.int8.onnx",
    local_dir="onnx_models/medasr"
)

# Tokens
hf_hub_download(
    repo_id="csukuangfj/sherpa-onnx-medasr-ctc-en-int8-2025-12-25",
    filename="tokens.txt",
    local_dir="onnx_models/medasr"
)

print("MedASR model downloaded.")
```

### Step 5: Run the Full Pipeline Test

#### Option A: Simulated Transcript (recommended first test)

```python
# Uses 8 pre-written surgical transcript chunks covering all phases
# Tests Phase 3 (event extraction) + Phase 4 (real MedGemma inference)

!python scripts/kaggle_phase4_test.py \
    --simulate \
    --model models/medgemma/medgemma-4b-it-Q3_K_M.gguf \
    --gpu-layers -1 \
    --n-ctx 4096
```

#### Option B: WAV File (full Phase 2 + 3 + 4 pipeline)

Upload a WAV file to Kaggle (Add Data → Upload), then:

```python
# Full pipeline: WAV → MedASR → Events → MedGemma → JSON
!python scripts/kaggle_phase4_test.py \
    --wav /kaggle/input/<your-dataset>/sample.wav \
    --model models/medgemma/medgemma-4b-it-Q3_K_M.gguf \
    --gpu-layers -1
```

### Step 6: View the Output

```python
# Read the output text file
import glob

output_files = sorted(glob.glob("outputs/phase4_test_*.txt"))
if output_files:
    latest = output_files[-1]
    print(f"Latest output: {latest}\n")
    with open(latest) as f:
        print(f.read())
```

```python
# Read the parsed JSON state
import json

json_files = sorted(glob.glob("outputs/phase4_test_*.json"))
if json_files:
    latest = json_files[-1]
    with open(latest) as f:
        state = json.load(f)
    print(json.dumps(state, indent=2))
```

### Step 7: Download the Results

```python
# Package the outputs for download
!zip -r phase4_results.zip outputs/

# In Kaggle: right-click phase4_results.zip → Download
# Or use Kaggle's "Save Version" → Output files
```

---

## Recording a WAV File Locally

To test with your own audio, record a 50-60s clip locally:

```bash
# On your local machine (requires sounddevice)
cd D:\OR-Symphony
python scripts/mic_test.py --duration 60 --output sample_surgery.wav
```

Then upload `sample_surgery.wav` to Kaggle as a dataset.

**Suggested script** — read out these surgical phrases while recording:

> "Okay, surgical timeout. Patient is John Smith. We are performing an
> appendectomy. Allergies: none. Antibiotics have been given."
>
> "Let's proceed with induction. Administering fentanyl 100 micrograms
> and propofol 200 milligrams. Patient is asleep. Giving rocuronium.
> Intubating now. Good view, tube is secured."
>
> "Prepping the abdomen with chlorhexidine. Drapes are up."
>
> "Making the incision with a 15 blade. Bovie on 30 watts."
>
> "Heart rate 78, blood pressure 120 over 80, sats 99."
>
> "Appendix is identified. Dividing the mesoappendix. Ligating the base.
> Stapling across the base. Appendix is removed."
>
> "Checking hemostasis. Irrigating. The field looks clean."
>
> "Closing the fascia with vicryl. Skin with monocryl."
>
> "Turning off anesthesia. Giving sugammadex for reversal. Patient is
> waking up. Extubating. Patient is moving all extremities."

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `llama-cpp-python` build fails | Ensure GPU accelerator is enabled. Try: `!CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --force-reinstall --no-cache-dir` |
| `unknown model architecture: 'gemma3'` | Your llama-cpp-python is too old. Rebuild from source (Step 2) |
| GPU 0%, CPU 400% | CUDA not linked — reinstall with pre-built CUDA wheel: `pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124` |
| 1 token generated, empty output | Old issue — fixed. Ensure you have the latest code (`git pull`). Uses `create_chat_completion` now |
| Out of memory | Reduce `--n-ctx` to 2048, or use Q2_K quantization |
| MedASR import error | Run Step 4 (model download) first |
| `No module named 'src'` | Ensure you `%cd OR-Symphony` first (Step 1) |
| Slow inference | Verify GPU is being used: check GPU diagnostics in script output |

---

## Expected Output

The test script generates a comprehensive output file with:

1. **Phase 2 — MedASR Output**: Per-chunk transcription with timing
2. **Phase 3 — Event Extraction**: Medications, vitals, devices detected
3. **Phase 4 — MedGemma Output**: Raw LLM response + parsed JSON state
4. **Progressive Inference**: How the surgical state evolves chunk-by-chunk
5. **Summary**: Final state with all fields

Example parsed state from MedGemma:

```json
{
  "surgical_phase": "emergence",
  "phase_confidence": 0.92,
  "medications_active": ["propofol", "fentanyl", "rocuronium", "sugammadex"],
  "vitals_status": {
    "overall_status": "stable",
    "heart_rate": 72,
    "blood_pressure": "118/76",
    "spo2": 99
  },
  "devices_active": ["electrocautery", "ventilator"],
  "risk_flags": [],
  "predicted_next_step": "Transfer patient to PACU for post-operative monitoring",
  "time_in_phase_estimate_s": 300
}
```

---

## Alternative: Lightning AI

If Kaggle GPU quota is exhausted, use [Lightning AI](https://lightning.ai/):

1. Create a new Studio → GPU (A10G or L4)
2. Open terminal
3. Follow the same steps above (clone → install → download → run)
4. Lightning AI gives more persistent storage and longer runtimes

---

## What Gets Pushed to GitHub

The `.gitignore` is configured so that only **code** is pushed:

| Pushed (tracked) | NOT pushed (gitignored) |
|-------------------|------------------------|
| `src/` (all Python source) | `models/` (GGUF files ~2GB) |
| `tests/` (all test files) | `onnx_models/*.onnx` (~154MB) |
| `scripts/` (test scripts) | `outputs/` (generated reports) |
| `schemas/` | `.venv/` (virtual environment) |
| `requirements.txt` | `*.wav` (audio recordings) |
| `IMPLEMENTATION_TRACKER.md` | `__pycache__/` |
| `KAGGLE_GUIDE.md` | `.env` (secrets) |
| `.gitignore` | |

Models are downloaded fresh on Kaggle (Step 3-4).
