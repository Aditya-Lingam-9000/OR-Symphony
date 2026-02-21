"""Download MedGemma GGUF model."""
from huggingface_hub import hf_hub_download
import time

print("Downloading medgemma-4b-it-Q3_K_M.gguf (~2.1GB)...")
print("This may take 10-20 minutes depending on connection speed.")
t0 = time.time()

path = hf_hub_download(
    repo_id="unsloth/medgemma-4b-it-GGUF",
    filename="medgemma-4b-it-Q3_K_M.gguf",
    local_dir="models/medgemma",
)

elapsed = time.time() - t0
import os
size_mb = os.path.getsize(path) / 1e6
print(f"Done! {size_mb:.1f} MB downloaded in {elapsed:.0f}s")
print(f"Saved to: {path}")
