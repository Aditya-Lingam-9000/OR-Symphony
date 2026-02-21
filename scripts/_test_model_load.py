"""Quick test: load MedGemma GGUF and run one inference."""
import time
from llama_cpp import Llama

print("Loading MedGemma 4B Q3_K_M...")
t0 = time.perf_counter()
model = Llama(
    model_path="models/medgemma/medgemma-4b-it-Q3_K_M.gguf",
    n_ctx=2048,
    n_threads=2,
    n_gpu_layers=0,
    verbose=False,
)
load_time = time.perf_counter() - t0
print(f"Model loaded in {load_time:.1f}s  |  n_ctx={model.n_ctx()}")

print("\nRunning inference: 'What is heart rate?'")
t0 = time.perf_counter()
result = model.create_chat_completion(
    messages=[{"role": "user", "content": "What is heart rate? Answer in one sentence."}],
    max_tokens=60,
    temperature=0.1,
)
infer_time = time.perf_counter() - t0
answer = result["choices"][0]["message"]["content"]
print(f"Inference took {infer_time:.1f}s")
print(f"Answer: {answer}")

del model
print("\nModel unloaded. Test PASSED.")
