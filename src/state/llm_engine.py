"""
LLM inference engine for OR-Symphony.

Wraps llama-cpp-python for MedGemma GGUF inference, with a built-in
MockEngine for local development on machines without GPU or compatible
llama-cpp-python builds.

Modes:
  - "real"  : Loads the GGUF model via llama-cpp-python. Requires a
              version that supports Gemma 3 architecture (>= 0.3.8+).
              Best used on Kaggle (free T4 GPU) or Lightning AI.
  - "mock"  : Returns deterministic structured JSON without loading any
              model. Used for local pipeline testing & unit tests.

Usage:
    # Real mode (Kaggle / Lightning AI)
    engine = LLMEngine(model_path="models/medgemma/medgemma-4b-it-Q3_K_M.gguf")

    # Mock mode (local development)
    engine = LLMEngine(mode="mock")

    # Generate structured state from transcript context
    result = engine.generate(prompt_text, max_tokens=512)
"""

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class LLMEngine:
    """Unified LLM engine with real and mock inference modes.

    The engine is designed to be model-agnostic — any GGUF model
    compatible with llama-cpp-python can be used. MedGemma 4B IT
    GGUF (Q3_K_M) is the primary target.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        mode: str = "auto",
        n_ctx: int = 4096,
        n_threads: int = 4,
        n_gpu_layers: int = 0,
        temperature: float = 0.1,
        verbose: bool = False,
    ):
        """Initialize the LLM engine.

        Args:
            model_path: Path to GGUF model file. Required for real mode.
            mode: "real" (load model), "mock" (fake responses), or
                  "auto" (try real, fall back to mock).
            n_ctx: Context window size in tokens.
            n_threads: CPU threads for inference.
            n_gpu_layers: Number of layers to offload to GPU (0 = CPU only,
                -1 = all layers on GPU).
            temperature: Sampling temperature. Lower = more deterministic.
            verbose: Whether to print llama.cpp debug output.

        Raises:
            FileNotFoundError: If mode="real" and model_path doesn't exist.
            RuntimeError: If mode="real" and model fails to load.
        """
        self._temperature = temperature
        self._n_ctx = n_ctx
        self._model = None
        self._mode = "mock"  # will be updated below
        self._model_path = model_path
        self._load_time_s = 0.0
        self._total_calls = 0
        self._total_tokens_generated = 0

        if mode == "auto":
            if model_path and Path(model_path).exists():
                try:
                    self._load_model(model_path, n_ctx, n_threads, n_gpu_layers, verbose)
                    self._mode = "real"
                except Exception as e:
                    logger.warning(
                        f"Auto mode: model load failed ({e}), falling back to mock"
                    )
                    self._mode = "mock"
            else:
                logger.info("Auto mode: no model path or file missing → mock mode")
                self._mode = "mock"

        elif mode == "real":
            if not model_path:
                raise ValueError("model_path required for real mode")
            if not Path(model_path).exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            self._load_model(model_path, n_ctx, n_threads, n_gpu_layers, verbose)
            self._mode = "real"

        elif mode == "mock":
            self._mode = "mock"
            logger.info("LLMEngine initialized in MOCK mode (no model loaded)")

        else:
            raise ValueError(f"Unknown mode: {mode!r}. Use 'real', 'mock', or 'auto'.")

    def _load_model(
        self,
        model_path: str,
        n_ctx: int,
        n_threads: int,
        n_gpu_layers: int,
        verbose: bool,
    ):
        """Load the GGUF model via llama-cpp-python."""
        from llama_cpp import Llama

        logger.info(f"Loading GGUF model: {model_path}")
        t0 = time.time()

        self._model = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            verbose=verbose,
        )

        self._load_time_s = time.time() - t0
        logger.info(f"Model loaded in {self._load_time_s:.1f}s")

    @property
    def mode(self) -> str:
        """Current engine mode: 'real' or 'mock'."""
        return self._mode

    @property
    def is_real(self) -> bool:
        """True if using a real model."""
        return self._mode == "real"

    @property
    def stats(self) -> Dict[str, Any]:
        """Engine statistics."""
        return {
            "mode": self._mode,
            "model_path": self._model_path,
            "load_time_s": round(self._load_time_s, 2),
            "total_calls": self._total_calls,
            "total_tokens_generated": self._total_tokens_generated,
            "n_ctx": self._n_ctx,
        }

    def check_gpu(self) -> Dict[str, Any]:
        """Check GPU availability and offloading status.

        Returns diagnostic info about GPU support in the current
        llama-cpp-python build.
        """
        info = {"gpu_offload_requested": self._model is not None, "gpu_available": False}

        try:
            import llama_cpp
            info["llama_cpp_version"] = getattr(llama_cpp, "__version__", "unknown")

            # Check if GPU offload is supported in this build
            lib = getattr(llama_cpp, "llama_cpp", None)
            if lib and hasattr(lib, "llama_supports_gpu_offload"):
                info["gpu_available"] = bool(lib.llama_supports_gpu_offload())
        except Exception as e:
            info["error"] = str(e)

        return info

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: Optional[float] = None,
        stop: Optional[list] = None,
    ) -> Dict[str, Any]:
        """Generate a completion from the prompt.

        Args:
            prompt: The full prompt text (including system + user content).
            max_tokens: Maximum tokens to generate.
            temperature: Override default temperature for this call.
            stop: Stop sequences.

        Returns:
            Dict with keys:
              - "text": Raw generated text.
              - "tokens_generated": Token count.
              - "latency_s": Inference time in seconds.
              - "mode": "real" or "mock".
        """
        temp = temperature if temperature is not None else self._temperature

        if self._mode == "real":
            return self._generate_real(prompt, max_tokens, temp, stop)
        else:
            return self._generate_mock(prompt, max_tokens, temp)

    def generate_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 512,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Generate using chat messages (recommended for real models).

        Uses create_chat_completion for real models which applies the
        model's built-in chat template automatically. Falls back to
        keyword-based mock for mock mode.

        Args:
            system_prompt: System instruction text.
            user_prompt: User message with transcript/events context.
            max_tokens: Maximum tokens to generate.
            temperature: Override default temperature.

        Returns:
            Dict with keys: text, tokens_generated, latency_s, mode.
        """
        temp = temperature if temperature is not None else self._temperature

        if self._mode == "real":
            return self._generate_chat_real(
                system_prompt, user_prompt, max_tokens, temp
            )
        else:
            # Mock: combine for keyword scanning
            combined = f"{system_prompt}\n\n{user_prompt}"
            return self._generate_mock(combined, max_tokens, temp)

    def _generate_chat_real(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> Dict[str, Any]:
        """Generate via create_chat_completion (applies model's chat template).

        This is the recommended path for real models. It lets llama-cpp-python
        handle chat formatting, EOS tokens, and turn management instead of
        manually constructing <start_of_turn> tokens.
        """
        t0 = time.time()

        # Gemma 3 / MedGemma: no dedicated system role — merge into user
        combined_content = f"{system_prompt}\n\n{user_prompt}"
        messages = [{"role": "user", "content": combined_content}]

        try:
            result = self._model.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )

            text = result["choices"][0]["message"]["content"]
            if text is None:
                text = ""
            text = text.strip()
            tokens = result["usage"].get("completion_tokens", 0)

        except Exception as e:
            logger.warning(f"create_chat_completion failed: {e}")
            logger.warning("Falling back to raw create_completion")

            # Fallback: manual Gemma format (no trailing newline)
            raw_prompt = (
                f"<start_of_turn>user\n"
                f"{combined_content}<end_of_turn>\n"
                f"<start_of_turn>model"
            )
            return self._generate_real(raw_prompt, max_tokens, temperature, None)

        latency = time.time() - t0

        self._total_calls += 1
        self._total_tokens_generated += tokens

        if not text:
            logger.warning(
                f"Chat completion returned empty text "
                f"(tokens={tokens}, latency={latency:.1f}s). "
                f"Model may need different prompt format."
            )
        else:
            logger.debug(
                f"Chat generated {tokens} tokens in {latency:.2f}s "
                f"({tokens / max(latency, 0.001):.1f} tok/s)"
            )

        return {
            "text": text,
            "tokens_generated": tokens,
            "latency_s": round(latency, 3),
            "mode": "real",
        }

    def _generate_real(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        stop: Optional[list],
    ) -> Dict[str, Any]:
        """Generate using raw prompt (fallback). Prefer generate_chat()."""
        t0 = time.time()

        result = self._model(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop or ["```", "\n\n\n"],
            echo=False,
        )

        text = result["choices"][0]["text"].strip()
        tokens = result["usage"]["completion_tokens"]
        latency = time.time() - t0

        self._total_calls += 1
        self._total_tokens_generated += tokens

        logger.debug(
            f"LLM generated {tokens} tokens in {latency:.2f}s "
            f"({tokens / latency:.1f} tok/s)"
        )

        return {
            "text": text,
            "tokens_generated": tokens,
            "latency_s": round(latency, 3),
            "mode": "real",
        }

    def _generate_mock(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> Dict[str, Any]:
        """Generate a deterministic mock response based on prompt content.

        The mock engine scans the prompt for keywords and produces a
        plausible structured JSON response. This allows full pipeline
        testing without a real model.
        """
        t0 = time.time()
        prompt_lower = prompt.lower()

        # Detect surgical phase from prompt keywords
        phase = self._detect_mock_phase(prompt_lower)

        # Detect events from prompt content
        medications = self._detect_mock_medications(prompt_lower)
        vitals = self._detect_mock_vitals(prompt_lower)
        devices = self._detect_mock_devices(prompt_lower)
        risk_flags = self._detect_mock_risks(prompt_lower)

        # Build mock response JSON
        mock_state = {
            "surgical_phase": phase,
            "phase_confidence": 0.85,
            "medications_active": medications,
            "vitals_status": vitals,
            "devices_active": devices,
            "risk_flags": risk_flags,
            "predicted_next_step": self._predict_next_step(phase),
            "time_in_phase_estimate_s": 120,
        }

        text = json.dumps(mock_state, indent=2)
        latency = time.time() - t0

        self._total_calls += 1
        self._total_tokens_generated += len(text.split())

        return {
            "text": text,
            "tokens_generated": len(text.split()),
            "latency_s": round(latency, 5),
            "mode": "mock",
        }

    # ── Mock Helpers ──────────────────────────────────────────

    def _detect_mock_phase(self, text: str) -> str:
        """Detect surgical phase from transcript text.

        Scans for the keyword that appears LATEST in the text,
        prioritizing the most recently spoken phase indicator.
        """
        phase_keywords = {
            "pre-op": ["pre-op", "preop", "consent", "marking", "verify", "time out",
                        "timeout", "briefing", "checklist"],
            "induction": ["induction", "intubat", "propofol", "anesthesia",
                          "paralytic", "preoxygenat", "rapid sequence",
                          "mask ventilat", "securing airway"],
            "positioning": ["position", "supine", "prone", "lateral",
                           "lithotomy", "trendelenburg"],
            "prep_and_drape": ["prep and drape", "drape", "betadine", "chlorhexidine",
                               "sterile field", "surgical site"],
            "incision": ["incision", "scalpel", "skin incision",
                         "bovie", "cautery"],
            "dissection": ["dissect", "blunt dissect", "sharp dissect", "plane",
                          "retract", "exposure", "mobiliz"],
            "main_procedure": ["anastomosis", "resect", "excis", "repair",
                               "ligate", "clip", "stapl",
                               "implant", "graft"],
            "hemostasis": ["hemostasis", "cauteriz", "coagulat",
                          "blood loss", "irrigat"],
            "closing": ["closing", "closure", "subcuticular", "fascia",
                       "close the skin", "staples", "dermabond", "steri-strip",
                       "suture", "monocryl", "vicryl"],
            "emergence": ["emergence", "extubat", "reversal", "sugammadex",
                         "wake", "waking", "spontaneous breathing", "eye open"],
            "post-op": ["post-op", "postop", "recovery", "pacu", "handoff",
                       "transport", "dressing"],
        }

        # Find the phase whose keyword appears LATEST in the text
        best_phase = "unknown"
        best_pos = -1

        for phase, keywords in phase_keywords.items():
            for kw in keywords:
                pos = text.rfind(kw)
                if pos > best_pos:
                    best_pos = pos
                    best_phase = phase

        return best_phase

    def _detect_mock_medications(self, text: str) -> list:
        """Extract mock medication list from transcript."""
        drug_patterns = {
            "propofol": r"propofol",
            "fentanyl": r"fentanyl",
            "rocuronium": r"rocuronium",
            "midazolam": r"midazolam|versed",
            "cefazolin": r"cefazolin|ancef",
            "ondansetron": r"ondansetron|zofran",
            "sugammadex": r"sugammadex|bridion",
            "sevoflurane": r"sevoflurane|sevo",
            "lidocaine": r"lidocaine",
            "epinephrine": r"epinephrine|epi",
            "heparin": r"heparin",
            "ketorolac": r"ketorolac|toradol",
        }

        found = []
        for name, pattern in drug_patterns.items():
            if re.search(pattern, text):
                found.append(name)
        return found

    def _detect_mock_vitals(self, text: str) -> dict:
        """Extract mock vital signs status from transcript."""
        status = "stable"

        if any(w in text for w in ["tachycardia", "tachycardic", "heart rate high",
                                    "hr elevated", "dropping", "hypotens"]):
            status = "concerning"
        elif any(w in text for w in ["arrest", "code", "v-fib", "asystole",
                                      "pea", "crash", "critical"]):
            status = "critical"

        vitals = {"overall_status": status}

        # Try to extract specific values
        hr_match = re.search(r"heart rate\s*(?:is\s*)?(\d+)", text)
        if hr_match:
            vitals["heart_rate"] = int(hr_match.group(1))

        bp_match = re.search(r"(?:blood pressure|bp)\s*(?:is\s*)?(\d+)\s*/\s*(\d+)", text)
        if bp_match:
            vitals["blood_pressure"] = f"{bp_match.group(1)}/{bp_match.group(2)}"

        spo2_match = re.search(r"(?:spo2|sat|oxygen)\s*(?:is\s*)?(\d+)", text)
        if spo2_match:
            vitals["spo2"] = int(spo2_match.group(1))

        return vitals

    def _detect_mock_devices(self, text: str) -> list:
        """Detect active devices from transcript."""
        device_patterns = {
            "electrocautery": r"bovie|cautery|electrocautery",
            "suction": r"suction|yankauer",
            "ventilator": r"ventilat|vent settings",
            "monitor": r"monitor",
            "infusion_pump": r"pump|infusion",
            "tourniquet": r"tourniquet",
            "laparoscope": r"laparoscop|camera|trocar",
            "harmonic": r"harmonic|ligasure|enseal",
        }

        found = []
        for name, pattern in device_patterns.items():
            if re.search(pattern, text):
                found.append(name)
        return found

    def _detect_mock_risks(self, text: str) -> list:
        """Detect potential risk flags from transcript."""
        risk_patterns = {
            "high_blood_loss": r"blood loss|ebl|bleed|hemorrhag",
            "airway_concern": r"difficult airway|can't intubat|failed intubat|desatur",
            "allergic_reaction": r"allerg|anaphylax|reaction|rash",
            "hypothermia": r"hypotherm|temp\w* low|cold|bair hug",
            "hypotension": r"hypotens|pressure drop|bp low|vasopressor",
            "awareness": r"awareness|movement|patient mov|bispectral|bis low",
        }

        found = []
        for flag, pattern in risk_patterns.items():
            if re.search(pattern, text):
                found.append(flag)
        return found

    def _predict_next_step(self, current_phase: str) -> str:
        """Predict the next likely step based on current phase."""
        phase_sequence = {
            "pre-op": "Proceed to induction of anesthesia",
            "induction": "Secure airway and confirm ventilation",
            "positioning": "Begin surgical prep and draping",
            "prep_and_drape": "Perform surgical time-out, then incision",
            "incision": "Deepen incision, begin dissection",
            "dissection": "Continue exposure toward target structure",
            "main_procedure": "Complete primary surgical maneuver",
            "hemostasis": "Confirm hemostasis, begin closing",
            "closing": "Complete closure, apply dressing",
            "emergence": "Extubate patient, transfer to PACU",
            "post-op": "Complete handoff, documentation",
            "unknown": "Awaiting more context to determine next step",
        }
        return phase_sequence.get(current_phase, "Continue current phase")

    def unload(self):
        """Unload the model and free memory."""
        if self._model is not None:
            del self._model
            self._model = None
            self._mode = "mock"
            logger.info("LLM model unloaded")

    def __repr__(self) -> str:
        return (
            f"LLMEngine(mode={self._mode!r}, "
            f"calls={self._total_calls}, "
            f"tokens={self._total_tokens_generated})"
        )
