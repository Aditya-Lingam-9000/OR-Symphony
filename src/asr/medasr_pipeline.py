"""
MedASR Pipeline — Speech-to-text using ONNX INT8 on CPU.

Uses sherpa-onnx to load the pre-quantized MedASR Conformer CTC model
and transcribe 16kHz mono audio chunks into medical text.

Model: csukuangfj/sherpa-onnx-medasr-ctc-en-int8-2025-12-25
  - 105M params, Conformer CTC architecture
  - Trained on 5,000+ hours of medical dictation
  - 512 SentencePiece tokens, CTC greedy decoding
  - ~154MB ONNX INT8 (QUInt8), runs on CPU

sherpa-onnx handles ALL preprocessing internally:
  raw audio → 128-dim log-mel fbank → Conformer → CTC decode → text
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Default model directory relative to project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_MODEL_DIR = _PROJECT_ROOT / "onnx_models" / "medasr"


class MedASRPipeline:
    """Speech-to-text pipeline using the MedASR ONNX INT8 model.

    Usage:
        pipeline = MedASRPipeline()
        text = pipeline.transcribe(audio_chunk)  # np.ndarray float32

    The model is loaded on first instantiation. Subsequent calls reuse
    the loaded model. Thread-safe for inference (sherpa-onnx handles
    internal locking).
    """

    def __init__(
        self,
        model_dir: Optional[str] = None,
        num_threads: int = 2,
    ):
        """Initialize the MedASR pipeline.

        Args:
            model_dir: Path to directory containing model.int8.onnx and
                tokens.txt. Defaults to onnx_models/medasr/ in project root.
            num_threads: Number of CPU threads for inference. Default 2
                (half of 4 cores on target hardware).

        Raises:
            FileNotFoundError: If model files are not found.
            ImportError: If sherpa-onnx is not installed.
        """
        self._model_dir = Path(model_dir) if model_dir else _DEFAULT_MODEL_DIR
        self._num_threads = num_threads
        self._recognizer = None
        self._sample_rate = 16000
        self._load_count = 0
        self._total_audio_s = 0.0
        self._total_inference_s = 0.0

        self._load_model()

    def _load_model(self):
        """Load the ONNX model using sherpa-onnx."""
        model_path = self._model_dir / "model.int8.onnx"
        tokens_path = self._model_dir / "tokens.txt"

        if not model_path.exists():
            raise FileNotFoundError(
                f"MedASR model not found at {model_path}. "
                f"Download from: https://huggingface.co/csukuangfj/"
                f"sherpa-onnx-medasr-ctc-en-int8-2025-12-25"
            )
        if not tokens_path.exists():
            raise FileNotFoundError(
                f"Tokens file not found at {tokens_path}. "
                f"Download tokens.txt from the same HuggingFace repo."
            )

        try:
            import sherpa_onnx
        except ImportError:
            raise ImportError(
                "sherpa-onnx is required for MedASR inference. "
                "Install with: pip install sherpa-onnx"
            )

        logger.info(
            f"Loading MedASR model from {model_path} "
            f"({model_path.stat().st_size / 1e6:.1f} MB, "
            f"{self._num_threads} threads)..."
        )

        t0 = time.perf_counter()

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_medasr_ctc(
            model=str(model_path),
            tokens=str(tokens_path),
            num_threads=self._num_threads,
        )

        load_time = time.perf_counter() - t0
        self._load_count += 1

        logger.info(f"MedASR model loaded in {load_time:.2f}s")

    @property
    def is_loaded(self) -> bool:
        """Whether the model is loaded and ready for inference."""
        return self._recognizer is not None

    @property
    def sample_rate(self) -> int:
        """Expected input sample rate (always 16000)."""
        return self._sample_rate

    @property
    def stats(self) -> dict:
        """Inference statistics."""
        rtf = (
            self._total_inference_s / self._total_audio_s
            if self._total_audio_s > 0
            else 0.0
        )
        return {
            "total_audio_s": round(self._total_audio_s, 2),
            "total_inference_s": round(self._total_inference_s, 2),
            "real_time_factor": round(rtf, 3),
            "model_dir": str(self._model_dir),
            "num_threads": self._num_threads,
        }

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
    ) -> str:
        """Transcribe a single audio chunk.

        Args:
            audio: Audio array (float32, mono, 16kHz recommended).
                Shape: (num_samples,). Values in [-1.0, 1.0].
            sample_rate: Sample rate of the audio. sherpa-onnx will
                resample if not 16kHz.

        Returns:
            Transcribed text string (raw, with spoken punctuation).
            Empty string if audio is too short or silent.
        """
        if not self.is_loaded:
            raise RuntimeError("MedASR model not loaded. Call _load_model() first.")

        if len(audio) == 0:
            return ""

        # Ensure float32
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # Ensure 1D
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        audio_duration = len(audio) / sample_rate

        # Create stream and feed audio
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sample_rate, audio.tolist())

        # Decode
        t0 = time.perf_counter()
        self._recognizer.decode_streams([stream])
        inference_time = time.perf_counter() - t0

        # Update stats
        self._total_audio_s += audio_duration
        self._total_inference_s += inference_time

        text = stream.result.text.strip()

        logger.debug(
            f"Transcribed {audio_duration:.2f}s audio in {inference_time:.2f}s "
            f"(RTF={inference_time/audio_duration:.2f}): "
            f'"{text[:80]}{"..." if len(text) > 80 else ""}"'
        )

        return text

    def transcribe_batch(
        self,
        chunks: List[np.ndarray],
        sample_rate: int = 16000,
    ) -> List[str]:
        """Transcribe multiple audio chunks.

        Args:
            chunks: List of audio arrays (float32, mono).
            sample_rate: Sample rate of the audio.

        Returns:
            List of transcribed text strings (same order as input).
        """
        if not self.is_loaded:
            raise RuntimeError("MedASR model not loaded.")

        if not chunks:
            return []

        streams = []
        total_duration = 0.0

        for audio in chunks:
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)

            stream = self._recognizer.create_stream()
            stream.accept_waveform(sample_rate, audio.tolist())
            streams.append(stream)
            total_duration += len(audio) / sample_rate

        t0 = time.perf_counter()
        self._recognizer.decode_streams(streams)
        inference_time = time.perf_counter() - t0

        self._total_audio_s += total_duration
        self._total_inference_s += inference_time

        results = [s.result.text.strip() for s in streams]

        logger.info(
            f"Batch transcribed {len(chunks)} chunks "
            f"({total_duration:.1f}s audio) in {inference_time:.2f}s "
            f"(RTF={inference_time/total_duration:.2f})"
        )

        return results


def create_pipeline_from_env() -> MedASRPipeline:
    """Create a MedASRPipeline using environment variables.

    Environment variables:
        MEDASR_MODEL_DIR: Path to model directory (default: onnx_models/medasr)
        MEDASR_NUM_THREADS: Number of threads (default: 2)

    Returns:
        Configured MedASRPipeline instance.
    """
    from dotenv import load_dotenv

    load_dotenv()

    model_dir = os.environ.get("MEDASR_MODEL_DIR", None)
    num_threads = int(os.environ.get("MEDASR_NUM_THREADS", "2"))

    return MedASRPipeline(model_dir=model_dir, num_threads=num_threads)
