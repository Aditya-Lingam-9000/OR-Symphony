"""
Audio preprocessing module for OR-Symphony.

Provides utilities for normalizing, resampling, and inspecting audio data
before it is fed to MedASR. Also includes silence detection to skip
dead chunks and WAV I/O for debugging.

All functions work with numpy arrays (float32, range [-1.0, 1.0]).
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


def normalize_audio(
    audio: np.ndarray,
    source_sr: int,
    target_sr: int = 16000,
    target_channels: int = 1,
) -> np.ndarray:
    """Normalize audio to the format required by MedASR.

    - Resamples to target sample rate (default 16kHz)
    - Converts to mono if multi-channel
    - Ensures float32 dtype in [-1.0, 1.0] range

    Args:
        audio: Input audio array. Shape (samples,) or (samples, channels).
        source_sr: Source sample rate in Hz.
        target_sr: Target sample rate in Hz (default 16000 for MedASR).
        target_channels: Target channel count (must be 1 for MedASR).

    Returns:
        Normalized audio as float32 numpy array, shape (samples,).
    """
    # Convert to float32 if needed
    if audio.dtype != np.float32:
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        elif audio.dtype == np.int32:
            audio = audio.astype(np.float32) / 2147483648.0
        else:
            audio = audio.astype(np.float32)

    # Convert to mono if stereo/multi-channel
    if audio.ndim > 1:
        if audio.shape[1] > 1:
            audio = np.mean(audio, axis=1)
        else:
            audio = audio[:, 0]

    # Resample if needed
    if source_sr != target_sr:
        try:
            import librosa

            audio = librosa.resample(
                audio, orig_sr=source_sr, target_sr=target_sr
            )
            logger.debug(f"Resampled from {source_sr}Hz to {target_sr}Hz")
        except ImportError:
            logger.error(
                "librosa not installed — cannot resample audio. "
                "Install with: pip install librosa"
            )
            raise

    # Clip to [-1.0, 1.0] range
    audio = np.clip(audio, -1.0, 1.0)

    return audio


def detect_silence(
    audio: np.ndarray,
    threshold_db: float = -40.0,
    min_speech_fraction: float = 0.1,
) -> bool:
    """Detect if an audio chunk is mostly silence.

    Uses RMS energy to determine if the chunk contains meaningful audio.
    A chunk is considered silent if its RMS is below the threshold AND
    less than min_speech_fraction of the samples exceed the threshold.

    Args:
        audio: Audio array (float32, mono).
        threshold_db: RMS threshold in dB. Default -40 dB.
            Typical speech is -20 to -10 dB; silence is below -50 dB.
        min_speech_fraction: Minimum fraction of samples that must be
            above the threshold for the chunk to be considered non-silent.

    Returns:
        True if the chunk is mostly silence, False if it contains speech.
    """
    if len(audio) == 0:
        return True

    # Calculate RMS in dB
    rms = np.sqrt(np.mean(audio**2))
    if rms == 0:
        return True

    rms_db = 20.0 * np.log10(rms + 1e-10)

    # Also check what fraction of samples are above threshold
    threshold_linear = 10.0 ** (threshold_db / 20.0)
    speech_fraction = np.mean(np.abs(audio) > threshold_linear)

    is_silent = rms_db < threshold_db and speech_fraction < min_speech_fraction

    logger.debug(
        f"Silence detection: RMS={rms_db:.1f}dB, "
        f"speech_fraction={speech_fraction:.3f}, "
        f"is_silent={is_silent}"
    )

    return is_silent


def compute_rms_db(audio: np.ndarray) -> float:
    """Compute RMS energy of audio in decibels.

    Args:
        audio: Audio array (float32).

    Returns:
        RMS energy in dB. Returns -inf for silent audio.
    """
    rms = np.sqrt(np.mean(audio**2))
    if rms == 0:
        return float("-inf")
    return 20.0 * np.log10(rms + 1e-10)


def save_wav(
    audio: np.ndarray,
    path: Union[str, Path],
    sample_rate: int = 16000,
) -> Path:
    """Save audio array as a WAV file.

    Args:
        audio: Audio array (float32, mono).
        path: Output file path.
        sample_rate: Sample rate in Hz.

    Returns:
        Path to the saved file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    sf.write(str(path), audio, sample_rate, subtype="PCM_16")
    file_size = path.stat().st_size
    duration = len(audio) / sample_rate

    logger.info(
        f"Saved WAV: {path} "
        f"({duration:.2f}s, {sample_rate}Hz, {file_size} bytes)"
    )

    return path


def load_wav(path: Union[str, Path]) -> Tuple[np.ndarray, int]:
    """Load a WAV file and return audio array + sample rate.

    Args:
        path: Path to the WAV file.

    Returns:
        Tuple of (audio_array, sample_rate).
        audio_array is float32, mono, shape (samples,).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"WAV file not found: {path}")

    audio, sample_rate = sf.read(str(path), dtype="float32")

    # Convert to mono if needed
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    logger.info(
        f"Loaded WAV: {path} "
        f"({len(audio)/sample_rate:.2f}s, {sample_rate}Hz, "
        f"{len(audio)} samples)"
    )

    return audio, sample_rate


def get_audio_info(audio: np.ndarray, sample_rate: int) -> dict:
    """Get descriptive information about an audio array.

    Args:
        audio: Audio array.
        sample_rate: Sample rate in Hz.

    Returns:
        Dict with duration_s, sample_rate, num_samples, dtype,
        rms_db, min, max, is_mono.
    """
    return {
        "duration_s": round(len(audio) / sample_rate, 3),
        "sample_rate": sample_rate,
        "num_samples": len(audio),
        "dtype": str(audio.dtype),
        "rms_db": round(compute_rms_db(audio), 2),
        "min": round(float(np.min(audio)), 6),
        "max": round(float(np.max(audio)), 6),
        "is_mono": audio.ndim == 1,
    }


def convert_int16_to_float32(audio: np.ndarray) -> np.ndarray:
    """Convert int16 audio to float32 in [-1.0, 1.0] range.

    Args:
        audio: int16 audio array.

    Returns:
        float32 audio array.
    """
    return audio.astype(np.float32) / 32768.0


def convert_float32_to_int16(audio: np.ndarray) -> np.ndarray:
    """Convert float32 audio to int16.

    Args:
        audio: float32 audio array in [-1.0, 1.0] range.

    Returns:
        int16 audio array.
    """
    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767.0).astype(np.int16)
