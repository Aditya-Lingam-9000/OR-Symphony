"""
Unit tests for Phase 1: Audio Capture & Preprocessing.

Tests cover:
- MicrophoneStream initialization and validation
- Audio chunk properties (duration, sample rate, overlap)
- Audio preprocessing (normalize, silence detection, WAV I/O)
- Simulated audio pipeline (no real microphone needed for most tests)
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.ingest.audio_preprocess import (
    compute_rms_db,
    convert_float32_to_int16,
    convert_int16_to_float32,
    detect_silence,
    get_audio_info,
    load_wav,
    normalize_audio,
    save_wav,
)
from src.ingest.mic_stream import MicrophoneStream


# ============================================================
# MicrophoneStream Tests
# ============================================================


class TestMicrophoneStreamInit:
    """Test MicrophoneStream initialization and validation."""

    def test_default_init(self):
        """Default parameters should create a valid stream."""
        stream = MicrophoneStream()
        assert stream.sample_rate == 16000
        assert stream.chunk_duration_s == 7.0
        assert stream.overlap_duration_s == 2.0
        assert stream.channels == 1
        assert stream.chunk_samples == 112000  # 7 * 16000
        assert stream.overlap_samples == 32000  # 2 * 16000
        assert stream.step_samples == 80000  # (7 - 2) * 16000
        assert stream.is_active is False
        assert stream.chunk_count == 0
        assert stream.buffer_size == 0

    def test_custom_init(self):
        """Custom parameters should be stored correctly."""
        stream = MicrophoneStream(
            sample_rate=44100,
            chunk_duration_s=10.0,
            overlap_duration_s=3.0,
            max_buffer_size=100,
        )
        assert stream.sample_rate == 44100
        assert stream.chunk_duration_s == 10.0
        assert stream.overlap_duration_s == 3.0
        assert stream.chunk_samples == 441000
        assert stream.overlap_samples == 132300
        assert stream.step_samples == 308700

    def test_overlap_must_be_less_than_chunk(self):
        """Overlap >= chunk duration should raise ValueError."""
        with pytest.raises(ValueError, match="overlap_duration_s"):
            MicrophoneStream(chunk_duration_s=5.0, overlap_duration_s=5.0)

        with pytest.raises(ValueError, match="overlap_duration_s"):
            MicrophoneStream(chunk_duration_s=5.0, overlap_duration_s=6.0)

    def test_only_mono_supported(self):
        """channels != 1 should raise ValueError."""
        with pytest.raises(ValueError, match="mono"):
            MicrophoneStream(channels=2)

    def test_list_devices(self):
        """list_devices should return a list (may be empty in CI)."""
        devices = MicrophoneStream.list_devices()
        assert isinstance(devices, list)
        # Each device should have required keys
        for dev in devices:
            assert "index" in dev
            assert "name" in dev
            assert "max_input_channels" in dev


class TestMicrophoneStreamSimulated:
    """Test the chunking logic by directly calling the callback."""

    def _simulate_audio_callback(self, stream: MicrophoneStream, audio: np.ndarray):
        """Simulate the sounddevice callback with pre-generated audio."""
        # Feed audio in small blocks (like the real callback would)
        block_size = int(stream.sample_rate * 0.1)  # 100ms blocks
        for i in range(0, len(audio), block_size):
            block = audio[i : i + block_size]
            indata = block.reshape(-1, 1)  # (frames, channels)
            stream._audio_callback(indata, len(block), None, None)

    def test_chunk_length_correct(self):
        """Each produced chunk should be exactly chunk_samples long."""
        stream = MicrophoneStream(chunk_duration_s=7.0, overlap_duration_s=2.0)

        # Generate 20 seconds of audio (should produce multiple chunks)
        audio = np.random.randn(20 * stream.sample_rate).astype(np.float32) * 0.1
        self._simulate_audio_callback(stream, audio)

        chunks = stream.get_all_chunks()
        assert len(chunks) > 0, "Should produce at least one chunk"

        for i, chunk in enumerate(chunks):
            assert len(chunk) == stream.chunk_samples, (
                f"Chunk {i} has {len(chunk)} samples, "
                f"expected {stream.chunk_samples}"
            )

    def test_chunk_duration_within_tolerance(self):
        """Chunk duration should be within ±0.1s of target."""
        stream = MicrophoneStream(chunk_duration_s=7.0)

        audio = np.random.randn(15 * stream.sample_rate).astype(np.float32) * 0.1
        self._simulate_audio_callback(stream, audio)

        chunks = stream.get_all_chunks()
        for chunk in chunks:
            duration = len(chunk) / stream.sample_rate
            assert abs(duration - 7.0) < 0.1, (
                f"Chunk duration {duration:.3f}s is not within ±0.1s of 7.0s"
            )

    def test_overlap_produces_correct_chunk_count(self):
        """With overlap, we should get more chunks than without."""
        # 20s audio, 7s chunks, 2s overlap → step = 5s
        # Expected chunks: floor((20 - 7) / 5) + 1 = floor(13/5) + 1 = 2 + 1 = 3
        stream = MicrophoneStream(chunk_duration_s=7.0, overlap_duration_s=2.0)

        duration_s = 20
        audio = np.random.randn(duration_s * stream.sample_rate).astype(np.float32)
        self._simulate_audio_callback(stream, audio)

        chunks = stream.get_all_chunks()
        expected = (duration_s * stream.sample_rate - stream.chunk_samples) // stream.step_samples + 1
        assert len(chunks) == expected, (
            f"Expected {expected} chunks from {duration_s}s audio, got {len(chunks)}"
        )

    def test_overlap_content_matches(self):
        """The overlapping portion of consecutive chunks should be identical."""
        stream = MicrophoneStream(chunk_duration_s=7.0, overlap_duration_s=2.0)

        # Use deterministic audio so we can verify overlap content
        audio = np.arange(30 * stream.sample_rate, dtype=np.float32) / stream.sample_rate
        self._simulate_audio_callback(stream, audio)

        chunks = stream.get_all_chunks()
        assert len(chunks) >= 2, "Need at least 2 chunks to test overlap"

        for i in range(len(chunks) - 1):
            tail = chunks[i][-stream.overlap_samples:]
            head = chunks[i + 1][: stream.overlap_samples]
            np.testing.assert_array_almost_equal(
                tail, head, decimal=5,
                err_msg=f"Overlap between chunk {i} and {i+1} doesn't match"
            )

    def test_no_chunk_from_short_audio(self):
        """Audio shorter than chunk_duration should produce no chunks."""
        stream = MicrophoneStream(chunk_duration_s=7.0)

        # Only 5 seconds of audio
        audio = np.random.randn(5 * stream.sample_rate).astype(np.float32)
        self._simulate_audio_callback(stream, audio)

        chunks = stream.get_all_chunks()
        assert len(chunks) == 0, "Short audio should produce no chunks"

    def test_sample_rate_is_16000(self):
        """Default sample rate should be 16000Hz."""
        stream = MicrophoneStream()
        assert stream.sample_rate == 16000

    def test_get_chunk_returns_none_on_empty_buffer(self):
        """get_chunk should return None when buffer is empty and timeout expires."""
        stream = MicrophoneStream()
        result = stream.get_chunk(timeout=0.1)
        assert result is None

    def test_buffer_max_size(self):
        """Buffer should respect max_buffer_size, dropping oldest chunks."""
        stream = MicrophoneStream(max_buffer_size=3)

        # Generate enough audio for 10 chunks
        audio = np.random.randn(60 * stream.sample_rate).astype(np.float32)
        self._simulate_audio_callback(stream, audio)

        # Buffer should have at most 3 chunks
        assert stream.buffer_size <= 3


# ============================================================
# Audio Preprocessing Tests
# ============================================================


class TestNormalizeAudio:
    """Test audio normalization."""

    def test_float32_passthrough(self):
        """float32 audio at correct rate should pass through unchanged."""
        audio = np.random.randn(16000).astype(np.float32) * 0.5
        result = normalize_audio(audio, source_sr=16000, target_sr=16000)
        np.testing.assert_array_almost_equal(result, np.clip(audio, -1.0, 1.0))

    def test_int16_conversion(self):
        """int16 audio should be converted to float32."""
        audio = np.array([0, 16384, -16384, 32767, -32768], dtype=np.int16)
        result = normalize_audio(audio, source_sr=16000, target_sr=16000)
        assert result.dtype == np.float32
        assert -1.0 <= result.min() <= result.max() <= 1.0

    def test_stereo_to_mono(self):
        """Stereo audio should be averaged to mono."""
        stereo = np.random.randn(16000, 2).astype(np.float32) * 0.5
        result = normalize_audio(stereo, source_sr=16000, target_sr=16000)
        assert result.ndim == 1
        expected = np.mean(stereo, axis=1)
        np.testing.assert_array_almost_equal(result, np.clip(expected, -1.0, 1.0))

    def test_resample_changes_length(self):
        """Resampling from 44100 to 16000 should change array length."""
        audio_44k = np.random.randn(44100).astype(np.float32) * 0.5  # 1s at 44100Hz
        result = normalize_audio(audio_44k, source_sr=44100, target_sr=16000)
        # Should be approximately 16000 samples (1 second)
        assert abs(len(result) - 16000) < 100


class TestSilenceDetection:
    """Test silence detection."""

    def test_silence_is_detected(self):
        """Very quiet audio should be detected as silence."""
        silence = np.zeros(16000, dtype=np.float32)
        assert detect_silence(silence) is True

    def test_very_low_noise_is_silence(self):
        """Audio with RMS well below threshold should be silence."""
        quiet = np.random.randn(16000).astype(np.float32) * 0.0001
        assert detect_silence(quiet, threshold_db=-40.0) == True  # noqa: E712 — numpy bool

    def test_speech_level_not_silence(self):
        """Audio at typical speech level should NOT be silence."""
        speech = np.random.randn(16000).astype(np.float32) * 0.3
        assert detect_silence(speech, threshold_db=-40.0) == False  # noqa: E712 — numpy bool

    def test_empty_audio_is_silence(self):
        """Empty array should be detected as silence."""
        assert detect_silence(np.array([], dtype=np.float32)) is True


class TestComputeRmsDb:
    """Test RMS computation."""

    def test_zero_audio(self):
        """Zero audio should return -inf."""
        result = compute_rms_db(np.zeros(1000, dtype=np.float32))
        assert result == float("-inf")

    def test_full_scale_sine(self):
        """Full-scale sine wave should be approximately -3dB."""
        t = np.linspace(0, 1, 16000, dtype=np.float32)
        sine = np.sin(2 * np.pi * 440 * t)
        rms_db = compute_rms_db(sine)
        assert -4.0 < rms_db < -2.0  # ~-3.01 dB for sine wave


class TestWavIO:
    """Test WAV save/load round-trip."""

    def test_save_load_roundtrip(self):
        """Save and load should produce the same audio (within int16 precision)."""
        # Clip to [-1, 1] so values aren't distorted by PCM_16 clamping
        original = np.clip(
            np.random.randn(16000).astype(np.float32) * 0.3, -1.0, 1.0
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.wav"
            save_wav(original, path, sample_rate=16000)

            loaded, sr = load_wav(path)

            assert sr == 16000
            assert loaded.dtype == np.float32
            assert loaded.ndim == 1
            # int16 quantization introduces small errors (~1/32768 ≈ 3e-5)
            np.testing.assert_array_almost_equal(original, loaded, decimal=3)

    def test_save_creates_directory(self):
        """save_wav should create parent directories if they don't exist."""
        audio = np.random.randn(1000).astype(np.float32) * 0.5

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "subdir" / "nested" / "test.wav"
            result = save_wav(audio, path)
            assert result.exists()

    def test_load_nonexistent_raises(self):
        """Loading a nonexistent file should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_wav("nonexistent_file.wav")

    def test_audio_info(self):
        """get_audio_info should return correct metadata."""
        audio = np.random.randn(32000).astype(np.float32) * 0.5
        info = get_audio_info(audio, sample_rate=16000)

        assert info["duration_s"] == 2.0
        assert info["sample_rate"] == 16000
        assert info["num_samples"] == 32000
        assert info["dtype"] == "float32"
        assert info["is_mono"] is True
        assert isinstance(info["rms_db"], (float, np.floating))


class TestConversions:
    """Test int16/float32 conversions."""

    def test_int16_to_float32_range(self):
        """Converted values should be in [-1.0, 1.0]."""
        int16 = np.array([-32768, 0, 32767], dtype=np.int16)
        result = convert_int16_to_float32(int16)
        assert result.dtype == np.float32
        assert result[0] == -1.0
        assert result[1] == 0.0
        assert abs(result[2] - 1.0) < 0.001

    def test_float32_to_int16_range(self):
        """Converted values should be valid int16."""
        float32 = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
        result = convert_float32_to_int16(float32)
        assert result.dtype == np.int16
        assert result[0] == -32767
        assert result[1] == 0
        assert result[2] == 32767

    def test_roundtrip_conversion(self):
        """int16 → float32 → int16 should preserve values within ±1 LSB.

        Asymmetric scaling (/32768 forward, *32767 back) causes ±1 LSB drift
        for non-zero values; this is standard audio practice.
        """
        original = np.array([-16384, 0, 8192, 32767], dtype=np.int16)
        float_ver = convert_int16_to_float32(original)
        back = convert_float32_to_int16(float_ver)
        np.testing.assert_array_less(
            np.abs(original.astype(np.int32) - back.astype(np.int32)), 2
        )
