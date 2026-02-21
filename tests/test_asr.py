"""
Unit tests for Phase 2: MedASR Pipeline & Post-processing.

Tests cover:
- MedASR pipeline: model loading, transcription, batch processing
- Post-processing: spoken punctuation, whitespace, capitalization
- Integration: audio chunk → transcript (with real model)

NOTE: Tests that load the actual model are marked with @pytest.mark.slow
and require the model files in onnx_models/medasr/.
"""

import time
from pathlib import Path

import numpy as np
import pytest

from src.asr.postprocess import (
    capitalize_sentences,
    clean_transcript,
    convert_spoken_punctuation,
    normalize_whitespace,
)

# Model directory
MODEL_DIR = Path(__file__).resolve().parent.parent / "onnx_models" / "medasr"
MODEL_EXISTS = (MODEL_DIR / "model.int8.onnx").exists()


# ============================================================
# Post-processing Tests (no model needed)
# ============================================================


class TestConvertSpokenPunctuation:
    """Test spoken punctuation → real punctuation conversion."""

    def test_period(self):
        result = convert_spoken_punctuation("the patient is stable period")
        assert "." in result
        assert "period" not in result.lower()

    def test_comma(self):
        result = convert_spoken_punctuation("100 mg comma IV push")
        assert "," in result

    def test_colon(self):
        result = convert_spoken_punctuation("diagnosis colon pneumonia")
        assert ":" in result

    def test_question_mark(self):
        result = convert_spoken_punctuation("is the patient stable question mark")
        assert "?" in result

    def test_multiple_punctuation(self):
        result = convert_spoken_punctuation(
            "heart rate 72 comma blood pressure 120 over 80 period"
        )
        assert "," in result
        assert "." in result

    def test_new_paragraph(self):
        result = convert_spoken_punctuation(
            "first paragraph new paragraph second paragraph"
        )
        assert "\n\n" in result

    def test_empty_string(self):
        assert convert_spoken_punctuation("") == ""

    def test_no_punctuation_words(self):
        text = "administer medication now"
        result = convert_spoken_punctuation(text)
        # Should be mostly unchanged (just whitespace normalization)
        assert "administer" in result
        assert "medication" in result

    def test_case_insensitive(self):
        result = convert_spoken_punctuation("stable Period")
        assert "." in result


class TestNormalizeWhitespace:
    """Test whitespace normalization."""

    def test_multiple_spaces(self):
        result = normalize_whitespace("hello    world")
        assert result == "hello world"

    def test_leading_trailing(self):
        result = normalize_whitespace("  hello world  ")
        assert result == "hello world"

    def test_space_before_punct(self):
        result = normalize_whitespace("hello . world")
        assert result == "hello. world"

    def test_preserves_newlines(self):
        result = normalize_whitespace("line one\nline two")
        assert "\n" in result

    def test_empty_string(self):
        assert normalize_whitespace("") == ""


class TestCapitalizeSentences:
    """Test sentence capitalization."""

    def test_first_word(self):
        result = capitalize_sentences("hello world")
        assert result == "Hello world"

    def test_after_period(self):
        result = capitalize_sentences("first sentence. second sentence")
        assert result == "First sentence. Second sentence"

    def test_after_question_mark(self):
        result = capitalize_sentences("is it ready? yes it is")
        assert result == "Is it ready? Yes it is"

    def test_after_newline(self):
        result = capitalize_sentences("line one\nline two")
        assert result == "Line one\nLine two"

    def test_empty_string(self):
        assert capitalize_sentences("") == ""

    def test_already_capitalized(self):
        result = capitalize_sentences("Already Capitalized. Another One.")
        assert result == "Already Capitalized. Another One."


class TestCleanTranscript:
    """Test full cleaning pipeline."""

    def test_full_pipeline(self):
        raw = "the patient is stable period blood pressure 120 over 80 comma heart rate 72 period"
        result = clean_transcript(raw)
        assert result.startswith("The")
        assert "." in result
        assert "," in result
        assert "period" not in result.lower().split(".")  # "period" as word removed

    def test_empty_input(self):
        assert clean_transcript("") == ""
        assert clean_transcript(None) == ""

    def test_no_punctuation_mode(self):
        raw = "stable period"
        result = clean_transcript(raw, convert_punctuation=False)
        assert "period" in result.lower()

    def test_no_capitalize_mode(self):
        raw = "hello world"
        result = clean_transcript(raw, capitalize=False)
        assert result.startswith("hello")


# ============================================================
# MedASR Pipeline Tests (require model files)
# ============================================================


@pytest.mark.skipif(not MODEL_EXISTS, reason="MedASR model not downloaded")
class TestMedASRPipeline:
    """Test MedASR pipeline with the actual model."""

    @pytest.fixture(scope="class")
    def pipeline(self):
        """Load model once for all tests in this class."""
        from src.asr.medasr_pipeline import MedASRPipeline
        return MedASRPipeline(model_dir=str(MODEL_DIR), num_threads=2)

    def test_model_is_loaded(self, pipeline):
        assert pipeline.is_loaded is True

    def test_sample_rate(self, pipeline):
        assert pipeline.sample_rate == 16000

    def test_transcribe_silence(self, pipeline):
        """Silent audio should produce empty or near-empty transcript."""
        silence = np.zeros(16000 * 3, dtype=np.float32)  # 3 seconds
        text = pipeline.transcribe(silence)
        assert len(text) < 5  # Allow a few spurious characters

    def test_transcribe_noise(self, pipeline):
        """Random noise should produce empty or near-empty transcript."""
        noise = np.random.randn(16000 * 3).astype(np.float32) * 0.01
        text = pipeline.transcribe(noise)
        # Noise might produce some garbage but shouldn't be long
        assert len(text) < 50

    def test_transcribe_empty(self, pipeline):
        """Empty audio should return empty string."""
        text = pipeline.transcribe(np.array([], dtype=np.float32))
        assert text == ""

    def test_transcribe_returns_string(self, pipeline):
        """Output should always be a string."""
        audio = np.random.randn(16000 * 5).astype(np.float32) * 0.1
        result = pipeline.transcribe(audio)
        assert isinstance(result, str)

    def test_inference_faster_than_realtime(self, pipeline):
        """7s chunk should transcribe in < 7s on CPU (RTF < 1.0)."""
        audio = np.random.randn(16000 * 7).astype(np.float32) * 0.1
        t0 = time.perf_counter()
        pipeline.transcribe(audio)
        elapsed = time.perf_counter() - t0
        assert elapsed < 7.0, f"Inference took {elapsed:.2f}s for 7s audio (RTF > 1.0)"

    def test_batch_transcribe(self, pipeline):
        """Batch transcription should return correct number of results."""
        chunks = [
            np.zeros(16000 * 3, dtype=np.float32),
            np.random.randn(16000 * 3).astype(np.float32) * 0.1,
        ]
        results = pipeline.transcribe_batch(chunks)
        assert len(results) == 2
        assert all(isinstance(r, str) for r in results)

    def test_batch_empty(self, pipeline):
        """Empty batch should return empty list."""
        assert pipeline.transcribe_batch([]) == []

    def test_stats(self, pipeline):
        """Stats should track audio and inference time."""
        stats = pipeline.stats
        assert "total_audio_s" in stats
        assert "total_inference_s" in stats
        assert "real_time_factor" in stats
        assert stats["total_audio_s"] > 0  # We've transcribed some audio above


@pytest.mark.skipif(not MODEL_EXISTS, reason="MedASR model not downloaded")
class TestMedASRModelLoading:
    """Test model loading edge cases."""

    def test_missing_model_file(self):
        """Should raise FileNotFoundError for missing model."""
        from src.asr.medasr_pipeline import MedASRPipeline
        with pytest.raises(FileNotFoundError, match="model"):
            MedASRPipeline(model_dir="nonexistent/path")

    def test_missing_tokens_file(self, tmp_path):
        """Should raise FileNotFoundError for missing tokens."""
        from src.asr.medasr_pipeline import MedASRPipeline
        import shutil

        # Copy model but not tokens
        model_tmp = tmp_path / "model_only"
        model_tmp.mkdir()
        shutil.copy(MODEL_DIR / "model.int8.onnx", model_tmp / "model.int8.onnx")

        with pytest.raises(FileNotFoundError, match="tokens"):
            MedASRPipeline(model_dir=str(model_tmp))


# ============================================================
# Integration Test: Audio → MedASR → Post-processing
# ============================================================


@pytest.mark.skipif(not MODEL_EXISTS, reason="MedASR model not downloaded")
class TestASRIntegration:
    """End-to-end integration: synthetic audio → transcript."""

    @pytest.fixture(scope="class")
    def pipeline(self):
        from src.asr.medasr_pipeline import MedASRPipeline
        return MedASRPipeline(model_dir=str(MODEL_DIR), num_threads=2)

    def test_silence_produces_empty_cleaned(self, pipeline):
        """Silent audio → empty cleaned transcript."""
        silence = np.zeros(16000 * 7, dtype=np.float32)
        raw = pipeline.transcribe(silence)
        cleaned = clean_transcript(raw)
        assert cleaned == "" or len(cleaned) < 5

    def test_pipeline_output_is_cleaned(self, pipeline):
        """Cleaning a transcript should produce valid output."""
        # We can't generate real speech synthetically, but we can
        # test that the cleaning pipeline handles whatever MedASR outputs
        audio = np.random.randn(16000 * 7).astype(np.float32) * 0.1
        raw = pipeline.transcribe(audio)
        cleaned = clean_transcript(raw)
        assert isinstance(cleaned, str)
        # If non-empty, first char should be uppercase
        if cleaned:
            assert cleaned[0].isupper() or not cleaned[0].isalpha()
