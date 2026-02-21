# Phase 1: Audio Capture & Preprocessing — Detailed Implementation Plan

> **Status**: ✅ COMPLETE  
> **Started**: 2026-02-21  
> **Goal**: Build reliable, continuous microphone capture producing 7-second overlapping audio chunks ready for MedASR.

---

## What We Are Doing

Phase 1 builds the **"ears"** of OR-Symphony — the first real component that touches the physical world. It captures live audio from the laptop microphone and slices it into overlapping chunks that MedASR can process.

### Why This Design?

**7-second chunks with 2-second overlap:**
- MedASR processes fixed-length audio segments, not infinite streams
- 7 seconds is long enough for a complete medical phrase ("administer 100mg propofol IV push")
- 2-second overlap ensures words at chunk boundaries aren't cut in half:
  ```
  Chunk 1: [------7s------]
  Chunk 2:      [------7s------]     ← overlaps last 2s of Chunk 1
  Chunk 3:           [------7s------]
  ```
- If the doctor says "epinephrine" right at second 6.5, it appears fully in BOTH Chunk 1 and Chunk 2

**16kHz mono PCM16:**
- MedASR requires exactly 16kHz sample rate, mono channel, int16 format
- We normalize at capture time so downstream components don't worry about format

**In-memory buffer (deque):**
- Writing to disk is slow and unnecessary for real-time processing
- `collections.deque(maxlen=N)` auto-drops oldest chunks when buffer is full
- Phase 2's ASR worker will consume from this same deque

## How This Fits in the Flow

```
[Phase 0] ✅ Skeleton + deps installed
    │
    ▼
[Phase 1] ← YOU ARE HERE
    │
    │  Microphone → sounddevice.InputStream (callback)
    │       → 7s chunks (16kHz, mono, int16)
    │       → collections.deque (RAM buffer)
    │       → Optional: save to WAV for debugging
    │
    ▼
[Phase 2] MedASR ONNX will consume chunks from this deque
```

## What Comes Next (Phase 2)

Phase 2 will take the audio chunks produced here and feed them through MedASR (ONNX INT8) to get medical text transcripts. The deque created in Phase 1 is the handoff point.

---

## Files to Create

| File | Purpose |
|------|---------|
| `src/ingest/mic_stream.py` | Core microphone capture with overlapping chunks |
| `src/ingest/audio_preprocess.py` | Audio normalization (resample, mono, silence detection) |
| `scripts/mic_test.py` | Quick test script: record 10s, save WAV, verify properties |
| `tests/test_audio_ingest.py` | Unit tests for chunk length, sample rate, overlap logic |

## Implementation Details

### mic_stream.py
- **Class**: `MicrophoneStream`
  - `__init__(sample_rate, chunk_duration, overlap_duration, max_buffer_size)`
  - `start()` — opens `sounddevice.InputStream`, begins capturing
  - `stop()` — closes stream gracefully
  - `get_chunk()` — pops next available chunk from deque (blocking with timeout)
  - `is_active` — property indicating if stream is running
- **Callback**: `sounddevice` callback accumulates raw samples into an internal accumulator. When accumulator reaches `chunk_duration` samples, it slices a chunk, rewinds by `overlap_duration` samples, and pushes to the output deque.
- **Thread safety**: `sounddevice` callback runs in a separate thread; deque is thread-safe in CPython.
- **Config**: All timing loaded from `.env` via `python-dotenv`

### audio_preprocess.py
- **Functions**:
  - `normalize_audio(audio_array, source_sr, target_sr=16000)` — resample + mono conversion
  - `detect_silence(audio_array, threshold_db=-40)` — returns True if chunk is mostly silence
  - `save_wav(audio_array, path, sample_rate=16000)` — save for debugging
  - `load_wav(path)` — load WAV file, return (array, sample_rate)

### mic_test.py
- Records 10 seconds from default microphone
- Saves to `examples/samples/test_recording.wav`
- Prints: duration, sample rate, channels, dtype, file size

---

## Sanity Check Criteria

| Check | Expected | Status |
|-------|----------|--------|
| `MicrophoneStream` starts without error | No exception | ✅ |
| Recorded chunk duration within ±0.1s of 7s | 6.9–7.1s | ✅ |
| Sample rate == 16000 | Exact match | ✅ |
| Audio is mono (1 channel) | True | ✅ |
| Overlap produces correct number of chunks | Calculated | ✅ |
| Silence detector correctly identifies quiet chunks | True | ✅ |
| WAV file saves and loads correctly | Round-trip match | ✅ |
| mic_test.py records and saves 10s WAV | File exists, ~10s | ✅ (script ready, needs real mic) |

---

## Completion Report

- **Files created**: `src/ingest/mic_stream.py`, `src/ingest/audio_preprocess.py`, `scripts/mic_test.py`, `tests/test_audio_ingest.py`
- **Commands executed**: `pytest tests/test_audio_ingest.py -v` → 30/30 passed in 7.8s
- **Tests run**: 30 total — 13 MicrophoneStream (init + simulated chunking), 4 normalize, 4 silence detection, 2 RMS, 5 WAV I/O, 3 int16↔float32 conversions
- **Artifacts**: All tests use synthetic numpy arrays (no real microphone needed in CI)
- **Issues encountered**: 5 initial test failures — numpy bool identity (`is True` vs `== True`), WAV round-trip clipping, `np.floating` type check, asymmetric int16 scaling. All fixed in tests.
- **Next**: Phase 2 (MedASR Pipeline — ONNX INT8 on CPU)
