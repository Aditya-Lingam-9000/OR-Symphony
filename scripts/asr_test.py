"""
ASR test script — Record audio, transcribe with MedASR, print results.

Records from the default microphone for a specified duration, processes
each 7-second chunk through MedASR, and prints both raw and cleaned
transcripts.

Usage:
    python scripts/asr_test.py                    # Record 10s, transcribe
    python scripts/asr_test.py --duration 15      # Record 15s
    python scripts/asr_test.py --wav path/to.wav  # Transcribe existing WAV
    python scripts/asr_test.py --list-devices     # List audio devices
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.asr.medasr_pipeline import MedASRPipeline
from src.asr.postprocess import clean_transcript
from src.ingest.audio_preprocess import (
    detect_silence,
    compute_rms_db,
    load_wav,
    save_wav,
    normalize_audio,
)
from src.ingest.mic_stream import MicrophoneStream


def transcribe_wav(wav_path: str, pipeline: MedASRPipeline):
    """Transcribe an existing WAV file."""
    print(f"\nLoading WAV: {wav_path}")
    audio, sr = load_wav(wav_path)
    audio = normalize_audio(audio, source_sr=sr, target_sr=16000)
    duration = len(audio) / 16000
    print(f"  Duration: {duration:.2f}s | Samples: {len(audio)} | RMS: {compute_rms_db(audio):.1f} dB")

    print("\nTranscribing...")
    t0 = time.perf_counter()
    raw_text = pipeline.transcribe(audio, sample_rate=16000)
    elapsed = time.perf_counter() - t0

    cleaned = clean_transcript(raw_text)

    print(f"\n{'='*60}")
    print(f"  Raw transcript:     \"{raw_text}\"")
    print(f"  Cleaned transcript: \"{cleaned}\"")
    print(f"  Inference time:     {elapsed:.2f}s (RTF: {elapsed/duration:.2f})")
    print(f"{'='*60}")

    return cleaned


def transcribe_live(duration: int, pipeline: MedASRPipeline):
    """Record from microphone and transcribe in chunks."""
    print(f"\nRecording {duration}s from microphone...")
    print("  Chunk: 7s | Overlap: 2s | Sample rate: 16000 Hz")
    print()

    stream = MicrophoneStream(
        sample_rate=16000,
        chunk_duration_s=7.0,
        overlap_duration_s=2.0,
    )

    print("=" * 60)
    print("  🎤 SPEAK NOW! Say medical phrases like:")
    print('  "Administering 100 milligrams propofol IV push."')
    print('  "Patient vitals are stable, heart rate 72."')
    print("=" * 60)

    input("\n>>> Press ENTER to start recording... ")
    print()

    stream.start()

    # Countdown
    for remaining in range(duration, 0, -1):
        sys.stdout.write(f"\r  ⏱  Recording... {remaining}s remaining  ")
        sys.stdout.flush()
        time.sleep(1)

    stream.stop()
    print("\n  Recording stopped.\n")

    chunks = stream.get_all_chunks()
    print(f"  Chunks captured: {len(chunks)}")
    print()

    if not chunks:
        print("⚠️  No chunks produced. Try a longer recording duration.")
        return ""

    # Transcribe each chunk
    all_raw = []
    all_cleaned = []

    print(f"{'='*60}")
    print("  TRANSCRIPTION RESULTS")
    print(f"{'='*60}")

    for i, chunk in enumerate(chunks):
        chunk_dur = len(chunk) / 16000
        rms = compute_rms_db(chunk)
        is_silent = detect_silence(chunk, threshold_db=-40.0)

        if is_silent:
            print(f"\n  Chunk {i+1}: {chunk_dur:.2f}s | RMS: {rms:.1f} dB | SILENCE (skipped)")
            all_raw.append("")
            all_cleaned.append("")
            continue

        t0 = time.perf_counter()
        raw_text = pipeline.transcribe(chunk, sample_rate=16000)
        elapsed = time.perf_counter() - t0
        cleaned = clean_transcript(raw_text)

        all_raw.append(raw_text)
        all_cleaned.append(cleaned)

        print(f"\n  Chunk {i+1}: {chunk_dur:.2f}s | RMS: {rms:.1f} dB | {elapsed:.2f}s inference")
        print(f"    Raw:     \"{raw_text}\"")
        print(f"    Cleaned: \"{cleaned}\"")

    print(f"\n{'='*60}")
    combined_raw = " ".join(t for t in all_raw if t)
    combined_cleaned = " ".join(t for t in all_cleaned if t)
    print(f"  COMBINED RAW:     \"{combined_raw}\"")
    print(f"  COMBINED CLEANED: \"{combined_cleaned}\"")
    print(f"\n  Stats: {pipeline.stats}")
    print(f"{'='*60}")

    return combined_cleaned


def main():
    parser = argparse.ArgumentParser(description="MedASR test — transcribe audio")
    parser.add_argument("--duration", type=int, default=10, help="Recording duration in seconds")
    parser.add_argument("--wav", type=str, default=None, help="Transcribe existing WAV file instead of recording")
    parser.add_argument("--list-devices", action="store_true", help="List audio input devices")
    parser.add_argument("--model-dir", type=str, default=None, help="Path to model directory")
    args = parser.parse_args()

    if args.list_devices:
        devices = MicrophoneStream.list_devices()
        input_devs = [d for d in devices if d["max_input_channels"] > 0]
        print("Input devices:")
        for d in input_devs:
            print(f"  [{d['index']}] {d['name']} ({d['max_input_channels']} ch)")
        return

    # Load model
    print("Loading MedASR model...")
    t0 = time.perf_counter()
    pipeline = MedASRPipeline(model_dir=args.model_dir)
    print(f"Model loaded in {time.perf_counter() - t0:.2f}s")

    if args.wav:
        transcribe_wav(args.wav, pipeline)
    else:
        transcribe_live(args.duration, pipeline)


if __name__ == "__main__":
    main()
