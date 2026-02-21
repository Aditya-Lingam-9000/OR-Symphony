"""
Microphone test script for OR-Symphony.

Records audio from the default microphone for a configurable duration,
saves it as a WAV file, and prints diagnostic information.

Usage:
    python scripts/mic_test.py
    python scripts/mic_test.py --duration 20 --output my_recording.wav
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingest.audio_preprocess import get_audio_info, save_wav
from src.ingest.mic_stream import MicrophoneStream


def main():
    parser = argparse.ArgumentParser(description="Test microphone capture")
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Recording duration in seconds (default: 10)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="examples/samples/test_recording.wav",
        help="Output WAV file path",
    )
    parser.add_argument(
        "--chunk-duration",
        type=float,
        default=7.0,
        help="Chunk duration in seconds (default: 7)",
    )
    parser.add_argument(
        "--overlap-duration",
        type=float,
        default=2.0,
        help="Overlap duration in seconds (default: 2)",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio devices and exit",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    # List devices
    print("\n=== Available Audio Input Devices ===")
    devices = MicrophoneStream.list_devices()
    if not devices:
        print("  ERROR: No audio input devices found!")
        sys.exit(1)
    for dev in devices:
        print(
            f"  [{dev['index']}] {dev['name']} "
            f"(channels={dev['max_input_channels']}, "
            f"rate={dev['default_samplerate']}Hz)"
        )

    if args.list_devices:
        sys.exit(0)

    # Record
    print(f"\n=== Recording {args.duration}s of audio ===")
    print(f"  Chunk: {args.chunk_duration}s, Overlap: {args.overlap_duration}s")
    print("  Speak into your microphone...\n")

    stream = MicrophoneStream(
        chunk_duration_s=args.chunk_duration,
        overlap_duration_s=args.overlap_duration,
    )

    all_chunks = []
    stream.start()

    try:
        record_start = time.time()
        while time.time() - record_start < args.duration:
            chunk = stream.get_chunk(timeout=2.0)
            if chunk is not None:
                all_chunks.append(chunk)
                info = get_audio_info(chunk, stream.sample_rate)
                print(
                    f"  Chunk {len(all_chunks)}: "
                    f"{info['duration_s']}s, "
                    f"RMS={info['rms_db']:.1f}dB, "
                    f"samples={info['num_samples']}"
                )
    except KeyboardInterrupt:
        print("\n  Recording interrupted by user.")
    finally:
        stream.stop()

    if not all_chunks:
        print("\n  ERROR: No chunks captured!")
        sys.exit(1)

    # Concatenate all chunks (handling overlap by using step_samples)
    # For saving purposes, we reconstruct the continuous audio
    step_samples = stream.step_samples
    reconstructed = all_chunks[0].copy()
    for chunk in all_chunks[1:]:
        # Append only the non-overlapping portion of each subsequent chunk
        reconstructed = np.concatenate([reconstructed, chunk[stream.overlap_samples:]])

    # Save
    output_path = save_wav(reconstructed, args.output, stream.sample_rate)

    # Report
    info = get_audio_info(reconstructed, stream.sample_rate)
    print(f"\n=== Recording Summary ===")
    print(f"  Output file: {output_path}")
    print(f"  Duration: {info['duration_s']}s")
    print(f"  Sample rate: {info['sample_rate']}Hz")
    print(f"  Samples: {info['num_samples']}")
    print(f"  Dtype: {info['dtype']}")
    print(f"  RMS: {info['rms_db']:.1f}dB")
    print(f"  Range: [{info['min']:.4f}, {info['max']:.4f}]")
    print(f"  Mono: {info['is_mono']}")
    print(f"  Chunks produced: {len(all_chunks)}")
    print(f"  File size: {output_path.stat().st_size} bytes")
    print(f"\n  ✅ Microphone test PASSED")


if __name__ == "__main__":
    main()
