"""
Live Phase 2 + Phase 3 combined test.

Records microphone audio for a configurable duration (default 60s),
transcribes each chunk through MedASR (Phase 2), then feeds the
transcript through EventExtractor + RollingBuffer (Phase 3).

Saves a detailed output file with both Phase 2 (raw ASR) and
Phase 3 (structured events + buffer state) results.

Usage:
    python scripts/live_phase2_phase3_test.py                  # 60s recording
    python scripts/live_phase2_phase3_test.py --duration 50    # 50s recording
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.asr.medasr_pipeline import MedASRPipeline
from src.asr.postprocess import clean_transcript
from src.ingest.audio_preprocess import detect_silence, compute_rms_db
from src.ingest.mic_stream import MicrophoneStream
from src.state.rolling_buffer import RollingBuffer
from src.state.event_extractor import EventExtractor


def main():
    parser = argparse.ArgumentParser(
        description="Live Phase 2 + Phase 3 combined test"
    )
    parser.add_argument(
        "--duration", type=int, default=60,
        help="Recording duration in seconds (default 60)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output text file path (default: outputs/phase2_phase3_test_<timestamp>.txt)"
    )
    parser.add_argument(
        "--window", type=int, default=180,
        help="Rolling buffer window in seconds (default 180)"
    )
    args = parser.parse_args()

    # Prepare output path
    out_dir = Path(__file__).resolve().parent.parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    if args.output:
        out_path = Path(args.output)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"phase2_phase3_test_{ts}.txt"

    # ── Load model ──────────────────────────────────────────
    print("Loading MedASR model...")
    t0 = time.perf_counter()
    pipeline = MedASRPipeline()
    model_load_time = time.perf_counter() - t0
    print(f"  Model loaded in {model_load_time:.2f}s")

    # ── Initialize Phase 3 ─────────────────────────────────
    extractor = EventExtractor()
    buffer = RollingBuffer(window_s=args.window)
    print(f"  EventExtractor: {len(extractor.categories)} categories")
    print(f"  RollingBuffer:  {args.window}s window")

    # ── Record audio ────────────────────────────────────────
    stream = MicrophoneStream(
        sample_rate=16000,
        chunk_duration_s=7.0,
        overlap_duration_s=2.0,
    )

    print()
    print("=" * 70)
    print("  OR-Symphony — Live Phase 2 + Phase 3 Test")
    print("=" * 70)
    print(f"  Duration: {args.duration}s | Chunk: 7s | Overlap: 2s")
    print(f"  Output:   {out_path}")
    print()
    print("  Speak medical phrases like:")
    print('    "Administering 100 milligrams propofol IV push."')
    print('    "Heart rate 72, blood pressure 120 over 80."')
    print('    "Beginning skin incision, bovie on."')
    print('    "Estimated blood loss 200 milliliters."')
    print("=" * 70)

    input("\n>>> Press ENTER to start recording... ")
    print()

    stream.start()

    for remaining in range(args.duration, 0, -1):
        sys.stdout.write(f"\r  Recording... {remaining}s remaining  ")
        sys.stdout.flush()
        time.sleep(1)

    stream.stop()
    print("\n  Recording stopped.\n")

    chunks = stream.get_all_chunks()
    print(f"  Chunks captured: {len(chunks)}")

    if not chunks:
        print("  No audio chunks captured. Try again with a longer duration.")
        return

    # ── Process each chunk ──────────────────────────────────
    # Store per-chunk results for output file
    chunk_results = []

    print()
    print("=" * 70)
    print("  PROCESSING CHUNKS")
    print("=" * 70)

    for i, chunk in enumerate(chunks):
        chunk_dur = len(chunk) / 16000
        rms = compute_rms_db(chunk)
        is_silent = detect_silence(chunk, threshold_db=-40.0)

        result = {
            "chunk_num": i + 1,
            "duration_s": round(chunk_dur, 2),
            "rms_db": round(rms, 1),
            "is_silent": is_silent,
            "raw_text": "",
            "cleaned_text": "",
            "inference_time_s": 0.0,
            "events": [],
        }

        if is_silent:
            print(f"  Chunk {i+1}/{len(chunks)}: {chunk_dur:.2f}s | RMS: {rms:.1f} dB | SILENCE (skipped)")
            chunk_results.append(result)
            continue

        # Phase 2: MedASR transcription
        t0 = time.perf_counter()
        raw_text = pipeline.transcribe(chunk, sample_rate=16000)
        elapsed = time.perf_counter() - t0
        cleaned = clean_transcript(raw_text)

        result["raw_text"] = raw_text
        result["cleaned_text"] = cleaned
        result["inference_time_s"] = round(elapsed, 3)

        # Phase 3: Event extraction + buffer
        events = extractor.extract(cleaned)
        event_dicts = [e.to_dict() for e in events]
        result["events"] = event_dicts

        # Add to rolling buffer
        if cleaned.strip():
            buffer.add(cleaned, events=event_dicts)

        # Print live output
        print(f"\n  Chunk {i+1}/{len(chunks)}: {chunk_dur:.2f}s | RMS: {rms:.1f} dB | {elapsed:.2f}s inference")
        print(f"    Raw MedASR:  \"{raw_text}\"")
        print(f"    Cleaned:     \"{cleaned}\"")
        if events:
            for ev in events:
                val_str = f" = {ev.value}" if ev.value else ""
                unit_str = f" {ev.unit}" if ev.unit else ""
                detail_str = f" ({ev.detail})" if ev.detail else ""
                print(f"    -> {ev.category}:{ev.event_type}{val_str}{unit_str}{detail_str} [conf={ev.confidence}]")
        else:
            print(f"    -> (no events extracted)")

        chunk_results.append(result)

    # ── Build output file ───────────────────────────────────
    lines = []
    sep = "=" * 70

    lines.append(sep)
    lines.append("  OR-Symphony — Phase 2 + Phase 3 Combined Test Output")
    lines.append(sep)
    lines.append(f"  Date:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  Duration: {args.duration}s recorded")
    lines.append(f"  Chunks:   {len(chunks)} captured")
    lines.append(f"  Model:    MedASR INT8 (loaded in {model_load_time:.2f}s)")
    lines.append(f"  Buffer:   {args.window}s rolling window")
    lines.append("")

    # ── SECTION 1: Phase 2 — Raw MedASR Output ─────────────
    lines.append(sep)
    lines.append("  PHASE 2 — RAW MedASR TRANSCRIPTION")
    lines.append(sep)
    lines.append("")

    for r in chunk_results:
        status = "SILENCE" if r["is_silent"] else "OK"
        lines.append(f"  Chunk {r['chunk_num']:2d} | {r['duration_s']:.2f}s | RMS: {r['rms_db']:.1f} dB | {status}")
        if r["is_silent"]:
            lines.append(f"    Raw:     (silence — skipped)")
            lines.append(f"    Cleaned: (silence — skipped)")
        else:
            lines.append(f"    Raw:     \"{r['raw_text']}\"")
            lines.append(f"    Cleaned: \"{r['cleaned_text']}\"")
            lines.append(f"    Inference: {r['inference_time_s']}s")
        lines.append("")

    # Combined Phase 2 output
    combined_raw = " ".join(r["raw_text"] for r in chunk_results if r["raw_text"])
    combined_cleaned = " ".join(r["cleaned_text"] for r in chunk_results if r["cleaned_text"])

    lines.append("-" * 70)
    lines.append("  COMBINED RAW MedASR OUTPUT:")
    lines.append(f"  {combined_raw}")
    lines.append("")
    lines.append("  COMBINED CLEANED OUTPUT:")
    lines.append(f"  {combined_cleaned}")
    lines.append("")

    # ── SECTION 2: Phase 3 — Event Extraction ──────────────
    lines.append(sep)
    lines.append("  PHASE 3 — EVENT EXTRACTION (per chunk)")
    lines.append(sep)
    lines.append("")

    total_events = 0
    for r in chunk_results:
        if r["is_silent"]:
            continue
        lines.append(f"  Chunk {r['chunk_num']:2d}: \"{r['cleaned_text']}\"")
        if r["events"]:
            for ev in r["events"]:
                val = ev.get("value", "")
                unit = ev.get("unit", "")
                detail = ev.get("detail", "")
                conf = ev.get("confidence", 0)
                detail_str = f" ({detail})" if detail else ""
                lines.append(f"    -> [{ev['category']:12s}] {ev['type']:20s} {val} {unit}{detail_str} [conf={conf}]")
                total_events += 1
        else:
            lines.append(f"    -> (no events)")
        lines.append("")

    lines.append(f"  Total events extracted: {total_events}")
    lines.append("")

    # ── SECTION 3: Phase 3 — Rolling Buffer State ──────────
    lines.append(sep)
    lines.append("  PHASE 3 — ROLLING BUFFER STATE")
    lines.append(sep)
    lines.append("")
    lines.append(f"  Entries in buffer:  {buffer.entry_count}")
    lines.append(f"  Total characters:   {buffer.total_chars}")
    lines.append(f"  Total ever added:   {buffer.total_added}")
    lines.append("")

    lines.append("  FULL ROLLING TRANSCRIPT:")
    rolling_text = buffer.get_text()
    lines.append(f"  {rolling_text}")
    lines.append("")

    # All events in buffer
    all_events = buffer.get_events()
    lines.append(f"  ALL EVENTS IN BUFFER ({len(all_events)}):")
    for ev in all_events:
        val = ev.get("value", "")
        unit = ev.get("unit", "")
        detail = ev.get("detail", "")
        detail_str = f" ({detail})" if detail else ""
        lines.append(f"    [{ev['category']:12s}] {ev['type']:20s} {val} {unit}{detail_str}")
    lines.append("")

    # LLM context (what Phase 4 would receive)
    ctx = buffer.get_context_for_llm(max_chars=3000)
    lines.append("  LLM CONTEXT (what Phase 4 / MedGemma would receive):")
    lines.append(f"    transcript length: {len(ctx['transcript'])} chars")
    lines.append(f"    events count:      {len(ctx['events'])}")
    lines.append(f"    entry_count:       {ctx['entry_count']}")
    lines.append(f"    oldest_age:        {ctx['oldest_age_s']}s")
    lines.append(f"    newest_age:        {ctx['newest_age_s']}s")
    lines.append("")
    lines.append("  TRANSCRIPT FOR LLM:")
    lines.append(f"  {ctx['transcript']}")
    lines.append("")

    # ── SECTION 4: Summary ─────────────────────────────────
    lines.append(sep)
    lines.append("  SUMMARY")
    lines.append(sep)
    non_silent = [r for r in chunk_results if not r["is_silent"]]
    silent = [r for r in chunk_results if r["is_silent"]]
    avg_inference = (
        sum(r["inference_time_s"] for r in non_silent) / len(non_silent)
        if non_silent else 0
    )
    lines.append(f"  Chunks total:       {len(chunk_results)}")
    lines.append(f"  Chunks with speech: {len(non_silent)}")
    lines.append(f"  Chunks silent:      {len(silent)}")
    lines.append(f"  Avg inference time: {avg_inference:.3f}s per chunk")
    lines.append(f"  Total events:       {total_events}")
    lines.append(f"  Event categories:   {extractor.categories}")

    # Count events by category
    cat_counts = {}
    for ev in all_events:
        cat = ev["category"]
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
    if cat_counts:
        lines.append("  Events by category:")
        for cat, count in sorted(cat_counts.items()):
            lines.append(f"    {cat:15s}: {count}")

    lines.append("")
    lines.append(sep)
    lines.append("  END OF REPORT")
    lines.append(sep)

    # ── Write output file ──────────────────────────────────
    output_text = "\n".join(lines)
    out_path.write_text(output_text, encoding="utf-8")

    print()
    print(sep)
    print("  OUTPUT SAVED")
    print(sep)
    print(f"  File: {out_path}")
    print(f"  Size: {len(output_text)} chars")
    print(f"  Chunks: {len(non_silent)} transcribed, {len(silent)} silent")
    print(f"  Events: {total_events} extracted")
    print(sep)


if __name__ == "__main__":
    main()
