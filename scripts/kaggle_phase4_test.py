"""
OR-Symphony — Full Pipeline Test (Phase 2 + 3 + 4)

This script runs the entire OR-Symphony pipeline:
  Phase 2: MedASR transcription (from WAV file)
  Phase 3: Event extraction + Rolling buffer
  Phase 4: MedGemma LLM inference (real model or mock)

Designed for Kaggle (GPU runtime) but works locally in mock mode.

Usage — Kaggle (real MedGemma):
    python scripts/kaggle_phase4_test.py \\
        --wav /kaggle/input/or-audio/sample.wav \\
        --model /kaggle/input/medgemma-gguf/medgemma-4b-it-Q3_K_M.gguf \\
        --gpu-layers -1

Usage — Kaggle with simulated transcript (no WAV):
    python scripts/kaggle_phase4_test.py \\
        --model /kaggle/input/medgemma-gguf/medgemma-4b-it-Q3_K_M.gguf \\
        --gpu-layers -1 \\
        --simulate

Usage — Local (mock mode, no model needed):
    python scripts/kaggle_phase4_test.py --simulate --mock
    python scripts/kaggle_phase4_test.py --wav recording.wav --mock
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ════════════════════════════════════════════════════════════
# Simulated surgical transcript (used when no WAV is provided)
# Covers multiple phases so MedGemma can demonstrate phase tracking
# ════════════════════════════════════════════════════════════

SIMULATED_TRANSCRIPT_CHUNKS = [
    # Pre-op / Time-out
    "Good morning everyone. Let's do our surgical timeout. "
    "Patient is Jane Doe, date of birth March 15 1978. "
    "We are performing a laparoscopic cholecystectomy. "
    "Allergies are penicillin. Consent is verified and signed. "
    "Antibiotic cefazolin 2 grams has been given.",

    # Induction
    "Okay let's proceed with induction. "
    "Administering 200 micrograms of fentanyl IV. "
    "Giving 200 milligrams propofol IV push now. "
    "Patient is asleep. Giving 50 milligrams rocuronium for paralysis. "
    "Proceeding with direct laryngoscopy. Grade one view. "
    "Tube is in. Bilateral breath sounds confirmed. "
    "Securing the endotracheal tube at 22 centimeters.",

    # Positioning & Prep
    "Let's get the patient in reverse trendelenburg position. "
    "Arms are tucked and padded. All pressure points checked. "
    "Prepping the abdomen with chlorhexidine. "
    "Draping the patient now. Sterile field established.",

    # Incision & Port Placement
    "Making the infraumbilical incision with the 15 blade. "
    "Inserting the Veress needle. Insufflating to 15 millimeters of mercury. "
    "Placing the 12 millimeter trocar. Camera is in. "
    "Placing the working ports under direct visualization. "
    "Three additional 5 millimeter ports placed.",

    # Main Procedure
    "Grasping the gallbladder fundus. Retracting cephalad. "
    "Dissecting the triangle of Calot. Identifying the cystic duct and cystic artery. "
    "Achieving the critical view of safety. Two structures entering the gallbladder confirmed. "
    "Placing clips on the cystic duct. Two proximal, one distal. "
    "Dividing the cystic duct between clips. "
    "Clipping the cystic artery. Two clips proximal, one distal. "
    "Dividing the artery. Now dissecting the gallbladder off the liver bed. "
    "Using electrocautery on 30 watts. Bovie please.",

    # Vitals check mid-surgery
    "Heart rate is 72. Blood pressure 118 over 76. "
    "SpO2 is 99 percent. End tidal CO2 is 35. "
    "Estimated blood loss is 25 milliliters. Patient is doing well.",

    # Hemostasis & Closing
    "Gallbladder is free. Placing it in the specimen bag. "
    "Irrigating the gallbladder fossa. Checking for hemostasis. "
    "The liver bed looks dry. No bile leak seen. "
    "Removing the specimen through the umbilical port. "
    "Desufflating the abdomen. Removing the ports under direct vision. "
    "Closing the fascia at the umbilical site with 0 vicryl suture. "
    "Closing the skin with 4-0 monocryl subcuticular stitch. "
    "Applying steri-strips and dressings.",

    # Emergence
    "Surgery is complete. Excellent result. "
    "Turning off the sevoflurane. "
    "Giving 200 milligrams sugammadex for reversal. "
    "Patient is breathing spontaneously. Tidal volumes are adequate. "
    "Patient is opening eyes to command. "
    "Extubating now. Extubation successful. "
    "Patient is comfortable. Transferring to the PACU.",
]


def load_medasr():
    """Load MedASR pipeline."""
    from src.asr.medasr_pipeline import MedASRPipeline
    print("  Loading MedASR model...")
    t0 = time.perf_counter()
    pipeline = MedASRPipeline()
    elapsed = time.perf_counter() - t0
    print(f"  MedASR loaded in {elapsed:.2f}s")
    return pipeline


def transcribe_wav(pipeline, wav_path: str, chunk_duration_s: float = 7.0):
    """Transcribe a WAV file through MedASR in chunks.

    Returns list of (chunk_num, raw_text, cleaned_text, duration_s, inference_time_s).
    """
    import numpy as np
    import soundfile as sf
    from src.asr.postprocess import clean_transcript
    from src.ingest.audio_preprocess import detect_silence, compute_rms_db

    print(f"  Reading WAV: {wav_path}")
    audio, sr = sf.read(wav_path, dtype="float32")

    # Convert to mono if stereo
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    # Resample to 16kHz if needed
    if sr != 16000:
        from src.ingest.audio_preprocess import resample
        print(f"  Resampling from {sr}Hz to 16000Hz...")
        audio = resample(audio, sr, 16000)
        sr = 16000

    total_duration = len(audio) / sr
    print(f"  Audio: {total_duration:.1f}s, {sr}Hz, {len(audio)} samples")

    # Chunk the audio
    chunk_samples = int(chunk_duration_s * sr)
    chunks = []
    for start in range(0, len(audio), chunk_samples):
        chunk = audio[start : start + chunk_samples]
        if len(chunk) > sr * 0.5:  # skip chunks < 0.5s
            chunks.append(chunk)

    print(f"  Split into {len(chunks)} chunks ({chunk_duration_s}s each)")
    print()

    results = []
    for i, chunk in enumerate(chunks):
        chunk_dur = len(chunk) / sr
        rms = compute_rms_db(chunk)
        is_silent = detect_silence(chunk, threshold_db=-40.0)

        if is_silent:
            print(f"  Chunk {i+1:2d}/{len(chunks)}: {chunk_dur:.1f}s | RMS {rms:.0f}dB | SILENT (skipped)")
            results.append((i + 1, "", "", chunk_dur, 0.0, True))
            continue

        t0 = time.perf_counter()
        raw_text = pipeline.transcribe(chunk, sample_rate=sr)
        elapsed = time.perf_counter() - t0
        cleaned = clean_transcript(raw_text)

        print(f"  Chunk {i+1:2d}/{len(chunks)}: {chunk_dur:.1f}s | RMS {rms:.0f}dB | {elapsed:.2f}s")
        print(f"         \"{cleaned[:80]}{'...' if len(cleaned) > 80 else ''}\"")

        results.append((i + 1, raw_text, cleaned, chunk_dur, elapsed, False))

    return results


def run_pipeline(args):
    """Run the full Phase 2 → 3 → 4 pipeline."""
    from src.state.rolling_buffer import RollingBuffer
    from src.state.event_extractor import EventExtractor
    from src.state.llm_engine import LLMEngine
    from src.state.prompt_templates import (
        build_full_prompt,
        build_context_prompt,
        parse_llm_response,
        SYSTEM_PROMPT,
    )

    sep = "=" * 78
    thin_sep = "-" * 78
    lines = []  # output file lines
    console_lines = []  # everything we print

    def log(text=""):
        """Print and collect output."""
        try:
            print(text)
        except UnicodeEncodeError:
            print(text.encode("ascii", errors="replace").decode("ascii"))
        lines.append(text)

    # ── Header ──────────────────────────────────────────────
    log(sep)
    log("  OR-Symphony — Full Pipeline Test (Phase 2 + 3 + 4)")
    log(sep)
    log(f"  Date:          {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  Mode:          {'MOCK (no real model)' if args.mock else 'REAL MedGemma'}")
    log(f"  Input:         {'Simulated transcript' if args.simulate else args.wav}")
    if args.model:
        log(f"  Model:         {args.model}")
    log(f"  GPU layers:    {args.gpu_layers}")
    log(f"  n_ctx:         {args.n_ctx}")
    log("")

    # ────────────────────────────────────────────────────────
    # PHASE 2: MedASR Transcription
    # ────────────────────────────────────────────────────────
    log(sep)
    log("  PHASE 2 — MedASR TRANSCRIPTION")
    log(sep)
    log("")

    transcript_chunks = []  # list of (chunk_num, cleaned_text)

    if args.simulate:
        log("  [Using simulated surgical transcript — skipping MedASR]")
        log("")
        for i, text in enumerate(SIMULATED_TRANSCRIPT_CHUNKS):
            log(f"  Chunk {i+1:2d}: \"{text[:90]}{'...' if len(text) > 90 else ''}\"")
            transcript_chunks.append((i + 1, text))
        log("")
        log(f"  Total simulated chunks: {len(transcript_chunks)}")
    else:
        # Real MedASR from WAV
        if not args.wav:
            log("  ERROR: No --wav file provided and --simulate not set.")
            log("  Use --simulate for transcript-only mode, or provide a WAV file.")
            return

        wav_path = Path(args.wav)
        if not wav_path.exists():
            log(f"  ERROR: WAV file not found: {wav_path}")
            return

        pipeline = load_medasr()
        asr_results = transcribe_wav(pipeline, str(wav_path))

        log("")
        log("  Per-chunk MedASR results:")
        log("")
        for chunk_num, raw, cleaned, dur, inf_time, is_silent in asr_results:
            if is_silent:
                log(f"  Chunk {chunk_num:2d} | {dur:.1f}s | SILENT")
            else:
                log(f"  Chunk {chunk_num:2d} | {dur:.1f}s | {inf_time:.2f}s inference")
                log(f"    Raw:     \"{raw}\"")
                log(f"    Cleaned: \"{cleaned}\"")
                if cleaned.strip():
                    transcript_chunks.append((chunk_num, cleaned))
            log("")

    combined_transcript = " ".join(text for _, text in transcript_chunks)
    log(thin_sep)
    log("  COMBINED TRANSCRIPT:")
    log(f"  {combined_transcript[:500]}{'...' if len(combined_transcript) > 500 else ''}")
    log(f"  ({len(combined_transcript)} chars total)")
    log("")

    # ────────────────────────────────────────────────────────
    # PHASE 3: Event Extraction + Rolling Buffer
    # ────────────────────────────────────────────────────────
    log(sep)
    log("  PHASE 3 — EVENT EXTRACTION + ROLLING BUFFER")
    log(sep)
    log("")

    extractor = EventExtractor()
    buffer = RollingBuffer(window_s=300)  # 5 min window for test

    all_events_by_chunk = []

    for chunk_num, text in transcript_chunks:
        events = extractor.extract(text)
        event_dicts = [e.to_dict() for e in events]
        buffer.add(text, events=event_dicts)
        all_events_by_chunk.append((chunk_num, text, event_dicts))

        if event_dicts:
            log(f"  Chunk {chunk_num:2d}: {len(event_dicts)} events")
            for ev in event_dicts:
                val = ev.get("value", "")
                unit = ev.get("unit", "")
                detail = ev.get("detail", "")
                val_str = f" = {val}" if val else ""
                unit_str = f" {unit}" if unit else ""
                detail_str = f" ({detail})" if detail else ""
                log(f"    [{ev['category']:12s}] {ev['type']:20s}{val_str}{unit_str}{detail_str}")
        else:
            log(f"  Chunk {chunk_num:2d}: (no events)")

    log("")
    total_events = sum(len(evts) for _, _, evts in all_events_by_chunk)
    log(f"  Total events extracted: {total_events}")
    log("")

    # Buffer state
    log("  Rolling Buffer State:")
    log(f"    Entries:    {buffer.entry_count}")
    log(f"    Characters: {buffer.total_chars}")
    log("")

    # All events in buffer
    buf_events = buffer.get_events()
    log(f"  All Events in Buffer ({len(buf_events)}):")
    cat_counts = {}
    for ev in buf_events:
        cat = ev["category"]
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
    for cat, count in sorted(cat_counts.items()):
        log(f"    {cat:15s}: {count}")
    log("")

    # LLM context
    context = buffer.get_context_for_llm(max_chars=3000)
    log("  LLM Context (what Phase 4 receives):")
    log(f"    Transcript length: {len(context['transcript'])} chars")
    log(f"    Events count:      {len(context['events'])}")
    log(f"    Entry count:       {context['entry_count']}")
    log("")

    # ────────────────────────────────────────────────────────
    # PHASE 4: MedGemma LLM Inference
    # ────────────────────────────────────────────────────────
    log(sep)
    log("  PHASE 4 — MedGemma LLM INFERENCE")
    log(sep)
    log("")

    # Initialize LLM engine
    if not args.mock:
        # GPU diagnostics (before model load)
        log("  GPU DIAGNOSTICS:")
        try:
            import subprocess
            nv = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10
            )
            if nv.returncode == 0:
                for gpu_line in nv.stdout.strip().split("\n"):
                    log(f"    GPU: {gpu_line.strip()}")
            else:
                log("    GPU: nvidia-smi not available")
        except Exception:
            log("    GPU: nvidia-smi not found")

        try:
            import llama_cpp
            log(f"    llama-cpp-python: {getattr(llama_cpp, '__version__', '?')}")
            lib = getattr(llama_cpp, "llama_cpp", None)
            if lib and hasattr(lib, "llama_supports_gpu_offload"):
                gpu_ok = bool(lib.llama_supports_gpu_offload())
                log(f"    GPU offload support: {gpu_ok}")
                if not gpu_ok and args.gpu_layers != 0:
                    log("    WARNING: GPU layers requested but CUDA not available!")
                    log("    Reinstall with: pip install llama-cpp-python \\")
                    log("      --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124")
            else:
                log("    GPU offload: cannot determine")
        except ImportError:
            log("    llama-cpp-python: not installed")
        log("")

    if args.mock:
        llm = LLMEngine(mode="mock")
        log("  Engine: MOCK mode (keyword-based, no real model)")
    else:
        model_path = args.model
        if not model_path:
            # Try default paths
            for candidate in [
                "models/medgemma/medgemma-4b-it-Q3_K_M.gguf",
                "/kaggle/input/medgemma-gguf/medgemma-4b-it-Q3_K_M.gguf",
            ]:
                if Path(candidate).exists():
                    model_path = candidate
                    break

        if not model_path or not Path(model_path).exists():
            log(f"  ERROR: Model not found. Tried: {model_path}")
            log("  Use --mock for mock mode, or provide --model path.")
            return

        log(f"  Loading model: {model_path}")
        log(f"  GPU layers: {args.gpu_layers}, n_ctx: {args.n_ctx}")
        t0 = time.perf_counter()
        llm = LLMEngine(
            model_path=model_path,
            mode="real",
            n_ctx=args.n_ctx,
            n_gpu_layers=args.gpu_layers,
            temperature=0.1,
            verbose=False,
        )
        load_time = time.perf_counter() - t0
        log(f"  Model loaded in {load_time:.2f}s")

    log(f"  Engine mode: {llm.mode}")
    log("")

    # Build prompts
    user_prompt = build_context_prompt(context)
    prompt_display = build_full_prompt(context, model_format="gemma")  # for output file

    log("  PROMPT SENT TO MODEL:")
    log(thin_sep)
    # Show full prompt in output file
    for pline in prompt_display.split("\n"):
        log(f"  {pline}")
    log(thin_sep)
    log(f"  Prompt length: {len(prompt_display)} chars")
    log("")

    # Run inference (chat completion for real, keyword scan for mock)
    log("  Running inference...")
    t0 = time.perf_counter()
    result = llm.generate_chat(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=1024,
    )
    inference_time = time.perf_counter() - t0
    log(f"  Inference complete in {inference_time:.3f}s")
    log(f"  Tokens generated: {result['tokens_generated']}")
    log(f"  Mode: {result['mode']}")
    log("")

    # Raw LLM output
    log("  RAW LLM OUTPUT:")
    log(thin_sep)
    for rline in result["text"].split("\n"):
        log(f"  {rline}")
    log(thin_sep)
    log("")

    # Parse response
    parsed_state = parse_llm_response(result["text"])
    log("  PARSED SURGICAL STATE (validated JSON):")
    log(thin_sep)
    state_json = json.dumps(parsed_state, indent=2)
    for jline in state_json.split("\n"):
        log(f"  {jline}")
    log(thin_sep)
    log("")

    # ────────────────────────────────────────────────────────
    # Per-chunk progressive inference (shows how state evolves)
    # ────────────────────────────────────────────────────────
    log(sep)
    log("  PROGRESSIVE INFERENCE — State evolution per chunk")
    log(sep)
    log("")
    log("  Feeding chunks one-by-one and running inference after each")
    log("  to show how the surgical state evolves over time.")
    log("")

    # Fresh buffer + engine for progressive test
    prog_buffer = RollingBuffer(window_s=300)

    for chunk_num, text in transcript_chunks:
        events = extractor.extract(text)
        event_dicts = [e.to_dict() for e in events]
        prog_buffer.add(text, events=event_dicts)

        # Build prompt from accumulated buffer
        ctx = prog_buffer.get_context_for_llm(max_chars=3000)
        u_prompt = build_context_prompt(ctx)

        t0 = time.perf_counter()
        res = llm.generate_chat(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=u_prompt,
            max_tokens=1024,
        )
        elapsed = time.perf_counter() - t0

        state = parse_llm_response(res["text"])

        phase = state.get("surgical_phase", "unknown")
        conf = state.get("phase_confidence", 0.0)
        meds = state.get("medications_active", [])
        devices = state.get("devices_active", [])
        risks = state.get("risk_flags", [])
        next_step = state.get("predicted_next_step", "")
        vitals = state.get("vitals_status", {})

        log(f"  +-- After Chunk {chunk_num} ({elapsed:.3f}s, {res['tokens_generated']} tok)")
        log(f"  |  Input: \"{text[:70]}{'...' if len(text) > 70 else ''}\"")
        log(f"  |  Phase: {phase} (confidence: {conf})")
        if meds:
            log(f"  |  Meds:  {', '.join(meds)}")
        if devices:
            log(f"  |  Devs:  {', '.join(devices)}")
        if risks:
            log(f"  |  Risks: {', '.join(risks)}")
        hr = vitals.get("heart_rate")
        bp = vitals.get("blood_pressure")
        spo2 = vitals.get("spo2")
        if hr or bp or spo2:
            log(f"  |  Vitals: HR={hr}, BP={bp}, SpO2={spo2} [{vitals.get('overall_status', '?')}]")
        log(f"  |  Next:  {next_step}")
        log(f"  +{'-' * 76}")
        log("")

    # ────────────────────────────────────────────────────────
    # Summary
    # ────────────────────────────────────────────────────────
    log(sep)
    log("  SUMMARY")
    log(sep)
    log(f"  Pipeline mode:        {llm.mode}")
    log(f"  Input:                {'Simulated' if args.simulate else args.wav}")
    log(f"  Transcript chunks:    {len(transcript_chunks)}")
    log(f"  Total events:         {total_events}")
    log(f"  Final phase:          {parsed_state.get('surgical_phase', '?')}")
    log(f"  Final confidence:     {parsed_state.get('phase_confidence', '?')}")
    log(f"  Active medications:   {parsed_state.get('medications_active', [])}")
    log(f"  Active devices:       {parsed_state.get('devices_active', [])}")
    log(f"  Risk flags:           {parsed_state.get('risk_flags', [])}")
    log(f"  Vitals status:        {parsed_state.get('vitals_status', {}).get('overall_status', '?')}")
    log(f"  Inference latency:    {inference_time:.3f}s")
    log(f"  LLM stats:            {llm.stats}")
    log("")
    log(sep)
    log("  END OF REPORT")
    log(sep)

    # ── Write output file ──────────────────────────────────
    out_dir = Path(__file__).resolve().parent.parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    if args.output:
        out_path = Path(args.output)
    else:
        mode_tag = "mock" if args.mock else "real"
        input_tag = "sim" if args.simulate else "wav"
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"phase4_test_{mode_tag}_{input_tag}_{ts}.txt"

    out_path.write_text("\n".join(lines), encoding="utf-8")

    print()
    print(f"  Output saved to: {out_path}")
    print(f"  File size: {out_path.stat().st_size:,} bytes")

    # Also save the parsed state as JSON
    json_path = out_path.with_suffix(".json")
    json_path.write_text(json.dumps(parsed_state, indent=2), encoding="utf-8")
    print(f"  JSON state: {json_path}")


def main():
    parser = argparse.ArgumentParser(
        description="OR-Symphony — Full Pipeline Test (Phase 2 + 3 + 4)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Local mock test (no model needed):
  python scripts/kaggle_phase4_test.py --simulate --mock

  # Local with WAV file in mock mode:
  python scripts/kaggle_phase4_test.py --wav recording.wav --mock

  # Kaggle with simulated transcript + real model:
  python scripts/kaggle_phase4_test.py --simulate \\
      --model /kaggle/input/medgemma-gguf/medgemma-4b-it-Q3_K_M.gguf \\
      --gpu-layers -1

  # Kaggle full pipeline (WAV + real model):
  python scripts/kaggle_phase4_test.py \\
      --wav /kaggle/input/or-audio/sample.wav \\
      --model /kaggle/input/medgemma-gguf/medgemma-4b-it-Q3_K_M.gguf \\
      --gpu-layers -1
        """,
    )
    parser.add_argument(
        "--wav", type=str, default=None,
        help="Path to WAV audio file (50-60s surgical clip)"
    )
    parser.add_argument(
        "--simulate", action="store_true",
        help="Use simulated surgical transcript instead of WAV"
    )
    parser.add_argument(
        "--mock", action="store_true",
        help="Use mock LLM engine (no real model, keyword-based)"
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Path to MedGemma GGUF model file"
    )
    parser.add_argument(
        "--gpu-layers", type=int, default=0,
        help="GPU layers to offload (-1 = all, 0 = CPU only)"
    )
    parser.add_argument(
        "--n-ctx", type=int, default=4096,
        help="LLM context window size (default: 4096)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output file path (default: outputs/phase4_test_<mode>_<ts>.txt)"
    )

    args = parser.parse_args()

    if not args.simulate and not args.wav:
        print("ERROR: Provide --wav <file> or --simulate")
        print("Run with --help for usage examples.")
        sys.exit(1)

    run_pipeline(args)


if __name__ == "__main__":
    main()
