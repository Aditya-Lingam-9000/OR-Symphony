"""
Phase 3 test script — Simulate transcript stream and show buffer + events.

Feeds realistic surgical transcript fragments into the rolling buffer
and event extractor, showing how context accumulates and events are
extracted in real-time.

Usage:
    python scripts/buffer_test.py              # Run simulation
    python scripts/buffer_test.py --window 60  # Use 60s window
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.state.rolling_buffer import RollingBuffer
from src.state.event_extractor import EventExtractor

# Simulated surgical transcript fragments (realistic OR speech)
SIMULATED_TRANSCRIPTS = [
    "patient is in the operating room, preparing for general anesthesia",
    "beginning induction, administering 200mg propofol IV push",
    "heart rate 72, blood pressure 120 over 80, SpO2 99 percent",
    "fentanyl 100 mcg IV push for pain control",
    "patient is now intubated, tube secured at 22 centimeters",
    "sevoflurane started at 2 percent, maintenance phase",
    "bovie on, making skin incision now",
    "estimated blood loss 50 ml so far",
    "heart rate 68, blood pressure 110 over 70, stable",
    "requesting suction please",
    "dissecting through subcutaneous tissue",
    "cefazolin 2 grams IV given for prophylaxis",
    "respiratory rate 14, EtCO2 35, ventilator settings unchanged",
    "blood pressure dropping, give phenylephrine 100 mcg IV push",
    "pressure responding, BP now 118 over 75",
    "beginning to close, suturing the fascia layer",
    "ondansetron 4 mg IV for nausea prophylaxis",
    "emergence, turning off sevoflurane",
    "patient is waking up, extubated successfully",
    "case is complete, moving to recovery",
]


def main():
    parser = argparse.ArgumentParser(description="Phase 3 buffer simulation test")
    parser.add_argument("--window", type=int, default=60, help="Buffer window in seconds (default 60 for demo)")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay between entries in seconds")
    args = parser.parse_args()

    print("=" * 70)
    print("  OR-Symphony — Phase 3: Rolling Buffer + Event Extractor Test")
    print("=" * 70)
    print(f"  Window: {args.window}s | Delay: {args.delay}s | Entries: {len(SIMULATED_TRANSCRIPTS)}")
    print()

    buffer = RollingBuffer(window_s=args.window)
    extractor = EventExtractor()

    print(f"  EventExtractor categories: {extractor.categories}")
    print()

    for i, text in enumerate(SIMULATED_TRANSCRIPTS):
        # Extract events
        events = extractor.extract(text)
        event_dicts = [e.to_dict() for e in events]

        # Add to buffer
        buffer.add(text, events=event_dicts)

        # Display
        print(f"  [{i+1:2d}/{len(SIMULATED_TRANSCRIPTS)}] \"{text}\"")

        if events:
            for ev in events:
                val_str = f" = {ev.value}" if ev.value else ""
                unit_str = f" {ev.unit}" if ev.unit else ""
                detail_str = f" ({ev.detail})" if ev.detail else ""
                print(f"         → {ev.category}:{ev.event_type}{val_str}{unit_str}{detail_str} [conf={ev.confidence}]")
        else:
            print(f"         → (no events)")
        print()

        time.sleep(args.delay)

    # Final summary
    print("=" * 70)
    print("  FINAL BUFFER STATE")
    print("=" * 70)
    print(f"  Entries in window: {buffer.entry_count}")
    print(f"  Total characters:  {buffer.total_chars}")
    print(f"  Total added:       {buffer.total_added}")
    print()

    print("  ROLLING TEXT:")
    print(f"  {buffer.get_text()[:500]}")
    print()

    all_events = buffer.get_events()
    print(f"  EVENTS IN WINDOW ({len(all_events)}):")
    for ev in all_events:
        val = ev.get("value", "")
        unit = ev.get("unit", "")
        print(f"    [{ev['category']:12s}] {ev['type']:20s} {val} {unit}".rstrip())
    print()

    # LLM context
    ctx = buffer.get_context_for_llm(max_chars=2000)
    print(f"  LLM CONTEXT SUMMARY:")
    print(f"    transcript length: {len(ctx['transcript'])} chars")
    print(f"    events count:      {len(ctx['events'])}")
    print(f"    entry_count:       {ctx['entry_count']}")
    print(f"    oldest_age:        {ctx['oldest_age_s']}s")
    print(f"    newest_age:        {ctx['newest_age_s']}s")
    print()

    print(f"  Total events extracted: {extractor.total_extracted}")
    print("=" * 70)


if __name__ == "__main__":
    main()
