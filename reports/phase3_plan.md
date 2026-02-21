# Phase 3: Rolling Memory + Event Extractor — Detailed Implementation Plan

> **Status**: ✅ COMPLETE  
> **Started**: 2026-02-21  
> **Goal**: Build a rolling transcript buffer (3-minute window) and a rule-based event extractor that identifies medications, procedures, vitals, and phase transitions.

---

## What We Are Doing

Phase 3 builds the **"short-term memory"** of OR-Symphony. It collects ASR transcripts into a sliding window and extracts structured medical events using pattern matching — no LLM needed yet.

### Why This Design?

**3-minute rolling buffer:**
- MedGemma (Phase 4) has a limited context window (~2048 tokens)
- 3 minutes of medical dictation ≈ 300–500 words ≈ 400–700 tokens → fits comfortably
- Older context is aged out — the OR moves fast, stale info is irrelevant
- Each transcript entry is timestamped for temporal ordering

**Rule-based event extractor (before MedGemma):**
- Many surgical events follow predictable patterns ("administering X mg Y")
- Regex/keyword extraction is instant (0ms) vs MedGemma (~15s per cycle)
- Provides a "fast path" for obvious events while MedGemma handles nuance
- Events feed into the structured JSON as preliminary data
- MedGemma later confirms/refines these in Phase 4

**Event categories:**
1. **Medications**: "administering 100mg propofol", "heparin 5000 units"
2. **Procedures**: "beginning skin incision", "placing central line"
3. **Vitals**: "heart rate 72", "blood pressure 120/80", "SpO2 98%"
4. **Phase transitions**: "patient under general anesthesia", "closing now"
5. **Device actions**: "bovie on", "suction please", "clamp applied"
6. **Alerts**: "blood loss estimated 500ml", "allergic reaction"

## How This Fits in the Flow

```
[Phase 1] ✅ Audio Capture (7s chunks, 16kHz, mono)
    │
    ▼
[Phase 2] ✅ MedASR (ONNX INT8) → Raw Transcript
    │
    ▼
[Phase 3] ← YOU ARE HERE
    │
    │  Transcript string
    │      → RollingBuffer (deque, 3-min window, timestamped entries)
    │      → EventExtractor (regex patterns → structured events)
    │      → Combined context: recent text + extracted events
    │
    ▼
[Phase 4] MedGemma receives: rolling context + events → Structured JSON
```

## What Comes Next (Phase 4)

Phase 4 will take the rolling buffer text + extracted events and feed them as a prompt to MedGemma 4B (GGUF), which will output the full structured surgical state JSON.

---

## Files to Create

| File | Purpose |
|------|---------|
| `src/state/rolling_buffer.py` | Timestamped rolling transcript buffer (3-min window) |
| `src/state/event_extractor.py` | Rule-based medical event extraction (regex patterns) |
| `scripts/buffer_test.py` | Test script: simulate transcripts → show buffer + events |
| `tests/test_state.py` | Unit tests for rolling buffer and event extractor |

## Implementation Details

### rolling_buffer.py
- **Class**: `RollingBuffer`
  - `__init__(window_s=180)` — 3-minute default window
  - `add(text: str, timestamp: float = None)` — add new transcript, auto-timestamp
  - `get_text(max_tokens: int = None) -> str` — concatenated text within window
  - `get_entries() -> list[BufferEntry]` — all entries with timestamps
  - `get_events() -> list[dict]` — all extracted events from current window
  - `clear()` — reset buffer
  - `age_out()` — remove entries older than window
  - Properties: `entry_count`, `total_chars`, `window_s`, `oldest_timestamp`, `newest_timestamp`
- **BufferEntry**: `@dataclass` with `text: str`, `timestamp: float`, `events: list[dict]`
- **Thread safety**: Uses `threading.Lock` for concurrent access from ASR + API threads

### event_extractor.py
- **Class**: `EventExtractor`
  - `extract(text: str) -> list[MedicalEvent]` — extract all events from text
  - Configurable pattern sets loaded from a dict (easy to extend)
- **MedicalEvent**: `@dataclass` with `category`, `type`, `value`, `unit`, `raw_match`, `confidence`
- **Pattern categories**:
  - `medication`: dose + drug + route patterns
  - `vital_sign`: HR, BP, SpO2, temp, RR patterns
  - `procedure`: incision, suture, intubation patterns
  - `phase`: induction, maintenance, emergence, closing patterns
  - `device`: bovie, suction, clamp, tourniquet patterns
  - `alert`: blood loss, allergic reaction, complication patterns

---

## Sanity Check Criteria

| Check | Expected | Status |
|-------|----------|--------|
| RollingBuffer stores and retrieves entries | Correct text | ✅ |
| Entries older than 3 min are aged out | Auto-removed | ✅ |
| EventExtractor finds medications in text | "100mg propofol" → event | ✅ |
| EventExtractor finds vitals in text | "HR 72" → event | ✅ |
| EventExtractor finds procedures in text | "skin incision" → event | ✅ |
| Buffer + extractor work together | Events attached to entries | ✅ |
| Thread safety: concurrent add/read | No race conditions | ✅ |
| Unit tests all pass | pytest green | ✅ (67/67) |

---

## Completion Report

- **Files created**: `src/state/rolling_buffer.py`, `src/state/event_extractor.py`, `scripts/buffer_test.py`, `tests/test_state.py`
- **Commands executed**: `pytest tests/test_state.py -v` → 67/67 passed in 0.78s
- **Tests run**: 67 total — 20 buffer basics/retrieval/age-out/LLM-context, 31 event extraction across 6 categories, 8 general extractor, 4 integration, 4 threading
- **Artifacts**: No external downloads needed (pure Python regex logic)
- **Issues encountered**: None — all tests passed first run
- **Next**: Phase 4 (MedGemma State Engine — GGUF Q3_K_M via llama-cpp-python)
