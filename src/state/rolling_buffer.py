"""
Rolling transcript buffer for OR-Symphony.

Maintains a sliding window of timestamped ASR transcripts. Entries older
than the configured window (default 3 minutes) are automatically aged out
on each access.

The buffer is the bridge between MedASR (Phase 2) and MedGemma (Phase 4):
  - MedASR pushes transcript chunks via add()
  - MedGemma pulls context via get_text() / get_entries()
  - EventExtractor results are attached to each entry

Thread-safe for concurrent read/write from ASR and API threads.
"""

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class BufferEntry:
    """A single timestamped transcript entry in the rolling buffer."""

    text: str
    timestamp: float  # time.time() epoch seconds
    events: List[dict] = field(default_factory=list)

    @property
    def age_s(self) -> float:
        """Age of this entry in seconds."""
        return time.time() - self.timestamp

    def __repr__(self) -> str:
        age = self.age_s
        text_preview = self.text[:50] + "..." if len(self.text) > 50 else self.text
        return (
            f"BufferEntry(age={age:.1f}s, events={len(self.events)}, "
            f'text="{text_preview}")'
        )


class RollingBuffer:
    """Sliding-window transcript buffer with automatic age-out.

    Usage:
        buffer = RollingBuffer(window_s=180)  # 3-minute window
        buffer.add("patient is stable")
        buffer.add("heart rate 72")
        context = buffer.get_text()  # "patient is stable heart rate 72"
    """

    def __init__(self, window_s: float = 180.0):
        """Initialize the rolling buffer.

        Args:
            window_s: Window size in seconds. Entries older than this
                are removed on each access. Default 180s (3 minutes).

        Raises:
            ValueError: If window_s <= 0.
        """
        if window_s <= 0:
            raise ValueError(f"window_s must be positive, got {window_s}")

        self._window_s = window_s
        self._entries: List[BufferEntry] = []
        self._lock = threading.Lock()
        self._total_added = 0

        logger.info(f"RollingBuffer initialized: window={window_s}s")

    @property
    def window_s(self) -> float:
        """Window size in seconds."""
        return self._window_s

    @property
    def entry_count(self) -> int:
        """Number of entries currently in the buffer."""
        with self._lock:
            self._age_out()
            return len(self._entries)

    @property
    def total_chars(self) -> int:
        """Total character count of all entries in the buffer."""
        with self._lock:
            self._age_out()
            return sum(len(e.text) for e in self._entries)

    @property
    def oldest_timestamp(self) -> Optional[float]:
        """Timestamp of the oldest entry, or None if empty."""
        with self._lock:
            self._age_out()
            return self._entries[0].timestamp if self._entries else None

    @property
    def newest_timestamp(self) -> Optional[float]:
        """Timestamp of the newest entry, or None if empty."""
        with self._lock:
            self._age_out()
            return self._entries[-1].timestamp if self._entries else None

    @property
    def total_added(self) -> int:
        """Total number of entries ever added (including aged-out)."""
        return self._total_added

    def add(
        self,
        text: str,
        timestamp: Optional[float] = None,
        events: Optional[List[dict]] = None,
    ) -> BufferEntry:
        """Add a transcript entry to the buffer.

        Args:
            text: Transcript text to add.
            timestamp: Unix timestamp. Defaults to current time.
            events: List of extracted events for this entry.

        Returns:
            The created BufferEntry.
        """
        if not text or not text.strip():
            logger.debug("Skipping empty transcript entry")
            return None

        text = text.strip()
        ts = timestamp if timestamp is not None else time.time()
        entry = BufferEntry(
            text=text,
            timestamp=ts,
            events=events or [],
        )

        with self._lock:
            self._entries.append(entry)
            self._total_added += 1
            self._age_out()

        logger.debug(
            f"Added entry #{self._total_added}: "
            f'"{text[:60]}..." ({len(text)} chars, {len(entry.events)} events)'
        )

        return entry

    def get_text(
        self,
        max_chars: Optional[int] = None,
        separator: str = " ",
    ) -> str:
        """Get concatenated text from all entries in the window.

        Args:
            max_chars: Maximum characters to return. Takes most recent
                entries first. None = no limit.
            separator: String to join entries with. Default single space.

        Returns:
            Combined transcript text, newest entries at the end.
        """
        with self._lock:
            self._age_out()

            if not self._entries:
                return ""

            texts = [e.text for e in self._entries]

            if max_chars is None:
                return separator.join(texts)

            # Build from newest to oldest, respecting char limit
            result_parts = []
            remaining = max_chars
            for text in reversed(texts):
                if remaining <= 0:
                    break
                if len(text) <= remaining:
                    result_parts.append(text)
                    remaining -= len(text) + len(separator)
                else:
                    # Truncate the oldest partial entry
                    result_parts.append(text[-remaining:])
                    remaining = 0

            result_parts.reverse()
            return separator.join(result_parts)

    def get_entries(self) -> List[BufferEntry]:
        """Get all entries currently in the window.

        Returns:
            List of BufferEntry objects, oldest first.
        """
        with self._lock:
            self._age_out()
            return list(self._entries)

    def get_events(self) -> List[dict]:
        """Get all extracted events from entries in the window.

        Returns:
            Flat list of all event dicts from all entries, oldest first.
        """
        with self._lock:
            self._age_out()
            events = []
            for entry in self._entries:
                events.extend(entry.events)
            return events

    def get_context_for_llm(
        self,
        max_chars: int = 3000,
        include_events: bool = True,
    ) -> dict:
        """Get structured context suitable for MedGemma prompt construction.

        Args:
            max_chars: Maximum characters for the transcript text.
            include_events: Whether to include extracted events.

        Returns:
            Dict with 'transcript', 'events', 'window_s', 'entry_count'.
        """
        with self._lock:
            self._age_out()

            texts = [e.text for e in self._entries]
            transcript = " ".join(texts)
            if len(transcript) > max_chars:
                transcript = transcript[-max_chars:]

            events = []
            if include_events:
                for entry in self._entries:
                    events.extend(entry.events)

            return {
                "transcript": transcript,
                "events": events,
                "window_s": self._window_s,
                "entry_count": len(self._entries),
                "oldest_age_s": round(self._entries[0].age_s, 1) if self._entries else 0,
                "newest_age_s": round(self._entries[-1].age_s, 1) if self._entries else 0,
            }

    def clear(self):
        """Remove all entries from the buffer."""
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
        logger.info(f"RollingBuffer cleared ({count} entries removed)")

    def _age_out(self):
        """Remove entries older than the window. Must hold self._lock."""
        if not self._entries:
            return

        cutoff = time.time() - self._window_s
        original_count = len(self._entries)

        # Entries are in chronological order — find first valid index
        first_valid = 0
        for i, entry in enumerate(self._entries):
            if entry.timestamp >= cutoff:
                first_valid = i
                break
        else:
            # All entries are too old
            first_valid = len(self._entries)

        if first_valid > 0:
            self._entries = self._entries[first_valid:]
            removed = original_count - len(self._entries)
            logger.debug(
                f"Aged out {removed} entries "
                f"(cutoff={cutoff:.0f}, remaining={len(self._entries)})"
            )

    def __len__(self) -> int:
        with self._lock:
            self._age_out()
            return len(self._entries)

    def __repr__(self) -> str:
        with self._lock:
            self._age_out()
            return (
                f"RollingBuffer(window={self._window_s}s, "
                f"entries={len(self._entries)}, "
                f"chars={sum(len(e.text) for e in self._entries)})"
            )
