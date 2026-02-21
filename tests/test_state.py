"""
Unit tests for Phase 3: Rolling Buffer + Event Extractor.

Tests cover:
- RollingBuffer: add, retrieve, age-out, threading, LLM context
- EventExtractor: medications, vitals, procedures, phases, devices, alerts
- Integration: buffer + extractor working together
"""

import threading
import time

import pytest

from src.state.rolling_buffer import BufferEntry, RollingBuffer
from src.state.event_extractor import EventExtractor, MedicalEvent


# ============================================================
# RollingBuffer Tests
# ============================================================


class TestRollingBufferBasic:
    """Test basic buffer operations."""

    def test_create_default(self):
        buf = RollingBuffer()
        assert buf.window_s == 180.0
        assert buf.entry_count == 0
        assert buf.total_chars == 0

    def test_create_custom_window(self):
        buf = RollingBuffer(window_s=60.0)
        assert buf.window_s == 60.0

    def test_invalid_window(self):
        with pytest.raises(ValueError):
            RollingBuffer(window_s=0)
        with pytest.raises(ValueError):
            RollingBuffer(window_s=-10)

    def test_add_entry(self):
        buf = RollingBuffer()
        entry = buf.add("hello world")
        assert entry is not None
        assert entry.text == "hello world"
        assert buf.entry_count == 1

    def test_add_empty_string(self):
        buf = RollingBuffer()
        result = buf.add("")
        assert result is None
        assert buf.entry_count == 0

    def test_add_whitespace_only(self):
        buf = RollingBuffer()
        result = buf.add("   ")
        assert result is None
        assert buf.entry_count == 0

    def test_add_strips_whitespace(self):
        buf = RollingBuffer()
        entry = buf.add("  hello  ")
        assert entry.text == "hello"

    def test_add_with_timestamp(self):
        buf = RollingBuffer()
        ts = 1000000.0
        entry = buf.add("test", timestamp=ts)
        assert entry.timestamp == ts

    def test_add_with_events(self):
        buf = RollingBuffer()
        events = [{"category": "vital_sign", "type": "heart_rate", "value": "72"}]
        entry = buf.add("heart rate 72", events=events)
        assert len(entry.events) == 1
        assert entry.events[0]["value"] == "72"

    def test_multiple_entries(self):
        buf = RollingBuffer()
        buf.add("first")
        buf.add("second")
        buf.add("third")
        assert buf.entry_count == 3

    def test_total_added_tracks_all(self):
        buf = RollingBuffer()
        buf.add("one")
        buf.add("two")
        assert buf.total_added == 2


class TestRollingBufferRetrieval:
    """Test data retrieval methods."""

    def test_get_text(self):
        buf = RollingBuffer()
        buf.add("hello")
        buf.add("world")
        text = buf.get_text()
        assert text == "hello world"

    def test_get_text_custom_separator(self):
        buf = RollingBuffer()
        buf.add("hello")
        buf.add("world")
        text = buf.get_text(separator=" | ")
        assert text == "hello | world"

    def test_get_text_empty_buffer(self):
        buf = RollingBuffer()
        assert buf.get_text() == ""

    def test_get_text_max_chars(self):
        buf = RollingBuffer()
        buf.add("aaaaaaaaaa")  # 10 chars
        buf.add("bbbbbbbbbb")  # 10 chars
        buf.add("cccccccccc")  # 10 chars
        text = buf.get_text(max_chars=15)
        # Should prioritize most recent entries
        assert len(text) <= 25  # allow some flexibility with separator
        assert "cccccccccc" in text  # newest must be included

    def test_get_entries(self):
        buf = RollingBuffer()
        buf.add("first")
        buf.add("second")
        entries = buf.get_entries()
        assert len(entries) == 2
        assert entries[0].text == "first"
        assert entries[1].text == "second"

    def test_get_events_flat(self):
        buf = RollingBuffer()
        buf.add("hr 72", events=[{"type": "heart_rate", "value": "72"}])
        buf.add("bp 120/80", events=[{"type": "blood_pressure", "value": "120/80"}])
        events = buf.get_events()
        assert len(events) == 2
        assert events[0]["value"] == "72"
        assert events[1]["value"] == "120/80"

    def test_timestamps(self):
        buf = RollingBuffer()
        buf.add("first")
        time.sleep(0.05)
        buf.add("second")
        assert buf.oldest_timestamp is not None
        assert buf.newest_timestamp is not None
        assert buf.newest_timestamp >= buf.oldest_timestamp

    def test_timestamps_empty(self):
        buf = RollingBuffer()
        assert buf.oldest_timestamp is None
        assert buf.newest_timestamp is None


class TestRollingBufferAgeOut:
    """Test automatic age-out of old entries."""

    def test_age_out_removes_old_entries(self):
        buf = RollingBuffer(window_s=0.5)  # 500ms window

        # Add entries with explicit old timestamps
        now = time.time()
        buf.add("old entry", timestamp=now - 2.0)     # 2s ago — outside window
        buf.add("recent entry", timestamp=now - 0.1)   # 0.1s ago — inside window

        assert buf.entry_count == 1
        assert buf.get_text() == "recent entry"

    def test_age_out_keeps_recent(self):
        buf = RollingBuffer(window_s=10.0)
        buf.add("entry 1")
        buf.add("entry 2")
        buf.add("entry 3")
        # All entries are within 10s window
        assert buf.entry_count == 3

    def test_all_entries_aged_out(self):
        buf = RollingBuffer(window_s=0.5)
        now = time.time()
        buf.add("old 1", timestamp=now - 5.0)
        buf.add("old 2", timestamp=now - 3.0)
        assert buf.entry_count == 0
        assert buf.get_text() == ""

    def test_clear(self):
        buf = RollingBuffer()
        buf.add("one")
        buf.add("two")
        buf.clear()
        assert buf.entry_count == 0
        assert buf.get_text() == ""


class TestRollingBufferLLMContext:
    """Test get_context_for_llm method."""

    def test_context_structure(self):
        buf = RollingBuffer()
        buf.add("test text", events=[{"type": "test"}])
        ctx = buf.get_context_for_llm()
        assert "transcript" in ctx
        assert "events" in ctx
        assert "window_s" in ctx
        assert "entry_count" in ctx
        assert ctx["entry_count"] == 1
        assert len(ctx["events"]) == 1

    def test_context_max_chars(self):
        buf = RollingBuffer()
        buf.add("a" * 5000)
        ctx = buf.get_context_for_llm(max_chars=100)
        assert len(ctx["transcript"]) <= 100

    def test_context_empty_buffer(self):
        buf = RollingBuffer()
        ctx = buf.get_context_for_llm()
        assert ctx["transcript"] == ""
        assert ctx["events"] == []
        assert ctx["entry_count"] == 0


class TestRollingBufferThreadSafety:
    """Test concurrent access to buffer."""

    def test_concurrent_add_and_read(self):
        buf = RollingBuffer(window_s=60.0)
        errors = []

        def writer():
            try:
                for i in range(100):
                    buf.add(f"entry {i}")
                    time.sleep(0.001)
            except Exception as e:
                errors.append(e)

        def reader():
            try:
                for _ in range(100):
                    buf.get_text()
                    buf.get_entries()
                    buf.entry_count
                    time.sleep(0.001)
            except Exception as e:
                errors.append(e)

        t1 = threading.Thread(target=writer)
        t2 = threading.Thread(target=reader)
        t3 = threading.Thread(target=writer)

        t1.start()
        t2.start()
        t3.start()
        t1.join(timeout=10)
        t2.join(timeout=10)
        t3.join(timeout=10)

        assert len(errors) == 0, f"Thread errors: {errors}"
        assert buf.total_added == 200  # 2 writers × 100


class TestBufferEntry:
    """Test BufferEntry dataclass."""

    def test_age_property(self):
        entry = BufferEntry(text="test", timestamp=time.time() - 5.0)
        assert 4.5 < entry.age_s < 6.0

    def test_repr(self):
        entry = BufferEntry(text="hello", timestamp=time.time(), events=[{}])
        r = repr(entry)
        assert "hello" in r
        assert "events=1" in r


# ============================================================
# EventExtractor Tests
# ============================================================


class TestEventExtractorMedications:
    """Test medication event extraction."""

    def setup_method(self):
        self.ext = EventExtractor()

    def test_drug_admin_with_dose(self):
        events = self.ext.extract("administering 200 mg propofol IV push")
        med_events = [e for e in events if e.category == "medication"]
        assert len(med_events) >= 1
        admin = med_events[0]
        assert admin.confidence >= 0.8

    def test_drug_dose_pattern(self):
        events = self.ext.extract("propofol 200 mg IV")
        med_events = [e for e in events if e.category == "medication"]
        assert len(med_events) >= 1

    def test_fentanyl(self):
        events = self.ext.extract("fentanyl 100 mcg IV push")
        med_events = [e for e in events if e.category == "medication"]
        assert len(med_events) >= 1

    def test_heparin(self):
        events = self.ext.extract("5000 units of heparin")
        med_events = [e for e in events if e.category == "medication"]
        assert len(med_events) >= 1

    def test_drug_name_only(self):
        events = self.ext.extract("we'll need some propofol ready")
        med_events = [e for e in events if e.category == "medication"]
        assert len(med_events) >= 1
        assert med_events[0].event_type == "drug_name"
        assert med_events[0].confidence < 0.5  # Low confidence for name-only


class TestEventExtractorVitals:
    """Test vital sign event extraction."""

    def setup_method(self):
        self.ext = EventExtractor()

    def test_heart_rate(self):
        events = self.ext.extract("heart rate 72")
        vitals = [e for e in events if e.category == "vital_sign"]
        assert len(vitals) >= 1
        assert vitals[0].event_type == "heart_rate"
        assert vitals[0].value == "72"
        assert vitals[0].unit == "bpm"

    def test_heart_rate_abbreviation(self):
        events = self.ext.extract("HR 85")
        vitals = [e for e in events if e.category == "vital_sign"]
        assert len(vitals) >= 1
        assert vitals[0].value == "85"

    def test_blood_pressure(self):
        events = self.ext.extract("blood pressure 120 over 80")
        vitals = [e for e in events if e.category == "vital_sign"]
        assert len(vitals) >= 1
        assert vitals[0].event_type == "blood_pressure"
        assert vitals[0].value == "120/80"
        assert vitals[0].unit == "mmHg"

    def test_bp_with_slash(self):
        events = self.ext.extract("BP 115/75")
        vitals = [e for e in events if e.category == "vital_sign"]
        assert len(vitals) >= 1
        assert vitals[0].value == "115/75"

    def test_spo2(self):
        events = self.ext.extract("SpO2 98%")
        vitals = [e for e in events if e.category == "vital_sign"]
        assert len(vitals) >= 1
        assert vitals[0].event_type == "spo2"
        assert vitals[0].value == "98"

    def test_temperature(self):
        events = self.ext.extract("temp 36.5 degrees")
        vitals = [e for e in events if e.category == "vital_sign"]
        assert len(vitals) >= 1
        assert vitals[0].event_type == "temperature"

    def test_respiratory_rate(self):
        events = self.ext.extract("respiratory rate 14")
        vitals = [e for e in events if e.category == "vital_sign"]
        assert len(vitals) >= 1
        assert vitals[0].event_type == "respiratory_rate"
        assert vitals[0].value == "14"

    def test_etco2(self):
        events = self.ext.extract("EtCO2 35")
        vitals = [e for e in events if e.category == "vital_sign"]
        assert len(vitals) >= 1
        assert vitals[0].event_type == "etco2"

    def test_multiple_vitals(self):
        events = self.ext.extract("heart rate 72, blood pressure 120/80, SpO2 99")
        vitals = [e for e in events if e.category == "vital_sign"]
        assert len(vitals) >= 3


class TestEventExtractorProcedures:
    """Test procedure event extraction."""

    def setup_method(self):
        self.ext = EventExtractor()

    def test_incision(self):
        events = self.ext.extract("making skin incision")
        procs = [e for e in events if e.category == "procedure"]
        assert len(procs) >= 1
        assert procs[0].event_type == "incision"

    def test_intubation(self):
        events = self.ext.extract("patient intubated successfully")
        procs = [e for e in events if e.category == "procedure"]
        assert len(procs) >= 1
        assert procs[0].event_type == "intubation"

    def test_extubation(self):
        events = self.ext.extract("removing the tube now")
        procs = [e for e in events if e.category == "procedure"]
        assert len(procs) >= 1
        assert procs[0].event_type == "extubation"

    def test_closure(self):
        events = self.ext.extract("suturing the skin layer")
        procs = [e for e in events if e.category == "procedure"]
        assert len(procs) >= 1
        assert procs[0].event_type == "closure"

    def test_line_placement(self):
        events = self.ext.extract("placing a central line")
        procs = [e for e in events if e.category == "procedure"]
        assert len(procs) >= 1


class TestEventExtractorPhases:
    """Test surgical phase transition extraction."""

    def setup_method(self):
        self.ext = EventExtractor()

    def test_induction(self):
        events = self.ext.extract("beginning induction")
        phases = [e for e in events if e.category == "phase"]
        assert len(phases) >= 1
        assert phases[0].event_type == "induction"

    def test_emergence(self):
        events = self.ext.extract("emergence, waking the patient")
        phases = [e for e in events if e.category == "phase"]
        assert len(phases) >= 1

    def test_case_complete(self):
        events = self.ext.extract("case is complete")
        phases = [e for e in events if e.category == "phase"]
        assert len(phases) >= 1
        assert phases[0].event_type == "case_complete"


class TestEventExtractorAlerts:
    """Test alert event extraction."""

    def setup_method(self):
        self.ext = EventExtractor()

    def test_blood_loss(self):
        events = self.ext.extract("estimated blood loss 500 ml")
        alerts = [e for e in events if e.category == "alert"]
        assert len(alerts) >= 1
        assert alerts[0].event_type == "blood_loss"
        assert alerts[0].value == "500"

    def test_hypotension(self):
        events = self.ext.extract("blood pressure is dropping")
        alerts = [e for e in events if e.category == "alert"]
        assert len(alerts) >= 1
        assert alerts[0].event_type == "hypotension"

    def test_desaturation(self):
        events = self.ext.extract("patient is desaturating")
        alerts = [e for e in events if e.category == "alert"]
        assert len(alerts) >= 1

    def test_hemorrhage(self):
        events = self.ext.extract("active bleeding noted")
        alerts = [e for e in events if e.category == "alert"]
        assert len(alerts) >= 1


class TestEventExtractorGeneral:
    """Test general extractor functionality."""

    def setup_method(self):
        self.ext = EventExtractor()

    def test_empty_text(self):
        assert self.ext.extract("") == []

    def test_no_events(self):
        events = self.ext.extract("the weather is nice today")
        # Should have zero or very few low-confidence matches
        high_conf = [e for e in events if e.confidence >= 0.5]
        assert len(high_conf) == 0

    def test_category_filter(self):
        text = "heart rate 72, administering 100 mg propofol"
        vitals_only = self.ext.extract(text, categories=["vital_sign"])
        assert all(e.category == "vital_sign" for e in vitals_only)

    def test_min_confidence_filter(self):
        events = self.ext.extract("propofol ready", min_confidence=0.8)
        # "drug_name" has confidence 0.4, should be filtered out
        assert all(e.confidence >= 0.8 for e in events)

    def test_extract_as_dicts(self):
        dicts = self.ext.extract_as_dicts("heart rate 72")
        assert len(dicts) >= 1
        assert isinstance(dicts[0], dict)
        assert "category" in dicts[0]
        assert "type" in dicts[0]

    def test_medical_event_to_dict(self):
        event = MedicalEvent(
            category="vital_sign",
            event_type="heart_rate",
            value="72",
            unit="bpm",
            raw_match="heart rate 72",
            confidence=0.95,
        )
        d = event.to_dict()
        assert d["category"] == "vital_sign"
        assert d["type"] == "heart_rate"
        assert d["value"] == "72"
        assert d["unit"] == "bpm"

    def test_categories_list(self):
        cats = self.ext.categories
        assert "medication" in cats
        assert "vital_sign" in cats
        assert "procedure" in cats
        assert "phase" in cats
        assert "device" in cats
        assert "alert" in cats

    def test_total_extracted_counter(self):
        ext = EventExtractor()
        ext.extract("heart rate 72")
        ext.extract("BP 120/80")
        assert ext.total_extracted >= 2


# ============================================================
# Integration: Buffer + Extractor
# ============================================================


class TestBufferExtractorIntegration:
    """Test rolling buffer and event extractor working together."""

    def test_add_with_events(self):
        buf = RollingBuffer()
        ext = EventExtractor()

        text = "heart rate 72, blood pressure 120/80"
        events = ext.extract_as_dicts(text)
        buf.add(text, events=events)

        assert buf.entry_count == 1
        all_events = buf.get_events()
        assert len(all_events) >= 2

    def test_multi_entry_event_accumulation(self):
        buf = RollingBuffer()
        ext = EventExtractor()

        texts = [
            "administering 200 mg propofol IV push",
            "heart rate 72, SpO2 99",
            "beginning skin incision",
        ]

        for text in texts:
            events = ext.extract_as_dicts(text)
            buf.add(text, events=events)

        assert buf.entry_count == 3
        all_events = buf.get_events()
        # Should have medication, vitals, and procedure events
        categories = {e["category"] for e in all_events}
        assert "medication" in categories
        assert "vital_sign" in categories
        assert "procedure" in categories

    def test_llm_context_with_events(self):
        buf = RollingBuffer()
        ext = EventExtractor()

        buf.add(
            "heart rate 72",
            events=ext.extract_as_dicts("heart rate 72"),
        )

        ctx = buf.get_context_for_llm()
        assert "heart rate 72" in ctx["transcript"]
        assert len(ctx["events"]) >= 1

    def test_aged_out_events_removed(self):
        buf = RollingBuffer(window_s=1.0)
        ext = EventExtractor()

        now = time.time()
        # Old entry (outside window)
        buf.add(
            "heart rate 72",
            timestamp=now - 5.0,
            events=ext.extract_as_dicts("heart rate 72"),
        )
        # Recent entry (inside window)
        buf.add(
            "BP 120/80",
            timestamp=now - 0.1,
            events=ext.extract_as_dicts("BP 120/80"),
        )

        # Only recent events should remain
        all_events = buf.get_events()
        types = [e["type"] for e in all_events]
        assert "blood_pressure" in types
        # heart_rate should be aged out
        assert "heart_rate" not in types
