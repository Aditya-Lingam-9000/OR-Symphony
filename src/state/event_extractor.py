"""
Rule-based medical event extractor for OR-Symphony.

Extracts structured events from transcript text using regex patterns.
This provides a fast-path for obvious events while MedGemma (Phase 4)
handles nuanced interpretation.

Event categories:
  - medication:  drug names, doses, routes ("100mg propofol IV push")
  - vital_sign:  HR, BP, SpO2, temp, RR ("heart rate 72", "BP 120/80")
  - procedure:   incisions, intubation, sutures ("beginning skin incision")
  - phase:       surgical phase transitions ("induction", "closing")
  - device:      equipment actions ("bovie on", "suction")
  - alert:       blood loss, complications ("EBL 500ml", "allergic reaction")

All patterns are case-insensitive. Confidence is set based on how
specific the match is (exact drug name = high, generic pattern = medium).
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class MedicalEvent:
    """A single extracted medical event."""

    category: str       # medication, vital_sign, procedure, phase, device, alert
    event_type: str     # specific type within category (e.g., "drug_admin", "heart_rate")
    value: Optional[str] = None   # extracted value ("72", "120/80", "propofol")
    unit: Optional[str] = None    # unit if applicable ("mg", "bpm", "mmHg")
    detail: Optional[str] = None  # additional detail ("IV push", "left arm")
    raw_match: str = ""           # original matched text
    confidence: float = 0.8       # 0.0–1.0

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dict."""
        d = {
            "category": self.category,
            "type": self.event_type,
            "raw_match": self.raw_match,
            "confidence": self.confidence,
        }
        if self.value is not None:
            d["value"] = self.value
        if self.unit is not None:
            d["unit"] = self.unit
        if self.detail is not None:
            d["detail"] = self.detail
        return d

    def __repr__(self) -> str:
        parts = [f"{self.category}:{self.event_type}"]
        if self.value:
            parts.append(f"={self.value}")
        if self.unit:
            parts.append(self.unit)
        return f"MedicalEvent({' '.join(parts)}, conf={self.confidence})"


# ============================================================
# Pattern Definitions
# ============================================================

# Common drug names in surgical settings
_DRUGS = (
    r"propofol|fentanyl|midazolam|versed|ketamine|rocuronium|"
    r"succinylcholine|vecuronium|atracurium|neostigmine|glycopyrrolate|"
    r"ondansetron|zofran|dexamethasone|decadron|ketorolac|toradol|"
    r"morphine|hydromorphone|dilaudid|acetaminophen|tylenol|"
    r"heparin|protamine|epinephrine|norepinephrine|levophed|"
    r"phenylephrine|neosynephrine|vasopressin|ephedrine|atropine|"
    r"lidocaine|bupivacaine|ropivacaine|marcaine|"
    r"cefazolin|ancef|vancomycin|gentamicin|metronidazole|flagyl|"
    r"sugammadex|bridion|sevoflurane|desflurane|isoflurane|"
    r"remifentanil|sufentanil|cisatracurium|"
    r"labetalol|esmolol|nitroglycerin|nitroprusside|"
    r"mannitol|furosemide|lasix|dexmedetomidine|precedex|"
    r"tranexamic acid|txa|aminocaproic acid|amicar|"
    r"oxytocin|pitocin|methergine|carboprost|hemabate|"
    r"insulin|dextrose|calcium gluconate|calcium chloride|"
    r"magnesium sulfate|potassium chloride|sodium bicarbonate|"
    r"albumin|crystalloid|colloid|normal saline|lactated ringers"
)

# Routes of administration
_ROUTES = (
    r"IV\s*push|IV\s*drip|IV|intravenous|"
    r"IM|intramuscular|"
    r"subcut(?:aneous)?|sub\s*q|SQ|"
    r"PO|oral(?:ly)?|"
    r"sublingual|"
    r"topical(?:ly)?|"
    r"nebulized|inhaled|"
    r"epidural|intrathecal|spinal|"
    r"intraosseous|IO|"
    r"per\s*rectum|PR|"
    r"bolus|infusion|drip|push|"
    r"local(?:ly)?"
)


def _build_patterns() -> Dict[str, List[Tuple[re.Pattern, str, float]]]:
    """Build all regex patterns organized by category.

    Returns:
        Dict mapping category → list of (compiled_pattern, event_type, confidence).
    """
    patterns = {}

    # ── Medications ─────────────────────────────────────────
    patterns["medication"] = [
        # "administer/give/push 100 mg propofol IV push"
        (
            re.compile(
                rf"(?:administer(?:ing)?|giv(?:e|ing)|push(?:ing)?|inject(?:ing)?|bolus(?:ing)?|start(?:ing)?|hang(?:ing)?|running)\s+"
                rf"(\d+(?:\.\d+)?)\s*"
                rf"(mg|mcg|micrograms?|grams?|g|units?|ml|milliliters?|cc|meq)\s+"
                rf"(?:of\s+)?({_DRUGS})"
                rf"(?:\s+({_ROUTES}))?",
                re.IGNORECASE,
            ),
            "drug_admin",
            0.95,
        ),
        # "propofol 100 mg IV push"
        (
            re.compile(
                rf"({_DRUGS})\s+"
                rf"(\d+(?:\.\d+)?)\s*"
                rf"(mg|mcg|micrograms?|grams?|g|units?|ml|milliliters?|cc|meq)"
                rf"(?:\s+({_ROUTES}))?",
                re.IGNORECASE,
            ),
            "drug_dose",
            0.90,
        ),
        # "100 mg of propofol" (without verb)
        (
            re.compile(
                rf"(\d+(?:\.\d+)?)\s*"
                rf"(mg|mcg|micrograms?|grams?|g|units?|ml|milliliters?|cc|meq)\s+"
                rf"(?:of\s+)?({_DRUGS})",
                re.IGNORECASE,
            ),
            "drug_mention",
            0.80,
        ),
        # Just drug name mentioned (lower confidence)
        (
            re.compile(
                rf"\b({_DRUGS})\b",
                re.IGNORECASE,
            ),
            "drug_name",
            0.40,
        ),
    ]

    # ── Vital Signs ─────────────────────────────────────────
    patterns["vital_sign"] = [
        # Heart rate: "HR 72", "heart rate 72", "heart rate is 72"
        (
            re.compile(
                r"(?:heart\s*rate|HR|pulse)\s*(?:is|at|of|=|:)?\s*(\d{2,3})\b",
                re.IGNORECASE,
            ),
            "heart_rate",
            0.95,
        ),
        # Blood pressure: "BP 120/80", "blood pressure 120 over 80"
        (
            re.compile(
                r"(?:blood\s*pressure|BP|B\.P\.)\s*(?:is|at|of|=|:)?\s*(\d{2,3})\s*(?:/|over)\s*(\d{2,3})",
                re.IGNORECASE,
            ),
            "blood_pressure",
            0.95,
        ),
        # SpO2: "SpO2 98%", "oxygen sat 98", "sats 98"
        (
            re.compile(
                r"(?:SpO2|sp\s*o\s*2|oxygen\s*sat(?:uration)?|O2\s*sat|sats?)\s*(?:is|at|of|=|:)?\s*(\d{2,3})\s*%?",
                re.IGNORECASE,
            ),
            "spo2",
            0.95,
        ),
        # Temperature: "temp 36.5", "temperature 98.6"
        (
            re.compile(
                r"(?:temp(?:erature)?)\s*(?:is|at|of|=|:)?\s*(\d{2,3}(?:\.\d)?)\s*(?:degrees?|°|C|F)?",
                re.IGNORECASE,
            ),
            "temperature",
            0.90,
        ),
        # Respiratory rate: "RR 14", "respiratory rate 14"
        (
            re.compile(
                r"(?:respiratory\s*rate|resp(?:iratory)?\s*rate|RR)\s*(?:is|at|of|=|:)?\s*(\d{1,2})\b",
                re.IGNORECASE,
            ),
            "respiratory_rate",
            0.90,
        ),
        # EtCO2: "end tidal CO2 35", "EtCO2 35"
        (
            re.compile(
                r"(?:end\s*tidal\s*(?:CO2|carbon\s*dioxide)|EtCO2|ETCO2|et\s*CO2)\s*(?:is|at|of|=|:)?\s*(\d{2,3})",
                re.IGNORECASE,
            ),
            "etco2",
            0.90,
        ),
    ]

    # ── Procedures ──────────────────────────────────────────
    patterns["procedure"] = [
        # Incision
        (
            re.compile(
                r"(?:begin(?:ning)?|mak(?:e|ing)|start(?:ing)?)\s+(?:the\s+)?(?:skin\s+)?incision",
                re.IGNORECASE,
            ),
            "incision",
            0.95,
        ),
        # Intubation
        (
            re.compile(
                r"(?:intubat(?:e|ed|ing|ion)|tube\s+(?:is\s+)?in|secured?\s+(?:the\s+)?(?:airway|tube|ett))",
                re.IGNORECASE,
            ),
            "intubation",
            0.90,
        ),
        # Extubation
        (
            re.compile(
                r"(?:extubat(?:e|ed|ing|ion)|pull(?:ing)?\s+(?:the\s+)?tube|remov(?:e|ing)\s+(?:the\s+)?(?:tube|ett))",
                re.IGNORECASE,
            ),
            "extubation",
            0.90,
        ),
        # Line placement
        (
            re.compile(
                r"(?:plac(?:e|ed|ing)|insert(?:ed|ing)?|establish(?:ed|ing)?)\s+(?:a\s+)?(?:central\s+line|art(?:erial)?\s+line|IV|peripheral\s+line|foley|catheter|NGT|OGT)",
                re.IGNORECASE,
            ),
            "line_placement",
            0.85,
        ),
        # Suturing / closing
        (
            re.compile(
                r"(?:sutur(?:e|ed|ing)|clos(?:e|ed|ing)|stitch(?:ed|ing)?)\s+(?:the\s+)?(?:skin|wound|fascia|incision|layer)",
                re.IGNORECASE,
            ),
            "closure",
            0.90,
        ),
        # Generic surgical action
        (
            re.compile(
                r"(?:dissect(?:ing|ion)?|cauteriz(?:e|ing)|ligat(?:e|ing|ion)|resect(?:ing|ion)?|excis(?:e|ing|ion)|anastomos(?:is|e|ing)|drain(?:ing|age)?)",
                re.IGNORECASE,
            ),
            "surgical_action",
            0.75,
        ),
    ]

    # ── Phase Transitions ───────────────────────────────────
    patterns["phase"] = [
        # Induction
        (
            re.compile(
                r"(?:begin(?:ning)?|start(?:ing)?|commenc(?:e|ing))\s+(?:the\s+)?induction|"
                r"induction\s+(?:phase|begin(?:s|ning)?|start(?:s|ed)?|commenc)|"
                r"patient\s+(?:is\s+)?(?:going\s+)?under\s+(?:general\s+)?anesthesia",
                re.IGNORECASE,
            ),
            "induction",
            0.90,
        ),
        # Maintenance
        (
            re.compile(
                r"(?:maintenance\s+phase|in\s+maintenance|stable\s+(?:on\s+)?anesthesia|surgery\s+(?:is\s+)?(?:in\s+)?progress)",
                re.IGNORECASE,
            ),
            "maintenance",
            0.80,
        ),
        # Emergence / waking
        (
            re.compile(
                r"(?:emergence|emerg(?:ing|ence)|wak(?:e|ing)\s+(?:up|the\s+patient)|lighten(?:ing)?\s+(?:the\s+)?anesthesia|"
                r"turning\s+off\s+(?:the\s+)?(?:gas|agent|sevo(?:flurane)?|des(?:flurane)?))",
                re.IGNORECASE,
            ),
            "emergence",
            0.85,
        ),
        # Closing
        (
            re.compile(
                r"(?:begin(?:ning)?|start(?:ing)?)\s+(?:to\s+)?clos(?:e|ing)|"
                r"closing\s+(?:now|phase|time)|ready\s+to\s+close",
                re.IGNORECASE,
            ),
            "closing",
            0.85,
        ),
        # Case complete
        (
            re.compile(
                r"(?:case\s+(?:is\s+)?(?:complete|done|finished|over)|"
                r"procedure\s+(?:is\s+)?(?:complete|done|finished)|"
                r"surgery\s+(?:is\s+)?(?:complete|done|finished))",
                re.IGNORECASE,
            ),
            "case_complete",
            0.90,
        ),
    ]

    # ── Device Actions ──────────────────────────────────────
    patterns["device"] = [
        # Bovie / electrocautery
        (
            re.compile(
                r"(?:bovie|cautery|electrocautery)\s+(?:on|off|ready|please|here)",
                re.IGNORECASE,
            ),
            "electrocautery",
            0.85,
        ),
        # Suction
        (
            re.compile(
                r"(?:suction|yankauer)\s*(?:on|off|please|here|ready)?|"
                r"(?:need|give\s+me|pass)\s+(?:the\s+)?suction",
                re.IGNORECASE,
            ),
            "suction",
            0.80,
        ),
        # Clamps
        (
            re.compile(
                r"(?:clamp|hemostat|kelly|kocher)\s+(?:on|off|applied|please|here|that)|"
                r"(?:apply(?:ing)?|remov(?:e|ing))\s+(?:the\s+)?clamp",
                re.IGNORECASE,
            ),
            "clamp",
            0.80,
        ),
        # Tourniquet
        (
            re.compile(
                r"tourniquet\s+(?:up|down|on|off|inflat(?:e|ed)|deflat(?:e|ed))",
                re.IGNORECASE,
            ),
            "tourniquet",
            0.85,
        ),
        # Ventilator settings
        (
            re.compile(
                r"(?:tidal\s+volume|TV)\s*(?:is|at|to|=|:)?\s*(\d{2,4})|"
                r"(?:PEEP)\s*(?:is|at|to|=|:)?\s*(\d{1,2})|"
                r"(?:FiO2|fraction\s+of\s+inspired\s+oxygen)\s*(?:is|at|to|=|:)?\s*(\d{2,3})\s*%?",
                re.IGNORECASE,
            ),
            "ventilator",
            0.85,
        ),
    ]

    # ── Alerts ──────────────────────────────────────────────
    patterns["alert"] = [
        # Blood loss
        (
            re.compile(
                r"(?:estimated\s+blood\s+loss|EBL|blood\s+loss)\s*(?:is|at|of|=|:)?\s*(\d+)\s*(?:ml|cc|milliliters?)?",
                re.IGNORECASE,
            ),
            "blood_loss",
            0.90,
        ),
        # Allergic reaction
        (
            re.compile(
                r"(?:allerg(?:ic|y)|anaphyla(?:xis|ctic)|reaction)",
                re.IGNORECASE,
            ),
            "allergic_reaction",
            0.85,
        ),
        # Hypotension
        (
            re.compile(
                r"(?:hypotens(?:ion|ive)|pressure\s+(?:is\s+)?(?:dropping|low|falling)|BP\s+(?:is\s+)?(?:dropping|low|falling))",
                re.IGNORECASE,
            ),
            "hypotension",
            0.85,
        ),
        # Bradycardia / Tachycardia
        (
            re.compile(
                r"(?:bradycardi(?:a|c)|tachycardi(?:a|c)|heart\s+rate\s+(?:is\s+)?(?:dropping|rising|high|low))",
                re.IGNORECASE,
            ),
            "arrhythmia",
            0.85,
        ),
        # Desaturation
        (
            re.compile(
                r"(?:desat(?:urat(?:ing|ion))?|sats?\s+(?:are?\s+)?(?:dropping|falling|low)|oxygen\s+(?:is\s+)?(?:dropping|low))",
                re.IGNORECASE,
            ),
            "desaturation",
            0.85,
        ),
        # Hemorrhage
        (
            re.compile(
                r"(?:hemorrhag(?:e|ing)|bleed(?:ing)|active\s+bleed(?:er|ing)?|significant\s+blood\s+loss)",
                re.IGNORECASE,
            ),
            "hemorrhage",
            0.85,
        ),
        # Transfusion
        (
            re.compile(
                r"(?:transfus(?:e|ing|ion)|give\s+blood|hang(?:ing)?\s+(?:blood|PRBCs?|FFP|platelets|cryoprecipitate))",
                re.IGNORECASE,
            ),
            "transfusion",
            0.85,
        ),
    ]

    return patterns


class EventExtractor:
    """Rule-based medical event extractor.

    Usage:
        extractor = EventExtractor()
        events = extractor.extract("heart rate 72, administering 100mg propofol IV push")
        # → [MedicalEvent(vital_sign:heart_rate, value=72), MedicalEvent(medication:drug_admin, ...)]
    """

    def __init__(self):
        """Initialize the event extractor with default patterns."""
        self._patterns = _build_patterns()
        self._total_extracted = 0

        total_patterns = sum(len(v) for v in self._patterns.values())
        logger.info(
            f"EventExtractor initialized: {len(self._patterns)} categories, "
            f"{total_patterns} patterns"
        )

    @property
    def categories(self) -> List[str]:
        """Available event categories."""
        return list(self._patterns.keys())

    @property
    def total_extracted(self) -> int:
        """Total events extracted since initialization."""
        return self._total_extracted

    def extract(
        self,
        text: str,
        categories: Optional[List[str]] = None,
        min_confidence: float = 0.0,
    ) -> List[MedicalEvent]:
        """Extract medical events from text.

        Args:
            text: Transcript text to analyze.
            categories: Limit extraction to these categories.
                None = all categories.
            min_confidence: Minimum confidence threshold for events.
                Events below this are discarded.

        Returns:
            List of MedicalEvent objects found in the text.
        """
        if not text or not text.strip():
            return []

        events = []
        seen_spans = set()  # Track matched spans to avoid overlapping matches

        cats = categories or list(self._patterns.keys())

        for category in cats:
            if category not in self._patterns:
                logger.warning(f"Unknown category: {category}")
                continue

            for pattern, event_type, base_confidence in self._patterns[category]:
                for match in pattern.finditer(text):
                    # Skip if this span overlaps with an already-extracted higher-confidence match
                    span = (match.start(), match.end())
                    if any(self._spans_overlap(span, s) for s in seen_spans):
                        continue

                    event = self._match_to_event(
                        match, category, event_type, base_confidence
                    )

                    if event.confidence >= min_confidence:
                        events.append(event)
                        seen_spans.add(span)

        # Sort by position in text (match order)
        events.sort(key=lambda e: text.find(e.raw_match))

        self._total_extracted += len(events)

        if events:
            logger.debug(
                f"Extracted {len(events)} events from "
                f'"{text[:60]}..."'
            )

        return events

    def extract_as_dicts(
        self,
        text: str,
        categories: Optional[List[str]] = None,
        min_confidence: float = 0.0,
    ) -> List[dict]:
        """Extract events and return as JSON-serializable dicts.

        Same as extract() but returns list[dict] instead of list[MedicalEvent].
        """
        return [e.to_dict() for e in self.extract(text, categories, min_confidence)]

    @staticmethod
    def _spans_overlap(span1: Tuple[int, int], span2: Tuple[int, int]) -> bool:
        """Check if two text spans overlap."""
        return span1[0] < span2[1] and span2[0] < span1[1]

    @staticmethod
    def _match_to_event(
        match: re.Match,
        category: str,
        event_type: str,
        base_confidence: float,
    ) -> MedicalEvent:
        """Convert a regex match to a MedicalEvent."""
        groups = match.groups()

        event = MedicalEvent(
            category=category,
            event_type=event_type,
            raw_match=match.group(0).strip(),
            confidence=base_confidence,
        )

        # Extract structured values based on event type
        if category == "vital_sign":
            if event_type == "blood_pressure" and len(groups) >= 2:
                event.value = f"{groups[0]}/{groups[1]}"
                event.unit = "mmHg"
            elif groups and groups[0]:
                event.value = groups[0]
                if event_type == "heart_rate":
                    event.unit = "bpm"
                elif event_type == "spo2":
                    event.unit = "%"
                elif event_type == "temperature":
                    event.unit = "°"
                elif event_type == "respiratory_rate":
                    event.unit = "breaths/min"
                elif event_type == "etco2":
                    event.unit = "mmHg"

        elif category == "medication":
            if event_type == "drug_admin" and len(groups) >= 3:
                event.value = groups[2]  # drug name
                event.unit = f"{groups[0]} {groups[1]}"  # dose + unit
                if len(groups) >= 4 and groups[3]:
                    event.detail = groups[3]  # route
            elif event_type == "drug_dose" and len(groups) >= 3:
                event.value = groups[0]  # drug name
                event.unit = f"{groups[1]} {groups[2]}"  # dose + unit
                if len(groups) >= 4 and groups[3]:
                    event.detail = groups[3]  # route
            elif event_type == "drug_mention" and len(groups) >= 3:
                event.value = groups[2]  # drug name
                event.unit = f"{groups[0]} {groups[1]}"  # dose + unit
            elif event_type == "drug_name" and groups:
                event.value = groups[0]  # just drug name

        elif category == "alert":
            if event_type == "blood_loss" and groups and groups[0]:
                event.value = groups[0]
                event.unit = "ml"

        return event
