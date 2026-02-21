"""
Transcript post-processing for MedASR output.

MedASR outputs spoken punctuation as literal words:
  - "the patient is stable period"
  - "administer 100 milligrams comma IV push period"

This module converts them to real punctuation:
  - "The patient is stable."
  - "Administer 100 milligrams, IV push."

Also handles whitespace normalization and sentence capitalization.
"""

import re
from typing import Optional


# ── Spoken punctuation mappings ───────────────────────────────
# MedASR outputs these as literal words in the transcript
SPOKEN_PUNCT_MAP = {
    "period": ".",
    "comma": ",",
    "colon": ":",
    "semicolon": ";",
    "question mark": "?",
    "exclamation point": "!",
    "exclamation mark": "!",
    "hyphen": "-",
    "dash": " —",
    "open parenthesis": "(",
    "close parenthesis": ")",
    "open bracket": "[",
    "close bracket": "]",
    "new paragraph": "\n\n",
    "new line": "\n",
    "next line": "\n",
}

# Build regex pattern: match spoken punct words as whole words
# Sort by length (longest first) so "question mark" matches before "question"
_SORTED_KEYS = sorted(SPOKEN_PUNCT_MAP.keys(), key=len, reverse=True)
_PUNCT_PATTERN = re.compile(
    r"\s*\b(" + "|".join(re.escape(k) for k in _SORTED_KEYS) + r")\b\s*",
    re.IGNORECASE,
)


def convert_spoken_punctuation(text: str) -> str:
    """Convert spoken punctuation words to actual punctuation marks.

    Examples:
        "patient is stable period" → "patient is stable."
        "100 mg comma IV push period" → "100 mg, IV push."

    Args:
        text: Raw transcript from MedASR.

    Returns:
        Text with spoken punctuation converted to symbols.
    """
    if not text:
        return text

    def _replace(match):
        word = match.group(1).lower()
        punct = SPOKEN_PUNCT_MAP.get(word, match.group(0))

        # For punctuation that should attach to the previous word (.,;:?!)
        if punct in ".,:;?!":
            return punct + " "
        # For opening brackets/parens: space before, no space after
        elif punct in "([":
            return " " + punct
        # For closing brackets/parens: no space before, space after
        elif punct in ")]":
            return punct + " "
        # For newlines/paragraphs
        elif punct in ("\n", "\n\n"):
            return punct
        # For dashes
        else:
            return " " + punct + " "

    result = _PUNCT_PATTERN.sub(_replace, text)
    return result


def normalize_whitespace(text: str) -> str:
    """Collapse multiple spaces and strip leading/trailing whitespace.

    Args:
        text: Input text.

    Returns:
        Text with normalized whitespace.
    """
    if not text:
        return text

    # Collapse multiple spaces (but preserve newlines)
    text = re.sub(r"[^\S\n]+", " ", text)
    # Remove spaces around newlines
    text = re.sub(r" *\n *", "\n", text)
    # Remove space before punctuation
    text = re.sub(r"\s+([.,;:?!)\]])", r"\1", text)
    # Ensure space after punctuation (except before newlines)
    text = re.sub(r"([.,;:?!])([^\s\n)\]])", r"\1 \2", text)

    return text.strip()


def capitalize_sentences(text: str) -> str:
    """Capitalize the first letter of each sentence.

    Capitalizes after: start of string, periods, question marks,
    exclamation marks, and newlines.

    Args:
        text: Input text.

    Returns:
        Text with capitalized sentence starts.
    """
    if not text:
        return text

    # Capitalize first character
    if text[0].isalpha():
        text = text[0].upper() + text[1:]

    # Capitalize after sentence-ending punctuation + space
    text = re.sub(
        r"([.?!]\s+)([a-z])",
        lambda m: m.group(1) + m.group(2).upper(),
        text,
    )

    # Capitalize after newlines
    text = re.sub(
        r"(\n\s*)([a-z])",
        lambda m: m.group(1) + m.group(2).upper(),
        text,
    )

    return text


def clean_transcript(
    text: str,
    convert_punctuation: bool = True,
    capitalize: bool = True,
) -> str:
    """Master cleaning function: applies all post-processing steps.

    Pipeline:
        1. Convert spoken punctuation → real punctuation
        2. Normalize whitespace
        3. Capitalize sentences

    Args:
        text: Raw transcript from MedASR.
        convert_punctuation: Whether to convert spoken punctuation.
        capitalize: Whether to capitalize sentence starts.

    Returns:
        Cleaned, formatted transcript.
    """
    if not text:
        return ""

    if convert_punctuation:
        text = convert_spoken_punctuation(text)

    text = normalize_whitespace(text)

    if capitalize:
        text = capitalize_sentences(text)

    return text
