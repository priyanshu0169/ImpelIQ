"""
Remove personal data from conversation history before it is stored.

The customer still sees what they typed; only the copy that outlives the turn
(the stored history, which is also replayed to the model later) is reduced.
Detected: email addresses, payment card numbers (Luhn-checked) and phone numbers.
URLs are left alone - a URL often contains digits that look like a phone number.
"""

from __future__ import annotations

import re

PLACEHOLDER = "[removed]"
_URL = re.compile(r"https?://\S+", re.IGNORECASE)
_EMAIL = re.compile(r"[^\s<>@]+@[^\s<>@]+\.[a-z]{2,}", re.IGNORECASE)
_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_PHONE = re.compile(r"\+\d[\d\s-]{7,15}\d|\b0\d[\d\s-]{7,11}\d\b")


def _passes_luhn(digits: str) -> bool:
    """The checksum every real card number satisfies (filters out order numbers etc.)."""
    total, double = 0, False
    for character in reversed(digits):
        value = int(character)
        if double:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
        double = not double
    return total % 10 == 0


def _redact_span(text: str, removed: set[str]) -> str:
    def email(match: re.Match) -> str:
        removed.add("email")
        return PLACEHOLDER

    def card(match: re.Match) -> str:
        if _passes_luhn(re.sub(r"[ -]", "", match.group(0))):
            removed.add("payment card")
            return PLACEHOLDER
        return match.group(0)

    def phone(match: re.Match) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if 10 <= len(digits) <= 15:
            removed.add("phone number")
            return PLACEHOLDER
        return match.group(0)

    text = _EMAIL.sub(email, text)
    text = _CARD.sub(card, text)
    return _PHONE.sub(phone, text)


def redact_personal_data(text: str) -> tuple[str, list[str]]:
    """Return the redacted text and the kinds of data that were removed."""
    removed: set[str] = set()
    parts: list[str] = []
    cursor = 0
    for match in _URL.finditer(text):
        parts.append(_redact_span(text[cursor : match.start()], removed))
        parts.append(match.group(0))
        cursor = match.end()
    parts.append(_redact_span(text[cursor:], removed))
    return "".join(parts), sorted(removed)
