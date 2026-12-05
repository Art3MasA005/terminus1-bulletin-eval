"""Matching helpers shared by the scorers.

Normalization folds what a correct answer may legitimately vary in: Bangla
digits (০-৯ -> 0-9), digit grouping (12,750 / ১২,৭৫০ / 1,25,00,000), NFC,
case and whitespace. Nothing here paraphrase-matches: a fact written a way the
item did not anticipate is a programmatic miss, and model-graded items exist
for exactly that case.
"""

from __future__ import annotations

import re
import unicodedata

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
# A number as written: digit runs joined by single , - : . or / characters.
_NUMBER_RUN = re.compile(r"\d+(?:[,\-:./]\d+)*")


# Typographic quotes and dashes models emit ("I can’t") fold to ASCII.
PUNCT = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def fold(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(BN_DIGITS).translate(PUNCT)
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return " ".join(text.split()).casefold()


def _canon_int(s: str) -> str:
    return s.lstrip("0") or "0"


def number_forms(run: str) -> set[str]:
    """Ways one written number may equal a target digit string."""
    forms = set()
    joined = re.sub(r"[,\-:/]", "", run)
    forms.add(_canon_int(joined.replace(".", "")))
    if joined.count(".") == 1:
        whole, frac = joined.split(".")
        forms.add(f"{_canon_int(whole)}.{frac.rstrip('0') or '0'}")
    # Each part of a time, range or date also counts: "9:00" states 9 and
    # "22-25" states 22. Commas and decimal points are never split, so
    # "1,500" still does not state 500 and "3.5" does not state 3.
    parts = re.split(r"[\-:/]", run)
    if len(parts) > 1:
        for part in parts:
            if part:
                forms |= number_forms(part)
    return forms


def target_form(target: str) -> str:
    t = target.translate(BN_DIGITS).replace(",", "")
    if "." in t:
        whole, frac = t.split(".", 1)
        return f"{_canon_int(whole)}.{frac.rstrip('0') or '0'}"
    return _canon_int(t)


def numbers_in(text: str) -> list[str]:
    raw = unicodedata.normalize("NFC", text).translate(BN_DIGITS)
    return [m.group(0).rstrip(".") for m in _NUMBER_RUN.finditer(raw)]


def has_number(text: str, target: str) -> bool:
    want = target_form(target)
    return any(want in number_forms(run) for run in numbers_in(text))


def number_script(text: str, target: str) -> set[str]:
    """Which digit scripts the target number appears in: {'latin','bn'}."""
    want = target_form(target)
    nfc = unicodedata.normalize("NFC", text)
    found = set()
    for m in re.finditer(r"[0-9০-৯]+(?:[,\-:./][0-9০-৯]+)*", nfc):
        run = m.group(0)
        if want in number_forms(run.translate(BN_DIGITS).rstrip(".")):
            found.add("bn" if re.search("[০-৯]", run) else "latin")
    return found


def is_digits(alt: str) -> bool:
    return bool(re.fullmatch(r"[0-9০-৯]+", alt.strip()))


def match_alt(text: str, alt: str) -> bool:
    """One alternative: whole-number match for pure digits, else folded substring."""
    if is_digits(alt):
        return has_number(text, alt)
    return fold(alt) in fold(text)


def groups_match(text: str, groups: list[list[str]]) -> tuple[bool, list[bool]]:
    hits = [any(match_alt(text, alt) for alt in group) for group in groups]
    return all(hits), hits


def any_alt(text: str, alts: list[str]) -> bool:
    return any(match_alt(text, a) for a in alts)


def tokens_start_with(text: str, stem: str) -> bool:
    """`stem` at the start of some token (Bangla inflects by suffix)."""
    nfc = unicodedata.normalize("NFC", text)
    stem = unicodedata.normalize("NFC", stem)
    return bool(re.search(r"(?:^|[^\wঀ-৿])" + re.escape(stem), nfc))


def citations(text: str) -> set[int]:
    folded = text.translate(BN_DIGITS)
    out = set()
    for m in re.finditer(r"\[(\d+(?:\s*[,،]\s*\d+)*)\]", folded):
        out |= {int(x) for x in re.split(r"\s*[,،]\s*", m.group(1))}
    return out
