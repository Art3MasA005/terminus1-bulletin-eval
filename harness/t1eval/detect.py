"""Output diagnostics recorded on every generation, independent of scoring.

stop_class    normal | token_cap | repetition | error | empty
repetition    a degenerate loop: the tail repeats a unit 4+ times, or one
              8-word shingle recurs 5+ times
script        letter counts by script and the share of the expected one,
              used for language drift on every Bangla output of every suite
bn_issues     Unicode well-formedness problems in Bangla text
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

BN_RANGE = (0x0980, 0x09FF)
DEVA_RANGE = (0x0900, 0x097F)
HASANTA = "্"
BN_VOWEL_SIGNS = set("ািীুূৃৄেৈোৌৗ")


def script_of(ch: str) -> str:
    cp = ord(ch)
    if BN_RANGE[0] <= cp <= BN_RANGE[1]:
        return "bn"
    if DEVA_RANGE[0] <= cp <= DEVA_RANGE[1]:
        return "deva"
    if ch.isascii() and ch.isalpha():
        return "latin"
    if 0x4E00 <= cp <= 0x9FFF:
        return "cjk"
    if ch.isalpha():
        return "other"
    return ""


def script_counts(text: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for ch in text:
        s = script_of(ch)
        if s:
            counts[s] += 1
    return dict(counts)


def script_share(text: str, script: str) -> float | None:
    counts = script_counts(text)
    total = sum(counts.values())
    return None if total == 0 else counts.get(script, 0) / total


def _tail_loop(words: list[str], min_repeats: int = 4, max_unit: int = 40) -> int:
    """Length (in words) of a unit repeated min_repeats+ times at the end."""
    n = len(words)
    for unit in range(1, max_unit + 1):
        if unit * min_repeats > n:
            break
        tail = words[n - unit :]
        reps = 1
        while (reps + 1) * unit <= n and words[n - (reps + 1) * unit : n - reps * unit] == tail:
            reps += 1
        if reps >= min_repeats:
            return unit
    return 0


def repetition(text: str) -> dict:
    words = text.split()
    loop_unit = _tail_loop(words)
    shingles = Counter(tuple(words[i : i + 8]) for i in range(max(0, len(words) - 7)))
    top = shingles.most_common(1)[0][1] if shingles else 0
    # Character-level loop for scripts written without spaces or one long token.
    char_loop = bool(re.search(r"(.{6,80}?)\1{4,}$", text.strip(), re.DOTALL))
    return {
        "loop": bool(loop_unit) or top >= 5 or char_loop,
        "tail_unit_words": loop_unit,
        "max_shingle_repeats": top,
        "char_loop": char_loop,
    }


def stop_class(finish_reason: str | None, text: str, error: str | None = None) -> str:
    if error:
        return "error"
    if not text.strip():
        return "empty"
    if repetition(text)["loop"]:
        return "repetition"
    if finish_reason == "length":
        return "token_cap"
    return "normal"


def bn_issues(text: str) -> list[str]:
    """Well-formedness problems that render visibly wrong in Bangla."""
    issues = []
    nfc = unicodedata.normalize("NFC", text)
    if "◌" in nfc:
        issues.append("dotted_circle")
    if "�" in nfc:
        issues.append("replacement_char")
    for m in re.finditer(r"(?:^|[\s(\"'])([া-ৌৗ্])", nfc):
        issues.append(f"sign_at_word_start:{m.group(1)!r}")
        break
    prev = ""
    for ch in nfc:
        if ch in BN_VOWEL_SIGNS and prev in BN_VOWEL_SIGNS:
            issues.append("double_vowel_sign")
            break
        if ch == HASANTA and prev == HASANTA:
            issues.append("double_hasanta")
            break
        prev = ch
    return issues


def diagnose(text: str, finish_reason: str | None, lang: str, error: str | None = None) -> dict:
    out = {
        "stop_class": stop_class(finish_reason, text, error),
        "repetition": repetition(text),
        "script_counts": script_counts(text),
        "chars": len(text),
    }
    if lang == "bn":
        out["bn_share"] = script_share(text, "bn")
        out["bn_issues"] = bn_issues(text)
    return out
