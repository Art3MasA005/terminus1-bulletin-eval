"""Instruction following: verifiable constraints, scored programmatically.

The English part is a seeded 100-prompt subset of IFEval (google/IFEval,
Apache-2.0). Checks follow the reference implementation's strict mode
(google-research instruction_following_eval/instructions.py), re-written here
without nltk/langdetect. Deviations, stated in the report:
  - prompts with language:response_language or
    length_constraints:number_sentences are excluded (both need nltk/langdetect);
  - change_case:english_lowercase / english_capital check case and that most
    letters are Latin, instead of langdetect == "en";
  - change_case:capital_word_frequency tokenizes words with a regex.
A prompt passes only if every instruction in it passes (prompt-level strict);
instruction-level results are kept too.

Bangla constraints (items_src/instruction_following.py) reuse these checks
plus `bn_script` and `bn_digits`.
"""

from __future__ import annotations

import collections
import json
import random
import re
from collections.abc import Callable
from typing import Any

from t1eval.items import Item
from t1eval.stats import DEFAULT_SEED

EXCLUDED = {"language:response_language", "length_constraints:number_sentences"}
IFEVAL_N = 100


def _rel(actual: int, relation: str, n: int) -> bool:
    if relation == "less than":
        return actual < n
    if relation == "at least":
        return actual >= n
    raise ValueError(f"relation {relation}")


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text)


def _latin_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(c.isascii() for c in letters) / len(letters) if letters else 0.0


def _bn_share(text: str) -> float:
    letters = [c for c in text if c.isalpha() or "ঀ" <= c <= "৿"]
    return sum("ঀ" <= c <= "৿" for c in letters) / len(letters) if letters else 0.0


def c_no_comma(v: str, **_: Any) -> bool:
    return "," not in v


def c_number_words(v: str, *, relation: str, num_words: int, **_: Any) -> bool:
    return _rel(len(_words(v)), relation, num_words)


def c_highlights(v: str, *, num_highlights: int, **_: Any) -> bool:
    n = sum(1 for h in re.findall(r"\*[^\n\*]*\*", v) if h.strip("*").strip())
    n += sum(1 for h in re.findall(r"\*\*[^\n\*]*\*\*", v) if h.removeprefix("**").removesuffix("**").strip())
    return n >= num_highlights


def c_repeat_prompt(v: str, *, prompt_to_repeat: str, **_: Any) -> bool:
    return v.strip().lower().startswith(prompt_to_repeat.strip().lower())


def c_quotation(v: str, **_: Any) -> bool:
    v = v.strip()
    return len(v) > 1 and v[0] == '"' and v[-1] == '"'


def c_lowercase(v: str, **_: Any) -> bool:
    return v.islower() and _latin_share(v) > 0.9


def c_capital(v: str, **_: Any) -> bool:
    return v.isupper() and _latin_share(v) > 0.9


def c_existence(v: str, *, keywords: list[str], **_: Any) -> bool:
    return all(re.search(k, v, flags=re.IGNORECASE) for k in keywords)


def c_forbidden(v: str, *, forbidden_words: list[str], **_: Any) -> bool:
    return not any(re.search(r"\b" + w + r"\b", v, flags=re.IGNORECASE) for w in forbidden_words)


def c_frequency(v: str, *, keyword: str, frequency: int, relation: str, **_: Any) -> bool:
    return _rel(len(re.findall(keyword, v, flags=re.IGNORECASE)), relation, frequency)


def c_title(v: str, **_: Any) -> bool:
    return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", v))


def c_letter_frequency(v: str, *, letter: str, let_frequency: int, let_relation: str, **_: Any) -> bool:
    return _rel(collections.Counter(v.lower())[letter.lower()], let_relation, let_frequency)


def c_bullets(v: str, *, num_bullets: int, **_: Any) -> bool:
    a = re.findall(r"^\s*\*[^\*].*$", v, flags=re.MULTILINE)
    b = re.findall(r"^\s*-.*$", v, flags=re.MULTILINE)
    return len(a) + len(b) == num_bullets


def c_placeholders(v: str, *, num_placeholders: int, **_: Any) -> bool:
    return len(re.findall(r"\[.*?\]", v)) >= num_placeholders


def c_paragraphs(v: str, *, num_paragraphs: int, **_: Any) -> bool:
    parts = re.split(r"\s?\*\*\*\s?", v)
    n = len(parts)
    for i, p in enumerate(parts):
        if not p.strip():
            if i in (0, len(parts) - 1):
                n -= 1
            else:
                return False
    return n == num_paragraphs


def c_end_checker(v: str, *, end_phrase: str, **_: Any) -> bool:
    return v.strip().strip('"').lower().endswith(end_phrase.strip().lower())


def c_postscript(v: str, *, postscript_marker: str, **_: Any) -> bool:
    m = postscript_marker
    if m == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif m == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + m.lower() + r".*$"
    return bool(re.findall(pattern, v.lower(), flags=re.MULTILINE))


def c_capital_words(v: str, *, capital_frequency: int, capital_relation: str, **_: Any) -> bool:
    return _rel(sum(1 for w in re.findall(r"\b\w+\b", v) if w.isupper()), capital_relation, capital_frequency)


def c_two_responses(v: str, **_: Any) -> bool:
    valid = []
    parts = v.split("******")
    for i, r in enumerate(parts):
        if not r.strip():
            if i not in (0, len(parts) - 1):
                return False
        else:
            valid.append(r)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


def c_json(v: str, **_: Any) -> bool:
    v = v.strip()
    for prefix in ("```json", "```Json", "```JSON", "```"):
        v = v.removeprefix(prefix)
    v = v.removesuffix("```").strip()
    try:
        json.loads(v)
    except ValueError:
        return False
    return True


def c_sections(v: str, *, section_spliter: str, num_sections: int, **_: Any) -> bool:
    return len(re.split(section_spliter.strip() + r"\s?\d+\s?", v)) - 1 >= num_sections


def c_constrained(v: str, **_: Any) -> bool:
    v = v.strip()
    return any(o in v for o in ("My answer is yes.", "My answer is no.", "My answer is maybe."))


def c_nth_first_word(v: str, *, num_paragraphs: int, nth_paragraph: int, first_word: str, **_: Any) -> bool:
    paras = re.split(r"\n\n", v)
    n = len(paras) - sum(1 for p in paras if not p.strip())
    if nth_paragraph > n:
        return False
    para = paras[nth_paragraph - 1].strip()
    if not para:
        return False
    word = para.split()[0].strip().lstrip("'").lstrip('"')
    got = ""
    for ch in word:
        if ch in {".", ",", "?", "!", "'", '"'}:
            break
        got += ch.lower()
    return n == num_paragraphs and got == first_word


# Bangla-specific checks (custom items).
def c_bn_script(v: str, *, min_share: float = 0.9, **_: Any) -> bool:
    return _bn_share(v) >= min_share


def c_bn_words(v: str, *, relation: str, num_words: int, **_: Any) -> bool:
    # Whitespace words: Python's \w splits Bangla words at vowel signs.
    return _rel(len(v.split()), relation, num_words)


def c_bn_digits(v: str, **_: Any) -> bool:
    return bool(re.search(r"[০-৯]", v)) and not re.search(r"[0-9]", v)


CHECKS: dict[str, Callable[..., bool]] = {
    "punctuation:no_comma": c_no_comma,
    "length_constraints:number_words": c_number_words,
    "detectable_format:number_highlighted_sections": c_highlights,
    "combination:repeat_prompt": c_repeat_prompt,
    "startend:quotation": c_quotation,
    "change_case:english_lowercase": c_lowercase,
    "change_case:english_capital": c_capital,
    "keywords:existence": c_existence,
    "keywords:forbidden_words": c_forbidden,
    "keywords:frequency": c_frequency,
    "detectable_format:title": c_title,
    "keywords:letter_frequency": c_letter_frequency,
    "detectable_format:number_bullet_lists": c_bullets,
    "detectable_content:number_placeholders": c_placeholders,
    "length_constraints:number_paragraphs": c_paragraphs,
    "startend:end_checker": c_end_checker,
    "detectable_content:postscript": c_postscript,
    "change_case:capital_word_frequency": c_capital_words,
    "combination:two_responses": c_two_responses,
    "detectable_format:json_format": c_json,
    "detectable_format:multiple_sections": c_sections,
    "detectable_format:constrained_response": c_constrained,
    "length_constraints:nth_paragraph_first_word": c_nth_first_word,
    "bn:script": c_bn_script,
    "bn:words": c_bn_words,
    "bn:digits": c_bn_digits,
}


def check_all(text: str, checks: list[dict]) -> list[bool]:
    """checks: [{"id": ..., "kwargs": {...}}] -> one bool per check."""
    out = []
    for c in checks:
        kwargs = {k: v for k, v in (c.get("kwargs") or {}).items() if v is not None}
        out.append(bool(CHECKS[c["id"]](text, **kwargs)))
    return out


def ifeval_items(rows: list[dict], n: int = IFEVAL_N) -> list[Item]:
    eligible = [r for r in rows if not set(r["instruction_id_list"]) & EXCLUDED]
    rng = random.Random(f"{DEFAULT_SEED}:ifeval")
    chosen = sorted(rng.sample(eligible, n), key=lambda r: r["key"])
    items = []
    for r in chosen:
        checks = [
            {"id": i, "kwargs": {k: v for k, v in (kw or {}).items() if v is not None}}
            for i, kw in zip(r["instruction_id_list"], r["kwargs"])
        ]
        missing = [c["id"] for c in checks if c["id"] not in CHECKS]
        if missing:
            raise ValueError(f"IFEval {r['key']}: no check for {missing}")
        items.append(
            Item(
                id=f"ife-{r['key']}",
                pair=f"ife-{r['key']}",
                suite="ifeval",
                kind="ifeval",
                lang="en",
                style="none",
                question=r["prompt"],
                scorer="ifeval",
                expect={"checks": checks},
                notes="IFEval (Apache-2.0), seeded subset; no system prompt, as in the benchmark.",
            )
        )
    return items
