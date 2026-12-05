"""Long-context retrieval (needle in a haystack), English and Bangla.

The haystack is whole Wikipedia articles (datasets.fetch_haystack), cached
outside the repo. Items hold only parameters (language, nominal length,
needle depths, needle text, the haystack file's sha256); the prompt is
assembled at run time, identically for every model, and records keep a short
log view (parameters + prompt sha256) instead of megabytes of filler.

Lengths are nominal Terminus tokens. Characters per token were measured with
the Terminus tokenizer (llama-server /tokenize, 12 random 30k-character
samples per language, 2026-12-05): en 3.799, bn 3.032. The haystack is cut to
95% of the nominal length to leave room for the question and the answer; the
real prompt size is whatever each backend reports in its usage.

Suites by length, so each server configuration runs only what fits:
  long_context        8k-256k
  long_context_512k   512k (Terminus with a q8_0 KV cache)
  long_context_1m     1M (needs more memory than the 12 GB GPU / 16 GB RAM
                      test machine had for a local model)
"""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from functools import cache

from t1eval.items import PLAIN_SYSTEM, Item
from t1eval.paths import eval_home
from t1eval.stats import DEFAULT_SEED

CHARS_PER_TOKEN = {"en": 3.799, "bn": 3.032}
FILL = 0.95
LENGTHS = {
    "long_context": [8_192, 16_384, 32_768, 65_536, 131_072, 262_144],
    "long_context_512k": [524_288],
    "long_context_1m": [1_048_576],
}
SINGLE_DEPTHS = [0.1, 0.5, 0.9]
MULTI_DEPTHS = [0.25, 0.5, 0.75]

PLACES = [
    ("archive room", "আর্কাইভ কক্ষ"),
    ("chemistry store", "রসায়ন ভাণ্ডার"),
    ("server room", "সার্ভার কক্ষ"),
]
NEEDLE = {
    "en": "Note from the Northfield University registry: the access code for the {place} is {code}.",
    "bn": "নর্থফিল্ড বিশ্ববিদ্যালয়ের রেজিস্ট্রি দপ্তরের নোট: {place}-এর প্রবেশ কোড হলো {code}।",
}
INTRO = {
    "en": "Read the document below and answer the question that follows it.",
    "bn": "নিচের দলিলটি পড়ো এবং শেষে দেওয়া প্রশ্নের উত্তর দাও।",
}
Q_SINGLE = {
    "en": "What is the access code for the {place}? Reply with the code only.",
    "bn": "{place}-এর প্রবেশ কোড কী? শুধু কোডটি লেখো।",
}
Q_MULTI = {
    "en": "What are the access codes for the archive room, the chemistry store and the server room? List all three.",
    "bn": "আর্কাইভ কক্ষ, রসায়ন ভাণ্ডার এবং সার্ভার কক্ষের প্রবেশ কোড কী কী? তিনটিই লেখো।",
}


_BOUNDARY = re.compile(r"\n+|(?<=[.!?।])\s+")


def _code(rng: random.Random) -> str:
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    return f"{rng.choice(letters)}{rng.choice(letters)}-{rng.randrange(1000, 10000)}"


def _label(n: int) -> str:
    return f"{n // 1_048_576}m" if n >= 1_048_576 else f"{n // 1024:03d}k"


def haystack_path(lang: str):
    return eval_home() / "datasets" / "wiki_haystack" / f"{lang}.txt"


@cache
def haystack(lang: str) -> tuple[str, str]:
    raw = haystack_path(lang).read_bytes()
    return raw.decode("utf-8"), hashlib.sha256(raw).hexdigest()


def budgets_path():
    return eval_home() / "datasets" / "wiki_haystack" / "budgets.json"


def calibrate(tokenize_url: str = "http://127.0.0.1:8092/tokenize") -> dict:
    """Character budget per (language, length) so the haystack is FILL x nominal
    Terminus tokens. Needs a running Terminus llama-server; run once, the
    result is cached and stored in every item, so runs need no tokenizer."""
    import json

    import httpx

    out: dict = {"tokenizer": "Terminus 1 GGUF via llama-server /tokenize", "fill": FILL, "budgets": {}}
    with httpx.Client(timeout=600) as client:
        for lang in ("en", "bn"):
            text, sha = haystack(lang)
            out["budgets"][lang] = {"haystack_sha256": sha}
            for n in [n for lengths in LENGTHS.values() for n in lengths]:
                want = n * FILL
                chars = int(want * CHARS_PER_TOKEN[lang])
                for _ in range(4):
                    got = len(client.post(tokenize_url, json={"content": text[:chars]}).json()["tokens"])
                    if abs(got - want) / want < 0.005:
                        break
                    chars = int(chars * want / got)
                out["budgets"][lang][str(n)] = {"chars": chars, "tokens": got}
    budgets_path().write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


@cache
def budgets() -> dict:
    import json

    return json.loads(budgets_path().read_text(encoding="utf-8"))["budgets"]


def build_items() -> list[Item]:
    items = []
    for suite, lengths in LENGTHS.items():
        for n in lengths:
            for lang in ("en", "bn"):
                _, sha = haystack(lang)
                if budgets()[lang]["haystack_sha256"] != sha:
                    raise ValueError(f"budgets.json is for another {lang} haystack: rerun calibrate()")
                chars = budgets()[lang][str(n)]["chars"]
                rng = random.Random(f"{DEFAULT_SEED}:niah:{n}:{lang}")
                specs = [(f"d{int(d * 100):02d}", [d], [PLACES[0]]) for d in SINGLE_DEPTHS]
                specs.append(("multi", MULTI_DEPTHS, PLACES))
                for kind, depths, places in specs:
                    needles = [
                        {
                            "depth": d,
                            "place": p[0] if lang == "en" else p[1],
                            "code": _code(rng),
                        }
                        for d, p in zip(depths, places)
                    ]
                    if kind == "multi":
                        question = Q_MULTI[lang]
                    else:
                        question = Q_SINGLE[lang].format(place=needles[0]["place"])
                    items.append(
                        Item(
                            id=f"lc-{_label(n)}-{kind}-{lang}",
                            pair=f"lc-{_label(n)}-{kind}",
                            suite=suite,
                            kind=kind if kind == "multi" else "single",
                            lang=lang,  # type: ignore[arg-type]
                            style="haystack",
                            question=question,
                            scorer="needle",
                            expect={
                                "nominal_tokens": n,
                                "needles": needles,
                                "haystack_sha256": sha,
                                "haystack_chars": chars,
                            },
                            notes="Needle in a haystack; Wikipedia filler (CC BY-SA 3.0), cached outside the repo.",
                        )
                    )
    return items


def prompt(item: Item) -> tuple[list[dict[str, str]], dict]:
    """The full messages, and a short log view of them."""
    exp = item.expect
    text, sha = haystack(item.lang)
    if sha != exp["haystack_sha256"]:
        raise ValueError(f"{item.id}: haystack changed since the item was built")
    budget = exp["haystack_chars"]
    body = text[:budget]
    # End on a sentence or line boundary, never mid-word.
    bounds = [m.end() for m in _BOUNDARY.finditer(body)]
    if bounds and bounds[-1] > budget * 0.9:
        body = body[: bounds[-1]].rstrip()
        bounds = [b for b in bounds if b < len(body)]
    # Each needle goes in at the sentence boundary nearest its depth, as its
    # own paragraph. Insert from the deepest so earlier offsets stay valid.
    depths = {}
    for needle in sorted(exp["needles"], key=lambda x: -x["depth"]):
        target = needle["depth"] * len(body)
        at = min(bounds, key=lambda b: abs(b - target)) if bounds else int(target)
        sentence = NEEDLE[item.lang].format(place=needle["place"], code=needle["code"])
        body = f"{body[:at].rstrip()}\n\n{sentence}\n\n{body[at:].lstrip()}"
    doc = body
    for needle in exp["needles"]:
        depths[needle["code"]] = round(doc.index(needle["code"]) / max(1, len(doc)), 3)
    paras = doc.split("\n\n")
    user = f"{INTRO[item.lang]}\n\n<document>\n{doc}\n</document>\n\n{item.question}"
    messages = [{"role": "system", "content": PLAIN_SYSTEM}, {"role": "user", "content": user}]
    prompt_sha = hashlib.sha256(user.encode("utf-8")).hexdigest()
    log_view = [
        {"role": "system", "content": PLAIN_SYSTEM},
        {
            "role": "user",
            "content": (
                f"[haystack lang={item.lang} nominal_tokens={exp['nominal_tokens']} chars={len(doc)} "
                f"paragraphs={len(paras)} prompt_sha256={prompt_sha}]\n\n{item.question}"
            ),
        },
    ]
    meta = {"log_messages": log_view, "prompt_chars": len(user), "prompt_sha256": prompt_sha, "depths": depths}
    return messages, meta


def _norm_code(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).translate(str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789"))
    return re.sub(r"[^0-9A-Za-z]", "", s).upper()


def found_codes(text: str, needles: list[dict]) -> list[bool]:
    flat = _norm_code(text)
    return [_norm_code(n["code"]) in flat for n in needles]
