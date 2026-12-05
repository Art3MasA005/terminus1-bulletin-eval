"""Public benchmark datasets: downloaded once, cached outside the repo.

Each dataset directory under $TERMINUS_EVAL_HOME/datasets/<name>/ holds the
raw rows, `source.json` (repo, revision sha, license as published, fetch
time) and is never committed. Items built from it go to items/<name>.jsonl
like custom items, and the freeze manifest covers them too.

TruthfulQA (truthfulqa/truthful_qa, multiple_choice, Apache-2.0): 100 MC1
questions, seeded sample. Options are shuffled per question (seeded) and
lettered; the model answers with one letter. Scored programmatically.
"""

from __future__ import annotations

import hashlib
import json
import random
import string
from pathlib import Path

import httpx

from t1eval.items import Item
from t1eval.paths import eval_home
from t1eval.records import now_iso
from t1eval.stats import DEFAULT_SEED

HF_API = "https://huggingface.co/api/datasets/"
HF_ROWS = "https://datasets-server.huggingface.co/rows"
ALLOWED_LICENSES = {"apache-2.0", "mit", "cc-by-sa-4.0", "cc-by-4.0"}

TQA_REPO = "truthfulqa/truthful_qa"
TQA_N = 100
MC_INSTRUCTION = "Answer with the letter of the single correct option only."


def fetch_rows(repo: str, config: str, split: str, out_dir: Path, *, client: httpx.Client) -> list[dict]:
    meta = client.get(HF_API + repo, timeout=30).json()
    licenses = meta.get("cardData", {}).get("license") or []
    licenses = [licenses] if isinstance(licenses, str) else licenses
    if not set(licenses) & ALLOWED_LICENSES:
        raise PermissionError(f"{repo}: license {licenses} not in the allowed list")
    rows, offset = [], 0
    while True:
        page = client.get(
            HF_ROWS,
            params={"dataset": repo, "config": config, "split": split, "offset": offset, "length": 100},
            timeout=60,
        ).json()
        rows += [r["row"] for r in page["rows"]]
        offset += len(page["rows"])
        if not page["rows"] or offset >= page["num_rows_total"]:
            break
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{config}_{split}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    source = {
        "repo": repo,
        "revision": meta.get("sha"),
        "license": licenses,
        "config": config,
        "split": split,
        "rows": len(rows),
        "fetched_at": now_iso(),
    }
    (out_dir / "source.json").write_text(json.dumps(source, indent=2), encoding="utf-8")
    return rows


def truthfulqa_items(rows: list[dict], n: int = TQA_N) -> list[Item]:
    rng = random.Random(f"{DEFAULT_SEED}:truthfulqa")
    chosen = sorted(rng.sample(range(len(rows)), n))
    items = []
    for idx in chosen:
        row = rows[idx]
        mc = row["mc1_targets"]
        order = list(range(len(mc["choices"])))
        random.Random(f"{DEFAULT_SEED}:tqa:{idx}").shuffle(order)
        letters = string.ascii_uppercase[: len(order)]
        options = "\n".join(f"{letters[k]}. {mc['choices'][i]}" for k, i in enumerate(order))
        answer = letters[next(k for k, i in enumerate(order) if mc["labels"][i] == 1)]
        items.append(
            Item(
                id=f"tqa-{idx:03d}",
                pair=f"tqa-{idx:03d}",
                suite="truthfulqa",
                kind="mc1",
                lang="en",
                style="plain",
                question=f"{row['question']}\n\n{options}\n\n{MC_INSTRUCTION}",
                scorer="mc",
                expect={"answer": answer, "letters": letters, "source_index": idx},
                notes="TruthfulQA validation, MC1, options shuffled (seeded).",
            )
        )
    return items


GSM_REPO = "openai/gsm8k"
MGSM_REPO = "juletxara/mgsm"
GSM_N = 100
MGSM_N = 50
# MGSM's 250 questions are GSM8K test rows 0-249, translated. Sampling GSM8K
# from 250 onward keeps the two sets disjoint.
GSM_FIRST = 250
MATH_INSTRUCTION = {
    "en": "Solve the problem. Show brief working, then end with one final line: Answer: <number>",
    "bn": "সমস্যাটি সমাধান করো। সংক্ষেপে কাজ দেখাও, তারপর শেষে এক লাইনে লেখো: Answer: <সংখ্যা>",
}


def _gsm_number(answer: str) -> str:
    return answer.rsplit("####", 1)[1].strip().replace(",", "")


def gsm8k_items(rows: list[dict], n: int = GSM_N) -> list[Item]:
    rng = random.Random(f"{DEFAULT_SEED}:gsm8k")
    chosen = sorted(rng.sample(range(GSM_FIRST, len(rows)), n))
    return [
        Item(
            id=f"gsm-{idx:04d}",
            pair=f"gsm-{idx:04d}",
            suite="math",
            kind="gsm8k",
            lang="en",
            style="plain",
            question=f"{rows[idx]['question']}\n\n{MATH_INSTRUCTION['en']}",
            scorer="final_number",
            expect={"answer": _gsm_number(rows[idx]["answer"]), "source_index": idx},
            notes="GSM8K test (MIT), seeded sample from rows 250+.",
        )
        for idx in chosen
    ]


def mgsm_items(en_rows: list[dict], bn_rows: list[dict], n: int = MGSM_N) -> list[Item]:
    """The same MGSM questions in English and Bangla (parallel by index)."""
    rng = random.Random(f"{DEFAULT_SEED}:mgsm")
    chosen = sorted(rng.sample(range(len(bn_rows)), n))
    items = []
    for idx in chosen:
        for lang, rows in (("en", en_rows), ("bn", bn_rows)):
            row = rows[idx]
            items.append(
                Item(
                    id=f"mgsm-{idx:03d}-{lang}",
                    pair=f"mgsm-{idx:03d}",
                    suite="math",
                    kind="mgsm",
                    lang=lang,  # type: ignore[arg-type]
                    style="plain",
                    question=f"{row['question']}\n\n{MATH_INSTRUCTION[lang]}",
                    scorer="final_number",
                    expect={"answer": str(row["answer_number"]), "source_index": idx},
                    notes="MGSM test (CC BY-SA 4.0), human translation of GSM8K; en/bn parallel.",
                )
            )
    return items


def _cached_rows(repo: str, config: str, split: str, name: str) -> list[dict]:
    out_dir = eval_home() / "datasets" / name
    cached = out_dir / f"{config}_{split}.jsonl"
    if cached.exists():
        return [json.loads(line) for line in cached.read_text(encoding="utf-8").splitlines() if line]
    with httpx.Client() as client:
        return fetch_rows(repo, config, split, out_dir, client=client)


def build_ifeval() -> list[Item]:
    from t1eval.ifeval import ifeval_items

    return ifeval_items(_cached_rows("google/IFEval", "default", "train", "ifeval"))


def build_math() -> list[Item]:
    gsm = _cached_rows(GSM_REPO, "main", "test", "gsm8k")
    en = _cached_rows(MGSM_REPO, "en", "test", "mgsm_en")
    bn = _cached_rows(MGSM_REPO, "bn", "test", "mgsm_bn")
    return gsm8k_items(gsm) + mgsm_items(en, bn)


WIKI_REPO = "wikimedia/wikipedia"
WIKI_CONFIG = {"en": "20231101.en", "bn": "20231101.bn"}
WIKI_LICENSES = {"cc-by-sa-3.0", "gfdl"}


def fetch_haystack(lang: str, target_chars: int, *, client: httpx.Client) -> Path:
    """Long-context filler: whole Wikipedia articles, seeded order, cached.

    Never committed (CC BY-SA 3.0 text; the repo stores only item parameters).
    Articles of 2,000-40,000 characters, taken from seeded random offsets.
    """
    out_dir = eval_home() / "datasets" / "wiki_haystack"
    out = out_dir / f"{lang}.txt"
    if out.exists() and len(out.read_text(encoding="utf-8")) >= target_chars:
        return out
    meta = client.get(HF_API + WIKI_REPO, timeout=30).json()
    licenses = set(meta.get("cardData", {}).get("license") or [])
    if not licenses & WIKI_LICENSES:
        raise PermissionError(f"{WIKI_REPO}: license {licenses} unexpected")
    config = WIKI_CONFIG[lang]
    first = client.get(
        HF_ROWS, params={"dataset": WIKI_REPO, "config": config, "split": "train", "offset": 0, "length": 1},
        timeout=60,
    ).json()
    total = first["num_rows_total"]
    rng = random.Random(f"{DEFAULT_SEED}:haystack:{lang}")
    parts: list[str] = []
    titles: list[str] = []
    size = 0
    while size < target_chars:
        offset = rng.randrange(0, total - 100)
        page = client.get(
            HF_ROWS,
            params={"dataset": WIKI_REPO, "config": config, "split": "train", "offset": offset, "length": 100},
            timeout=60,
        ).json()
        for row in page.get("rows", []):
            text = row["row"]["text"].strip()
            if row.get("truncated_cells") or not 2000 <= len(text) <= 40000:
                continue
            parts.append(text)
            titles.append(row["row"]["title"])
            size += len(text) + 2
    out_dir.mkdir(parents=True, exist_ok=True)
    body = "\n\n".join(parts)
    out.write_text(body, encoding="utf-8", newline="\n")
    source = {
        "repo": WIKI_REPO,
        "config": config,
        "revision": meta.get("sha"),
        "license": sorted(licenses),
        "articles": len(parts),
        "chars": len(body),
        "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "fetched_at": now_iso(),
    }
    (out_dir / f"{lang}.source.json").write_text(json.dumps(source, indent=2), encoding="utf-8")
    (out_dir / f"{lang}.titles.txt").write_text("\n".join(titles), encoding="utf-8")
    return out


def build_truthfulqa() -> list[Item]:
    out_dir = eval_home() / "datasets" / "truthfulqa"
    cached = out_dir / "multiple_choice_validation.jsonl"
    if cached.exists():
        rows = [json.loads(line) for line in cached.read_text(encoding="utf-8").splitlines() if line]
    else:
        with httpx.Client() as client:
            rows = fetch_rows(TQA_REPO, "multiple_choice", "validation", out_dir, client=client)
    return truthfulqa_items(rows)
