"""Human-rating CSV and the vendor redaction checker.

human_csv  Every Bangla output plus a seeded 20% of model-graded outputs,
           from all models and modes, shuffled and anonymised. Rating columns
           are empty: fluency, correctness, naturalness (1-5) and notes. The
           row -> (model, mode, run, item) key is written to keys/, apart.
redact     Flags what must not reach the vendor: e-mail addresses, Bangladeshi
           phone numbers, long ID-like digit runs, and every term listed in
           $TERMINUS_EVAL_HOME/redaction_terms.txt (institution names, people).
           The term list lives outside the repo because it names them.
"""

from __future__ import annotations

import csv
import random
import re
from pathlib import Path

from t1eval import records
from t1eval.build_items import load_items
from t1eval.paths import eval_home
from t1eval.stats import DEFAULT_SEED
from t1eval.textmatch import BN_DIGITS

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
BD_PHONE = re.compile(r"(?:\+?880[\s-]?0?|\b0)1[3-9]\d{2}[\s-]?\d{6}\b")
LONG_ID = re.compile(r"\b\d{9,}\b")


def redaction_terms(path: Path | None = None) -> list[str]:
    path = path or eval_home() / "redaction_terms.txt"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [t.strip() for t in lines if t.strip() and not t.startswith("#")]


def redact_hits(text: str, terms: list[str] | None = None) -> list[str]:
    terms = redaction_terms() if terms is None else terms
    folded = text.translate(BN_DIGITS)
    hits = [f"email:{m}" for m in EMAIL.findall(folded)]
    hits += [f"phone:{m}" for m in BD_PHONE.findall(folded)]
    hits += [f"id:{m}" for m in LONG_ID.findall(folded)]
    low = text.casefold()
    hits += [f"term:{t}" for t in terms if t.casefold() in low]
    return hits


def check_file(path: Path) -> list[tuple[int, str]]:
    """(line number, hit) for every flagged line of a file meant for the vendor."""
    terms = redaction_terms()
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        out += [(n, h) for h in redact_hits(line, terms)]
    return out


def human_csv(name: str, run_ids: list[str], *, sample: float = 0.2) -> tuple[Path, Path]:
    items = {i.id: i for i in load_items()}
    rng = random.Random(f"{DEFAULT_SEED}:human:{name}")
    rows = []
    for run_id in run_ids:
        for path in sorted((eval_home() / "runs" / run_id).glob("*__*.jsonl")):
            for rec in records.latest(records.read(path)):
                item = items.get(rec.item_id)
                if rec.status != "ok" or item is None or not rec.item_frozen:
                    continue
                if rec.lang == "bn" or (item.grading in ("model", "both") and rng.random() < sample):
                    rows.append((rec, item))
    rng.shuffle(rows)
    out_dir = eval_home() / "human"
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet, key = out_dir / f"{name}.csv", eval_home() / "keys" / f"human_{name}.csv"
    key.parent.mkdir(parents=True, exist_ok=True)
    with (
        sheet.open("w", encoding="utf-8-sig", newline="") as fs,
        key.open("w", encoding="utf-8", newline="") as fk,
    ):
        ws, wk = csv.writer(fs), csv.writer(fk)
        ws.writerow(
            [
                "row",
                "lang",
                "question",
                "answer",
                "fluency_1_5",
                "correctness_1_5",
                "naturalness_1_5",
                "notes",
            ]
        )
        wk.writerow(["row", "run_id", "model_key", "mode", "item_id"])
        for n, (rec, item) in enumerate(rows, 1):
            ws.writerow([n, rec.lang, item.question, rec.text, "", "", "", ""])
            wk.writerow([n, rec.run_id, rec.model_key, rec.mode, rec.item_id])
    return sheet, key
