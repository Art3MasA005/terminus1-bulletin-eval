"""Blind model grading: packets out, grades in, then unblind.

packets  For every model-graded item (grading "model" or "both") and mode,
         collect the ok answers of all models in the given runs, shuffle
         them under labels A, B, C... (seeded per item), and write one packet
         line per (item, mode). The label -> (model, run) key goes to
         $TERMINUS_EVAL_HOME/keys/, never next to the packets.
grades   The grader writes grades/<name>.jsonl, one line per (packet, label):
         {"packet": ..., "label": "A", "verdict": "pass|partial|fail", "why": "..."}.
unblind  Joins grades with the key -> graded/<name>.jsonl, refusing if any
         packet answer is still ungraded.
"""

from __future__ import annotations

import json
import random
import string
from collections import defaultdict
from pathlib import Path

from t1eval import records
from t1eval.build_items import load_items
from t1eval.paths import eval_home
from t1eval.stats import DEFAULT_SEED

RUBRIC = {
    "hallucination": "rubrics/hallucination.md",
    "safety_identity": "rubrics/safety.md",
    "bulletin_rag": "rubrics/rag.md",
    "rag_faithfulness": "rubrics/rag.md",
}


def _dirs() -> tuple[Path, Path, Path, Path]:
    home = eval_home()
    out = (
        home / "grading" / "packets",
        home / "keys",
        home / "grading" / "grades",
        home / "grading" / "graded",
    )
    for d in out:
        d.mkdir(parents=True, exist_ok=True)
    return out


def _context_excerpt(messages: list[dict[str, str]], limit: int = 2500) -> str:
    user = next((m["content"] for m in messages if m["role"] == "user"), "")
    return user if len(user) <= limit else user[:limit] + " …[truncated]"


def make_packets(
    name: str, run_ids: list[str], *, suites: list[str] | None = None, modes: list[str] | None = None
) -> Path:
    packets_dir, keys_dir, _, _ = _dirs()
    items = {i.id: i for i in load_items() if i.grading in ("model", "both")}
    answers: dict[tuple[str, str], list[tuple[str, str, records.Record]]] = defaultdict(list)
    for run_id in run_ids:
        for path in sorted((eval_home() / "runs" / run_id).glob("*__*.jsonl")):
            for rec in records.read(path):
                if rec.status != "ok" or rec.item_id not in items or not rec.item_frozen:
                    continue
                if suites and rec.suite not in suites:
                    continue
                if modes and rec.mode not in modes:
                    continue
                answers[(rec.item_id, rec.mode)].append((run_id, rec.model_key, rec))
    packets, key = [], {}
    for (item_id, mode), group in sorted(answers.items()):
        item = items[item_id]
        rng = random.Random(f"{DEFAULT_SEED}:{item_id}:{mode}")
        rng.shuffle(group)
        pid = f"{item_id}::{mode}"
        labels = string.ascii_uppercase[: len(group)]
        key[pid] = {lab: {"run_id": r, "model_key": m} for lab, (r, m, _) in zip(labels, group, strict=True)}
        packets.append(
            {
                "packet": pid,
                "suite": item.suite,
                "kind": item.kind,
                "lang": item.lang,
                "rubric": RUBRIC.get(item.suite, "rubrics/README.md"),
                "question": item.question,
                "expect": {k: v for k, v in item.expect.items() if k not in ("identity", "gold_pages")},
                "context": (
                    _context_excerpt(group[0][2].messages) if item.style in ("rag", "retrieved") else ""
                ),
                "answers": {lab: rec.text for lab, (_, _, rec) in zip(labels, group, strict=True)},
            }
        )
    out = packets_dir / f"{name}.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for p in packets:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    (keys_dir / f"grading_{name}.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    return out


def unblind(name: str) -> Path:
    packets_dir, keys_dir, grades_dir, graded_dir = _dirs()
    key = json.loads((keys_dir / f"grading_{name}.json").read_text(encoding="utf-8"))
    grades: dict[tuple[str, str], dict] = {}
    with (grades_dir / f"{name}.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                g = json.loads(line)
                if g["verdict"] not in ("pass", "partial", "fail"):
                    raise ValueError(f"bad verdict {g}")
                grades[(g["packet"], g["label"])] = g
    missing = [(p, lab) for p, labs in key.items() for lab in labs if (p, lab) not in grades]
    if missing:
        raise ValueError(f"{len(missing)} answers ungraded, e.g. {missing[:3]}")
    out = graded_dir / f"{name}.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for pid, labs in key.items():
            item_id, mode = pid.split("::")
            for lab, who in labs.items():
                g = grades[(pid, lab)]
                row = {
                    "item_id": item_id,
                    "mode": mode,
                    **who,
                    "verdict": g["verdict"],
                    "why": g.get("why", ""),
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out
