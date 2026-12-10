"""Re-apply the current scorers to stored answers. No generation, no network.

    python -m t1eval rescore <run_id> [<run_id> ...]

A scorer fix (e.g. a refusal phrase the marker list missed) must reach every
model's answers the same way, including runs that finished before the fix.
For each run file this recomputes `score` on every `ok` record from its
stored text, item, family and ctx, stamps `score["scorer_rev"]` (a hash of the
scoring code), and rewrites the file. The previous file is kept next to it as
`<name>.jsonl.pre-<rev>` so the change is auditable; report.py never reads
those. Items that changed since the run are not rescored (their sha differs).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from t1eval import records
from t1eval.build_items import load_items
from t1eval.paths import EVAL_ROOT, REPO, eval_home
from t1eval.scorers import score

SCORING_CODE = [
    EVAL_ROOT / "t1eval" / "scorers.py",
    EVAL_ROOT / "t1eval" / "textmatch.py",
    REPO / "eval" / "run_eval.py",
]


def scorer_rev() -> str:
    h = hashlib.sha256()
    for path in SCORING_CODE:
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def rescore_file(path: Path, items: dict, rev: str) -> Counter:
    lines = path.read_text(encoding="utf-8").splitlines()
    out, changes = [], Counter()
    for line in lines:
        if not line.strip():
            continue
        try:
            rec = records.Record.model_validate_json(line)
        except ValueError:
            changes["unparsable_kept"] += 1
            out.append(line)
            continue
        item = items.get(rec.item_id)
        # tool_use episodes are scored from their transcript (tooluse.rescore_records).
        if rec.status != "ok" or item is None or item.sha() != rec.item_sha or item.scorer == "tool_use":
            changes["skipped"] += 1
            out.append(line)
            continue
        new = score(item, rec.text, family=rec.model_family, ctx=rec.ctx)
        new["scorer_rev"] = rev
        old_passed = rec.score.get("passed")
        if old_passed != new.get("passed"):
            changes[f"{old_passed}->{new.get('passed')}"] += 1
        else:
            changes["unchanged"] += 1
        rec.score = new
        out.append(rec.model_dump_json())
    backup = path.with_name(f"{path.name}.pre-{rev}")
    if not backup.exists():
        backup.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)
    return changes


def rescore(run_ids: list[str]) -> dict[str, dict[str, int]]:
    items = {i.id: i for i in load_items()}
    rev = scorer_rev()
    report: dict[str, dict[str, int]] = {}
    for run_id in run_ids:
        for path in sorted((eval_home() / "runs" / run_id).glob("*__*.jsonl")):
            report[f"{run_id}/{path.name}"] = dict(rescore_file(path, items, rev))
    log = eval_home() / "logs" / "rescore.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"at": records.now_iso(), "scorer_rev": rev, "changes": report}) + "\n")
    return report
