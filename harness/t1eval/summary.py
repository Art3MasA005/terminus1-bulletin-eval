"""Quick per-file tally of a run directory (programmatic scores only).

This is a progress view, not the report: report.py computes CIs and paired
statistics, and keeps model-graded results separate.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from t1eval import records
from t1eval.stats import quantile


def summarize(run_dir: Path) -> str:
    lines = [f"run: {run_dir.name}"]
    for path in sorted(run_dir.glob("*__*.jsonl")):
        recs = records.latest(records.read(path))
        status = Counter(r.status for r in recs)
        lines.append(
            f"\n{path.stem}  records={len(recs)}  " + " ".join(f"{k}={v}" for k, v in status.items())
        )
        by_suite: dict[str, list[records.Record]] = defaultdict(list)
        for r in recs:
            by_suite[r.suite].append(r)
        for suite, rs in sorted(by_suite.items()):
            ok = [r for r in rs if r.status == "ok"]
            decided = [r.score["passed"] for r in ok if r.score.get("passed") is not None]
            passed = sum(decided)
            stops = Counter(r.diagnostics.get("stop_class") for r in ok)
            lat = [r.total_s for r in ok if r.total_s is not None]
            draft = sum(1 for r in rs if not r.item_frozen)
            rate = f"{passed}/{len(decided)}" if decided else "-"
            p50 = quantile(lat, 0.5)
            lines.append(
                f"  {suite:18s} pass {rate:>8s}  undecided {len(ok) - len(decided):3d}  "
                f"gated {sum(1 for r in rs if r.status == 'gated'):3d}  "
                f"stops {dict(stops)}  p50 {p50:.2f}s  draft {draft}"
                if p50 is not None
                else f"  {suite:18s} pass {rate:>8s}  gated {sum(1 for r in rs if r.status == 'gated')}"
            )
    return "\n".join(lines)
