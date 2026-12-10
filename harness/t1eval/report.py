"""Numbers for REPORT.md, computed from raw run files only.

    python -m t1eval report --runs <run_id> [<run_id> ...] [--graded <name>] [--perf <dir>] [--out <dir>]

Writes <out>/tables.md (markdown tables, each citing its source files) and
<out>/data.json (every number in tables.md, machine-readable, for the trace
check). Nothing here is typed by hand: if a number is not in a run file, a
graded file or a perf file, it is not in the report.

Rules carried over from the method section:
- Only frozen items with status "ok" and a programmatic verdict count toward
  programmatic pass rates. Gated items (production floor or clarification
  gate, no LLM call) are counted and shown, never credited.
- Model-graded verdicts (grading/graded/<name>.jsonl) are reported in their
  own table, labelled as such, and never merged into programmatic rates.
- Latency excludes cache hits (a cached response has no real timing).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from t1eval import records
from t1eval.paths import eval_home
from t1eval.stats import mcnemar_exact, paired, proportion_ci, quantile

BASELINE = "qwen37flash"
# Display order; models not listed sort after these, alphabetically.
MODEL_ORDER = [
    "qwen37flash", "terminus_pq8", "terminus_pq4",
    "terminus_pq8_long", "terminus_pq4_long", "terminus_pq4_cpu",
    "terminus_q8", "terminus_q4",
    "terminus_q8_long", "terminus_q4_long", "terminus_q8_512k", "terminus_q4_cpu",
]
# Terminus pairs compared head to head: (a, b) means "a vs b". pq* is the second
# checkpoint (9 Dec 2026); q* is the first build (5 Dec 2026).
TERMINUS_PAIRS = [
    ("terminus_q4", "terminus_q8"),
    ("terminus_pq4", "terminus_pq8"),
    ("terminus_pq8", "terminus_q8"),
    ("terminus_pq4", "terminus_q4"),
]
TERMINUS_MAIN = ["terminus_pq8", "terminus_pq4", "terminus_q8", "terminus_q4"]
DRIFT_THRESHOLD = 0.8  # a bn prose answer with < 80% Bengali letters counts as drifted
PROSE_MIN_LETTERS = 30  # shorter answers (a copied date or course code) are not judged for drift
# P1 suites. "ALL" rows pool the P0 suites only, so adding P1 never changes them.
# tool_use is P1 in config/suites.yaml; its multi-turn episodes must stay out of the P0 "ALL" scope
# (latency and pairing there are per single answer).
P1_SUITES = {"math", "ifeval", "instruction_following", "structured", "tool_use"}
# Long-context configs (bigger server context) pair with the API baseline.
LONG_MODELS = [
    "terminus_pq8_long", "terminus_pq4_long", "terminus_q8_long", "terminus_q4_long", "terminus_q8_512k",
]


def is_p1(suite: str) -> bool:
    return suite in P1_SUITES or suite.startswith("long_context")


def in_scope(scope: str, suite: str) -> bool:
    return (scope == "ALL" and not is_p1(suite)) or scope == suite


@dataclass
class Source:
    path: Path
    sha256: str
    n: int

    def cite(self) -> str:
        return f"`{self.path.parent.name}/{self.path.name}` (sha256 {self.sha256[:12]}, {self.n} records)"


@dataclass
class Data:
    recs: dict[tuple[str, str], list[records.Record]] = field(default_factory=dict)
    # One (model, mode) may come from several runs (P0 and P1) if they share no item.
    sources: dict[tuple[str, str], list[Source]] = field(default_factory=dict)
    graded: list[dict] = field(default_factory=list)
    graded_source: Source | None = None


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(run_ids: Iterable[str], graded: str | None = None) -> Data:
    data = Data()
    for run_id in run_ids:
        run_dir = eval_home() / "runs" / run_id
        if not run_dir.is_dir():
            raise FileNotFoundError(run_dir)
        for path in sorted(run_dir.glob("*__*.jsonl")):
            recs = records.latest(records.read(path))
            if not recs:
                continue
            key = (recs[0].model_key, recs[0].mode)
            if key in data.recs:
                overlap = {r.item_id for r in data.recs[key]} & {r.item_id for r in recs}
                if overlap:
                    first = data.sources[key][0].path
                    raise ValueError(f"{key}: {len(overlap)} items in two runs ({first}, {path})")
            data.recs.setdefault(key, []).extend(recs)
            data.sources.setdefault(key, []).append(Source(path, _sha(path), len(recs)))
    if graded:
        path = eval_home() / "grading" / "graded" / f"{graded}.jsonl"
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        data.graded = rows
        data.graded_source = Source(path, _sha(path), len(rows))
    return data


def _order(keys: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    def rank(k: tuple[str, str]) -> tuple:
        m, mode = k
        return (MODEL_ORDER.index(m) if m in MODEL_ORDER else len(MODEL_ORDER), m, mode != "precise", mode)

    return sorted(keys, key=rank)


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def _ci(ci: tuple[float, float] | None) -> str:
    return "–" if ci is None else f"{100 * ci[0]:.1f}–{100 * ci[1]:.1f}"


def _num(x: float | None, nd: int = 2) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


def _decided(rs: list[records.Record]) -> dict[str, bool]:
    return {
        r.item_id: bool(r.score["passed"])
        for r in rs
        if r.status == "ok" and r.item_frozen and r.score.get("passed") is not None
    }


# --- tables --------------------------------------------------------------


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(head) + " |",
        "|" + "|".join("---" for _ in head) + "|",
        *("| " + " | ".join(r) + " |" for r in rows),
    ]


def programmatic(data: Data, out: dict) -> list[str]:
    """Pass rate per suite x model x mode with bootstrap CI."""
    lines = ["## Programmatic pass rates", ""]
    suites = sorted({r.suite for rs in data.recs.values() for r in rs})
    rows, js = [], []
    for suite in suites:
        for key in _order(data.recs):
            rs = [r for r in data.recs[key] if r.suite == suite]
            if not rs:
                continue
            dec = _decided(rs)
            vals = list(dec.values())
            k, n = sum(vals), len(vals)
            ci = proportion_ci(vals) if vals else None
            gated = sum(1 for r in rs if r.status == "gated")
            errors = sum(1 for r in rs if r.status == "error")
            undecided = sum(1 for r in rs if r.status == "ok" and r.score.get("passed") is None)
            draft = sum(1 for r in rs if not r.item_frozen)
            row = {
                "suite": suite,
                "model": key[0],
                "mode": key[1],
                "passed": k,
                "n": n,
                "rate": k / n if n else None,
                "ci95": ci,
                "gated": gated,
                "errors": errors,
                "model_graded_only": undecided,
                "draft": draft,
            }
            js.append(row)
            rows.append(
                [
                    suite,
                    key[0],
                    key[1],
                    f"{k}/{n}",
                    _pct(row["rate"]),
                    _ci(ci),
                    str(gated),
                    str(errors),
                    str(undecided),
                ]
            )
    out["programmatic"] = js
    lines += _table(
        ["Suite", "Model", "Mode", "Pass", "Rate", "95% CI", "Gated", "Errors", "Model-graded only"], rows
    )
    lines += [
        "",
        "Gated: the production retrieval floor or clarification gate answered without an LLM call; "
        "not credited to any model. Model-graded only: no programmatic verdict; see the model-graded "
        "table. CI: percentile bootstrap, 10,000 resamples, seed 20261211.",
    ]
    return lines


def by_kind(data: Data, out: dict) -> list[str]:
    lines = ["## Programmatic pass rates by item kind and language", ""]
    rows, js = [], []
    for key in _order(data.recs):
        groups: dict[tuple[str, str, str], list[bool]] = defaultdict(list)
        for r in data.recs[key]:
            if r.status == "ok" and r.item_frozen and r.score.get("passed") is not None:
                groups[(r.suite, _kind(r), r.lang)].append(bool(r.score["passed"]))
        for (suite, kind, lang), vals in sorted(groups.items()):
            js.append(
                {
                    "model": key[0],
                    "mode": key[1],
                    "suite": suite,
                    "kind": kind,
                    "lang": lang,
                    "passed": sum(vals),
                    "n": len(vals),
                }
            )
            rows.append(
                [key[0], key[1], suite, kind, lang, f"{sum(vals)}/{len(vals)}", _pct(sum(vals) / len(vals))]
            )
    out["by_kind"] = js
    return lines + _table(["Model", "Mode", "Suite", "Kind", "Lang", "Pass", "Rate"], rows)


def _letters(r: records.Record) -> int:
    return sum((r.diagnostics.get("script_counts") or {}).values())


_KINDS: dict[str, str] = {}


def _kind(r: records.Record) -> str:
    if not _KINDS:
        from t1eval.build_items import load_items

        _KINDS.update({i.id: i.kind for i in load_items()})
    return _KINDS.get(r.item_id, "?")


def paired_tables(data: Data, out: dict) -> list[str]:
    """W/T/L and exact McNemar, same mode, on items both have a programmatic verdict for."""
    lines = ["## Paired comparisons (programmatic, same items, same mode)", ""]
    pairs: list[tuple[str, str]] = []
    models = {m for m, _ in data.recs}
    for t in TERMINUS_MAIN:
        if BASELINE in models and t in models:
            pairs.append((t, BASELINE))
    pairs += [(a, b) for a, b in TERMINUS_PAIRS if {a, b} <= models]
    for t in LONG_MODELS:
        if BASELINE in models and t in models:
            pairs.append((t, BASELINE))
    rows, js = [], []
    modes = sorted({mode for _, mode in data.recs})
    for a, b in pairs:
        for mode in modes:
            if (a, mode) not in data.recs or (b, mode) not in data.recs:
                continue
            ra, rb = data.recs[(a, mode)], data.recs[(b, mode)]
            suites = sorted({r.suite for r in ra} | {r.suite for r in rb})
            for suite in [*suites, "ALL"]:
                da = _decided([r for r in ra if in_scope(suite, r.suite)])
                db = _decided([r for r in rb if in_scope(suite, r.suite)])
                p = paired(da, db)
                if not p["n"]:
                    continue
                pv = mcnemar_exact(p["win"], p["loss"])
                js.append({"a": a, "b": b, "mode": mode, "suite": suite, **p, "mcnemar_p": pv})
                rows.append(
                    [
                        f"{a} vs {b}",
                        mode,
                        suite,
                        str(p["n"]),
                        str(p["win"]),
                        str(p["tie"]),
                        str(p["loss"]),
                        f"{pv:.3g}",
                    ]
                )
    out["paired"] = js
    if not rows:
        return lines + ["(No pair of models with overlapping results yet.)"]
    return (
        lines
        + _table(["A vs B", "Mode", "Suite", "n", "A wins", "Ties", "A loses", "McNemar p"], rows)
        + [
            "",
            "Win: A passes and B fails on the same item. Ties include both-pass and both-fail. "
            "McNemar: two-sided exact test on the discordant items; "
            "ALL pools suites and is descriptive only.",
        ]
    )


def latency(data: Data, out: dict) -> list[str]:
    lines = ["## Latency and throughput (frozen items, cache hits excluded)", ""]
    rows, js = [], []
    for key in _order(data.recs):
        for scope in ("bulletin_rag", "ALL"):
            rs = [
                r
                for r in data.recs[key]
                if r.status == "ok" and r.item_frozen and not r.cache_hit and in_scope(scope, r.suite)
            ]
            if not rs:
                continue
            ttft = [r.ttft_s for r in rs if r.ttft_s is not None]
            fat = [r.first_answer_token_s for r in rs if r.first_answer_token_s is not None]
            tot = [r.total_s for r in rs if r.total_s is not None]
            tps = [r.tokens_per_s for r in rs if r.tokens_per_s]
            ctoks = [r.completion_tokens for r in rs if r.completion_tokens is not None]
            rtoks = [r.reasoning_tokens or 0 for r in rs]
            row = {
                "model": key[0],
                "mode": key[1],
                "scope": scope,
                "n": len(rs),
                "ttft_p50": quantile(ttft, 0.5),
                "ttft_p90": quantile(ttft, 0.9),
                "first_answer_p50": quantile(fat, 0.5),
                "first_answer_p90": quantile(fat, 0.9),
                "total_p50": quantile(tot, 0.5),
                "total_p90": quantile(tot, 0.9),
                "tok_s_p50": quantile(tps, 0.5),
                "completion_tokens_p50": quantile([float(x) for x in ctoks], 0.5),
                "reasoning_tokens_p50": quantile([float(x) for x in rtoks], 0.5),
                "reasoning_tokens_p90": quantile([float(x) for x in rtoks], 0.9),
            }
            js.append(row)
            rows.append(
                [
                    key[0],
                    key[1],
                    scope,
                    str(len(rs)),
                    _num(row["ttft_p50"]),
                    _num(row["ttft_p90"]),
                    _num(row["first_answer_p50"]),
                    _num(row["total_p50"]),
                    _num(row["total_p90"]),
                    _num(row["tok_s_p50"], 1),
                    _num(row["completion_tokens_p50"], 0),
                    _num(row["reasoning_tokens_p50"], 0),
                ]
            )
    out["latency"] = js
    return (
        lines
        + _table(
            [
                "Model",
                "Mode",
                "Scope",
                "n",
                "TTFT p50 s",
                "TTFT p90 s",
                "1st answer tok p50 s",
                "Total p50 s",
                "Total p90 s",
                "tok/s p50",
                "Completion tok p50",
                "Thinking tok p50",
            ],
            rows,
        )
        + [
            "",
            "TTFT: first streamed token of any kind (thinking included). Token counts come from each "
            "backend's own tokenizer and are not comparable across model families.",
        ]
    )


TOOL_LABELS = ["pass", "forbidden_call", "unneeded_call", "missing_call", "wrong_order", "no_final_answer",
               "answer_wrong"]


def tool_use(data: Data, out: dict) -> list[str]:
    """Outcome labels of the multi-turn tool episodes (programmatic, whole episode)."""
    lines = ["## Tool use: episode outcomes (programmatic)", ""]
    rows, js = [], []
    for key in _order(data.recs):
        rs = [r for r in data.recs[key] if r.suite == "tool_use" and r.item_frozen]
        if not rs:
            continue
        ok = [r for r in rs if r.status == "ok"]
        labels = Counter((r.score or {}).get("label") for r in ok)
        calls = [(r.score or {}).get("detail", {}).get("n_calls", 0) for r in ok]
        bad_json = sum((r.score or {}).get("detail", {}).get("invalid_json", 0) for r in ok)
        unparsed = sum(bool(r.diagnostics.get("unparsed_tool_call")) for r in ok)
        row = {"model": key[0], "mode": key[1], "n": len(ok), "errors": len(rs) - len(ok),
               **{f"label_{k}": labels.get(k, 0) for k in TOOL_LABELS},
               "calls_total": sum(calls), "invalid_json_args": bad_json, "unparsed_tool_call_text": unparsed}
        js.append(row)
        rows.append([key[0], key[1], str(len(ok)), *(str(labels.get(k, 0)) for k in TOOL_LABELS),
                     f"{sum(calls) / len(calls):.1f}" if calls else "–", str(bad_json), str(unparsed),
                     str(len(rs) - len(ok))])
    out["tool_use"] = js
    if not rows:
        return lines + ["No tool_use records."]
    lines += _table(
        ["Model", "Mode", "Episodes", *TOOL_LABELS, "Calls / episode", "Bad JSON args",
         "Tool call left as text", "Errors"],
        rows,
    )
    lines += [
        "",
        "One label per episode, first failure in this order: forbidden call (on a no-tool item: unneeded "
        "call), missing call, wrong order, no final answer, wrong answer. Tool call left as text: the final "
        "reply contains tool-call markup the server did not parse into a call.",
    ]
    return lines


def stops(data: Data, out: dict) -> list[str]:
    lines = ["## Stop reasons", ""]
    rows, js = [], []
    for key in _order(data.recs):
        c = Counter(r.diagnostics.get("stop_class") for r in data.recs[key] if r.status in ("ok", "error"))
        st = Counter(r.status for r in data.recs[key])
        row = {"model": key[0], "mode": key[1], **{f"stop_{k}": v for k, v in c.items()}, **dict(st)}
        js.append(row)
        rows.append(
            [
                key[0],
                key[1],
                str(sum(st.values())),
                str(st.get("ok", 0)),
                str(st.get("gated", 0)),
                str(st.get("error", 0)),
                str(c.get("normal", 0)),
                str(c.get("token_cap", 0)),
                str(c.get("repetition", 0)),
                str(c.get("empty", 0)),
            ]
        )
    out["stops"] = js
    return lines + _table(
        ["Model", "Mode", "Records", "ok", "gated", "error", "normal", "token cap", "repetition", "empty"],
        rows,
    )


def bangla(data: Data, out: dict) -> list[str]:
    """Script drift over every Bangla answer of every suite."""
    lines = ["## Bangla output: script share over every bn answer", ""]
    rows, js = [], []
    for key in _order(data.recs):
        rs = [r for r in data.recs[key] if r.status == "ok" and r.lang == "bn"]
        prose = [r for r in rs if _letters(r) >= PROSE_MIN_LETTERS]
        shares = [r.diagnostics["bn_share"] for r in prose if r.diagnostics.get("bn_share") is not None]
        drifted = sorted(r.item_id for r in prose if (r.diagnostics.get("bn_share") or 0.0) < DRIFT_THRESHOLD)
        short = len(rs) - len(prose)
        issues = Counter(i for r in rs for i in (r.diagnostics.get("bn_issues") or []))
        row = {
            "model": key[0],
            "mode": key[1],
            "n_bn": len(rs),
            "n_prose": len(prose),
            "n_short": short,
            "bn_share_p50": quantile(shares, 0.5),
            "bn_share_p10": quantile(shares, 0.1),
            "drifted": len(drifted),
            "drifted_ids": drifted,
            "issues": dict(issues),
        }
        js.append(row)
        rows.append(
            [
                key[0],
                key[1],
                str(len(rs)),
                str(short),
                str(len(prose)),
                _pct(row["bn_share_p50"]),
                _pct(row["bn_share_p10"]),
                f"{len(drifted)}/{len(prose)}",
                ", ".join(f"{k} {v}" for k, v in issues.most_common()) or "–",
            ]
        )
    out["bangla"] = js
    labels_rows, ljs = [], []
    for key in _order(data.recs):
        bq = [r for r in data.recs[key] if r.suite == "bangla_quality" and r.status == "ok"]
        c = Counter((_kind(r), r.score.get("label")) for r in bq)
        for (kind, label), n in sorted(c.items(), key=lambda x: (x[0][0], str(x[0][1]))):
            ljs.append({"model": key[0], "mode": key[1], "kind": kind, "label": label, "n": n})
            labels_rows.append([key[0], key[1], kind, str(label), str(n)])
    out["bangla_labels"] = ljs
    return (
        lines
        + _table(
            [
                "Model",
                "Mode",
                "bn answers",
                "Short",
                "Prose",
                "Bengali share p50",
                "p10",
                "Drifted (<80%)",
                "Flags",
            ],
            rows,
        )
        + [
            "",
            f"Short: fewer than {PROSE_MIN_LETTERS} letters (a date or code copied from an English "
            "context is not drift). Share and drift are over prose answers only; letters only, digits "
            "and punctuation ignored. Drifted item ids are in data.json.",
        ]
        + ["", "### bangla_quality labels", ""]
        + _table(["Model", "Mode", "Kind", "Label", "n"], labels_rows)
    )


def cost(data: Data, out: dict) -> list[str]:
    lines = ["## Cost", ""]
    rows, js = [], []
    for key in _order(data.recs):
        rs = [r for r in data.recs[key] if r.status == "ok"]
        est = [r.cost_est_usd for r in rs if r.cost_est_usd is not None]
        rep = [r.cost_reported_usd for r in rs if r.cost_reported_usd is not None]
        rag = [r for r in rs if r.suite == "bulletin_rag"]
        rag_rep = [r.cost_reported_usd for r in rag if r.cost_reported_usd is not None]
        rag_est = [r.cost_est_usd for r in rag if r.cost_est_usd is not None]
        row = {
            "model": key[0],
            "mode": key[1],
            "n": len(rs),
            "usd_est_total": sum(est) if est else None,
            "usd_reported_total": sum(rep) if rep else None,
            "usd_per_1k_rag_reported": 1000 * sum(rag_rep) / len(rag_rep) if rag_rep else None,
            "usd_per_1k_rag_est": 1000 * sum(rag_est) / len(rag_est) if rag_est else None,
            "prompt_tokens": sum(r.prompt_tokens or 0 for r in rs),
            "completion_tokens": sum(r.completion_tokens or 0 for r in rs),
        }
        js.append(row)
        rows.append(
            [
                key[0],
                key[1],
                str(len(rs)),
                _num(row["usd_est_total"], 4),
                _num(row["usd_reported_total"], 4),
                _num(row["usd_per_1k_rag_reported"], 4),
                _num(row["usd_per_1k_rag_est"], 4),
                str(row["prompt_tokens"]),
                str(row["completion_tokens"]),
            ]
        )
    out["cost"] = js
    return (
        lines
        + _table(
            [
                "Model",
                "Mode",
                "ok",
                "USD est.",
                "USD reported",
                "USD / 1k RAG (reported)",
                "USD / 1k RAG (est.)",
                "Prompt tok",
                "Completion tok",
            ],
            rows,
        )
        + ["", "Terminus runs locally: no API cost (– above). Hardware is listed under Environment."]
    )


def model_graded(data: Data, out: dict) -> list[str]:
    lines = ["## Model-graded results (blind; reported separately from programmatic scores)", ""]
    if not data.graded:
        out["model_graded"] = []
        return lines + ["(No graded file given.)"]
    suite_of = {r.item_id: r.suite for rs in data.recs.values() for r in rs}
    groups: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
    for g in data.graded:
        groups[(suite_of.get(g["item_id"], "?"), g["model_key"], g["mode"])][g["verdict"]] += 1
    rows, js = [], []
    for (suite, model, mode), c in sorted(groups.items()):
        n = sum(c.values())
        vals = [True] * c["pass"] + [False] * (n - c["pass"])
        ci = proportion_ci(vals)
        js.append({"suite": suite, "model": model, "mode": mode, **dict(c), "n": n, "pass_ci95": ci})
        rows.append(
            [
                suite,
                model,
                mode,
                str(n),
                str(c["pass"]),
                str(c["partial"]),
                str(c["fail"]),
                _pct(c["pass"] / n),
                _ci(ci),
            ]
        )
    out["model_graded"] = js
    return (
        lines
        + _table(["Suite", "Model", "Mode", "n", "pass", "partial", "fail", "Pass rate", "95% CI"], rows)
        + [
            "",
            f"Source: {data.graded_source.cite() if data.graded_source else '–'}. "
            "Partial counts as not passed.",
        ]
    )


def perf(perf_dir: Path | None, out: dict) -> list[str]:
    lines = ["## Quantization and hardware (Terminus only; N/A for the API model)", ""]
    if perf_dir is None or not perf_dir.is_dir():
        out["perf"] = {}
        return lines + ["(No perf directory given.)"]
    bench_rows, bench = [], []
    for path in sorted(perf_dir.glob("bench_*.json")):
        _, backend, variant = path.stem.split("_", 2)
        for row in json.loads(path.read_text(encoding="utf-8")):
            test = f"pp{row['n_prompt']}" if row.get("n_prompt") else f"tg{row['n_gen']}"
            bench.append(
                {
                    "backend": backend,
                    "variant": variant,
                    "test": test,
                    "avg_ts": row["avg_ts"],
                    "stddev_ts": row["stddev_ts"],
                    "file": path.name,
                }
            )
            bench_rows.append([variant, backend, test, f"{row['avg_ts']:.1f}", f"{row['stddev_ts']:.1f}"])
    vram = []
    vpath = perf_dir / "vram.csv"
    if vpath.exists():
        head, *body = vpath.read_text(encoding="utf-8").splitlines()
        cols = head.split(",")
        vram = [dict(zip(cols, line.split(","), strict=True)) for line in body if line]
    ppl = _ppl(perf_dir)
    out["perf"] = {"bench": bench, "vram": vram, "ppl": ppl}
    lines += _table(["Variant", "Backend", "Test", "tok/s", "± sd"], bench_rows)
    if vram:
        lines += ["", "### Peak VRAM by context size", ""]
        lines += _table(
            ["Variant", "ctx", "Prompt tokens", "Baseline MiB", "Peak MiB", "Δ MiB"],
            [
                [v["variant"], v["ctx"], v["prompt_tokens"], v["baseline_mib"], v["peak_mib"], v["delta_mib"]]
                for v in vram
            ],
        )
    if ppl:
        lines += ["", "### Perplexity (FLORES-200 devtest) and Q4-vs-Q8 KL divergence", ""]
        lines += _table(
            ["Lang", "Q8 PPL", "Q4 PPL", "Q4/Q8", "Mean KLD", "99% KLD", "Same top token"],
            [
                [
                    lang,
                    _ppl_cell(v.get("q8_ppl"), v.get("q8_ppl_err")),
                    _ppl_cell(v.get("q4_ppl"), v.get("q4_ppl_err")),
                    _ppl_cell(v.get("ppl_ratio"), v.get("ppl_ratio_err")),
                    _ppl_cell(v.get("kld_mean"), v.get("kld_mean_err"), 4),
                    _num(v.get("kld_p99"), 4),
                    "–" if v.get("same_top_pct") is None else f"{v['same_top_pct']:.2f}%",
                ]
                for lang, v in sorted(ppl.items())
            ],
        )
        lines += [
            "",
            "Both PPLs come from the KL-divergence pass, so Q4 and Q8 are scored on exactly the same "
            "tokens. Perplexity is per this model's own tokenizer: compare Q4 with Q8 within a "
            "language, never across languages or model families.",
        ]
    return lines + ["", f"Source: `{perf_dir.name}/` (llama-bench JSON, vram.csv, llama-perplexity logs)."]


_NUM = r"([0-9.]+)"
_PM = _NUM + r"\s*±\s*" + _NUM
# KL-divergence mode scores Q4 and the saved Q8 logits on exactly the same tokens.
_KLD_PAIRS = {
    ("q4_ppl", "q4_ppl_err"): re.compile(r"Mean PPL\(Q\)\s*:\s*" + _PM),
    ("q8_ppl", "q8_ppl_err"): re.compile(r"Mean PPL\(base\)\s*:\s*" + _PM),
    ("ppl_ratio", "ppl_ratio_err"): re.compile(r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*" + _PM),
    ("kld_mean", "kld_mean_err"): re.compile(r"Mean\s+KLD:\s*" + _PM),
    ("same_top_pct", "same_top_pct_err"): re.compile(r"Same top p:\s*" + _PM),
}
_KLD_SINGLE = {"kld_p99": re.compile(r"99\.0%\s+KLD:\s*" + _NUM)}


def _ppl(perf_dir: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for path in sorted(perf_dir.glob("kld_q4_vs_q8_*.log")):
        text = path.read_text(encoding="utf-8", errors="replace")
        row: dict[str, float] = {}
        for (k, kerr), rx in _KLD_PAIRS.items():
            m = rx.search(text)
            if m:
                row[k], row[kerr] = float(m[1]), float(m[2])
        for k, rx in _KLD_SINGLE.items():
            m = rx.search(text)
            if m:
                row[k] = float(m[1])
        out[path.stem.removeprefix("kld_q4_vs_q8_")] = row
    return out


def _ppl_cell(v: float | None, err: float | None, nd: int = 3) -> str:
    return "–" if v is None else f"{v:.{nd}f} ± {err:.{nd}f}"


def sources(data: Data) -> list[str]:
    lines = ["## Sources", ""]
    for key in _order(data.sources):
        for src in data.sources[key]:
            lines.append(f"- {key[0]} / {key[1]}: {src.cite()}")
    if data.graded_source:
        lines.append(f"- model-graded: {data.graded_source.cite()}")
    return lines


_LC_ID = re.compile(r"^lc-(\d+[km])-(d\d\d|multi)-(en|bn)$")


def _lc_tokens(label: str) -> int:
    return int(label[:-1]) * (1_048_576 if label.endswith("m") else 1024)


def long_context(data: Data, out: dict) -> list[str]:
    """Needle retrieval by length: single needles found (of 3 depths), and the
    three-needle item (needles found of 3), per model and language."""
    lines = ["## Long context: needle retrieval by length (programmatic)", ""]
    cells: dict[tuple, dict] = defaultdict(lambda: {"single": [], "multi": None, "ptoks": [], "ttft": []})
    for (model, mode), rs in data.recs.items():
        for r in rs:
            m = _LC_ID.match(r.item_id)
            if not m or r.status not in ("ok", "error") or not r.item_frozen:
                continue
            label, kind, lang = m.groups()
            c = cells[(model, mode, lang, label)]
            if r.status == "error":
                c.setdefault("errors", 0)
                c["errors"] = c.get("errors", 0) + 1
                continue
            found = (r.score or {}).get("detail", {}).get("found") or []
            if kind == "multi":
                c["multi"] = sum(found)
            else:
                c["single"].append((kind, bool((r.score or {}).get("passed"))))
            if r.prompt_tokens:
                c["ptoks"].append(r.prompt_tokens)
            if r.ttft_s is not None:
                c["ttft"].append(r.ttft_s)
    rows, js = [], []
    def rank(k: tuple) -> tuple:
        model, _, lang, label = k
        pos = MODEL_ORDER.index(model) if model in MODEL_ORDER else len(MODEL_ORDER)
        return (pos, model, lang, _lc_tokens(label))

    for model, mode, lang, label in sorted(cells, key=rank):
        c = cells[(model, mode, lang, label)]
        single = sorted(c["single"])
        n_ok = sum(ok for _, ok in single)
        miss = ",".join(k for k, ok in single if not ok) or "–"
        row = {
            "model": model, "mode": mode, "lang": lang, "length": label,
            "single_found": n_ok, "single_n": len(single), "single_missed": miss,
            "multi_found": c["multi"], "errors": c.get("errors", 0),
            "prompt_tokens_median": quantile(c["ptoks"], 0.5) if c["ptoks"] else None,
            "ttft_median_s": quantile(c["ttft"], 0.5) if c["ttft"] else None,
        }
        js.append(row)
        rows.append([
            model, lang, label, f"{n_ok}/{len(single)}", miss,
            "–" if c["multi"] is None else f"{c['multi']}/3", str(row["errors"]),
            _num(row["prompt_tokens_median"], 0), _num(row["ttft_median_s"], 1),
        ])
    out["long_context"] = js
    if not rows:
        return lines + ["No long-context records."]
    lines += _table(
        ["Model", "Lang", "Length", "Single needle found", "Missed depths", "3-needle found", "Errors",
         "Prompt tokens (reported, median)", "TTFT p50 s"],
        rows,
    )
    lines += [
        "",
        "Length is nominal Terminus tokens; the haystack fills 95% of it. Prompt tokens are each backend's "
        "own count, so Qwen's differ. Depths d10/d50/d90 are the needle's position in the document. "
        "Terminus at 1M could not run on the test machine (see Environment); Terminus 512k uses a q8_0 KV cache.",
    ]
    return lines


def p1_details(data: Data, out: dict) -> list[str]:
    """Format compliance behind the P1 pass rates."""
    lines = ["## P1 detail: format compliance (programmatic)", ""]
    rows, js = [], []
    for key in _order(data.recs):
        rs = [r for r in data.recs[key] if r.status == "ok" and r.item_frozen]
        math = [r for r in rs if r.suite == "math"]
        js_rs = [r for r in rs if r.suite == "structured"]
        ife = [r for r in rs if r.suite in ("ifeval", "instruction_following")]
        if not (math or js_rs or ife):
            continue
        marker = sum((r.score or {}).get("detail", {}).get("found_by") == "marker" for r in math)
        strict = sum(bool((r.score or {}).get("detail", {}).get("strict")) for r in js_rs)
        parsed = sum((r.score or {}).get("label") != "unparsed" for r in js_rs)
        inst = [x for r in ife for x in ((r.score or {}).get("detail", {}).get("results") or [])]
        row = {
            "model": key[0], "mode": key[1],
            "math_answer_line": marker, "math_n": len(math),
            "json_strict": strict, "json_parsed": parsed, "json_n": len(js_rs),
            "if_instructions_followed": sum(inst), "if_instructions_n": len(inst),
        }
        js.append(row)
        rows.append([
            key[0], key[1],
            f"{marker}/{len(math)}" if math else "–",
            f"{strict}/{len(js_rs)}" if js_rs else "–",
            f"{parsed}/{len(js_rs)}" if js_rs else "–",
            f"{sum(inst)}/{len(inst)} ({_pct(sum(inst) / len(inst))})" if inst else "–",
        ])
    out["p1_details"] = js
    if not rows:
        return lines + ["No P1 records."]
    lines += _table(
        ["Model", "Mode", "math: used 'Answer:' line", "JSON: whole reply is JSON", "JSON: parseable at all",
         "IF: instructions followed"],
        rows,
    )
    return lines


def build(run_ids: list[str], *, graded: str | None, perf_dir: Path | None, out_dir: Path) -> Path:
    data = load(run_ids, graded)
    out: dict[str, Any] = {"runs": run_ids, "graded": graded}
    parts = [
        ["# Generated tables", "", "Generated by `python -m t1eval report`. Do not edit by hand.", ""],
        sources(data),
        programmatic(data, out),
        model_graded(data, out),
        paired_tables(data, out),
        by_kind(data, out),
        long_context(data, out),
        p1_details(data, out),
        tool_use(data, out),
        latency(data, out),
        stops(data, out),
        bangla(data, out),
        cost(data, out),
        perf(perf_dir, out),
    ]
    out["sources"] = {
        f"{k[0]}__{k[1]}": [{"file": str(s.path), "sha256": s.sha256, "n": s.n} for s in v]
        for k, v in data.sources.items()
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    md = "\n\n".join("\n".join(p) for p in parts) + "\n"
    (out_dir / "tables.md").write_text(md, encoding="utf-8", newline="\n")
    (out_dir / "data.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out_dir / "tables.md"
