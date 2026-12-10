"""python -m t1eval <command>   (run from the harness folder)"""

from __future__ import annotations

import argparse
import sys

from t1eval.paths import ensure_import_paths

ensure_import_paths()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="t1eval")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-items", help="compile items_src into items/*.jsonl and items/REVIEW.md")
    sub.add_parser("freeze", help="write items/MANIFEST.sha256 (after review approval)")
    r = sub.add_parser("run", help="generate and score: models x modes x suites")
    r.add_argument("--run-id", required=True)
    r.add_argument("--models", required=True, help="comma-separated keys from config/models.yaml")
    r.add_argument("--modes", default="precise")
    r.add_argument("--suites", default="", help="comma-separated; empty = all P0 suites")
    r.add_argument("--ids", default="", help="comma-separated item ids")
    r.add_argument("--limit", type=int, default=None, help="first N items per suite")
    r.add_argument("--allow-paid", action="store_true", help="permit paid API models (needs user approval)")
    cx = sub.add_parser(
        "contexts", help="run production retrieval once per `retrieved` item (embedding calls)"
    )
    cx.add_argument("--institution", required=True)
    cx.add_argument("--ids", default="")
    cx.add_argument("--force", action="store_true")
    sm = sub.add_parser("summary", help="tally a run directory")
    sm.add_argument("run_id")
    rp = sub.add_parser("report", help="tables.md + data.json from raw run files")
    rp.add_argument("--runs", nargs="+", required=True)
    rp.add_argument("--graded", default=None, help="name of grading/graded/<name>.jsonl")
    rp.add_argument("--perf", default=None, help="quant_perf output directory")
    rp.add_argument("--out", default=None, help="default: eval/terminus1/report/")
    pk = sub.add_parser("packets", help="blind grading packets for model-graded items")
    pk.add_argument("name")
    pk.add_argument("--runs", nargs="+", required=True)
    pk.add_argument("--suites", default="")
    pk.add_argument("--modes", default="")
    ub = sub.add_parser("unblind", help="join grades with the blind key")
    ub.add_argument("name")
    hc = sub.add_parser("human-csv", help="blind CSV for human rating")
    hc.add_argument("name")
    hc.add_argument("--runs", nargs="+", required=True)
    rs = sub.add_parser("rescore", help="re-apply current scorers to stored answers (no generation)")
    rs.add_argument("runs", nargs="+")
    sub.add_parser("tools-build", help="build items/tool_use.jsonl and items/REVIEW_tool_use.md only")
    tr = sub.add_parser("tools-run", help="run the tool_use suite (multi-turn tool episodes)")
    tr.add_argument("--run-id", required=True)
    tr.add_argument("--models", required=True)
    tr.add_argument("--modes", default="precise")
    tr.add_argument("--ids", default="")
    tr.add_argument("--allow-paid", action="store_true", help="permit paid API models (needs user approval)")
    rd = sub.add_parser("redact-check", help="flag private data in files meant for the vendor")
    rd.add_argument("paths", nargs="+")
    args = parser.parse_args(argv)

    if args.cmd == "build-items":
        from t1eval.build_items import build

        counts, path = build()
        for suite, n in counts.items():
            print(f"{suite:20s} {n}")
        print(f"{'total':20s} {sum(counts.values())}")
        print(f"review: {path}")
    elif args.cmd == "freeze":
        from t1eval.build_items import freeze

        print(f"manifest: {freeze()}")
    elif args.cmd == "run":
        import logging

        from t1eval import config, runner

        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        split = lambda s: [x for x in s.split(",") if x]  # noqa: E731
        run_dir = runner.run(
            config.load(),
            run_id=args.run_id,
            model_keys=split(args.models),
            modes=split(args.modes),
            suites=split(args.suites) or None,
            ids=split(args.ids) or None,
            limit=args.limit,
            allow_paid=args.allow_paid,
        )
        from t1eval.summary import summarize

        print(summarize(run_dir))
    elif args.cmd == "contexts":
        import logging

        from t1eval.contexts import build_all

        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        ids = [x for x in args.ids.split(",") if x] or None
        print(f"contexts: {build_all(institution_id=args.institution, ids=ids, force=args.force)}")
    elif args.cmd == "summary":
        from t1eval.paths import eval_home
        from t1eval.summary import summarize

        print(summarize(eval_home() / "runs" / args.run_id))
    elif args.cmd == "report":
        from pathlib import Path

        from t1eval.paths import EVAL_ROOT
        from t1eval.report import build as build_report

        out = Path(args.out) if args.out else EVAL_ROOT / "report"
        perf = Path(args.perf) if args.perf else None
        print(f"tables: {build_report(args.runs, graded=args.graded, perf_dir=perf, out_dir=out)}")
    elif args.cmd == "packets":
        from t1eval.grading import make_packets

        suites = [x for x in args.suites.split(",") if x] or None
        modes = [x for x in args.modes.split(",") if x] or None
        print(f"packets: {make_packets(args.name, args.runs, suites=suites, modes=modes)}")
    elif args.cmd == "unblind":
        from t1eval.grading import unblind

        print(f"graded: {unblind(args.name)}")
    elif args.cmd == "human-csv":
        from t1eval.export import human_csv

        csv_path, key_path = human_csv(args.name, args.runs)
        print(f"csv: {csv_path}")
        print(f"key: {key_path}")
    elif args.cmd == "rescore":
        from t1eval.rescore import rescore

        for name, changes in rescore(args.runs).items():
            print(f"{name}: {changes}")
    elif args.cmd == "tools-build":
        from t1eval.tooluse import build as build_tools

        n, review = build_tools()
        print(f"tool_use {n} items; review: {review}")
    elif args.cmd == "tools-run":
        import logging

        from t1eval import config, tooluse

        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        split = lambda s: [x for x in s.split(",") if x]  # noqa: E731
        run_dir = tooluse.run(
            config.load(),
            run_id=args.run_id,
            model_keys=split(args.models),
            modes=split(args.modes),
            ids=split(args.ids) or None,
            allow_paid=args.allow_paid,
        )
        from t1eval.summary import summarize

        print(summarize(run_dir))
    elif args.cmd == "redact-check":
        from pathlib import Path

        from t1eval.export import check_file

        bad = 0
        for p in args.paths:
            for line_no, hit in check_file(Path(p)):
                bad += 1
                print(f"{p}:{line_no}: {hit}")
        print("redaction check:", "FAIL" if bad else "clean")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
