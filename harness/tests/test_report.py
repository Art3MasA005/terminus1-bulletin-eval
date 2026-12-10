"""report.py turns raw records into tables without inventing or dropping anything."""

import json

from t1eval import records, report


def _rec(model, item, passed, *, status="ok", lang="en", frozen=True, cache_hit=False, total=1.0, text="x"):
    return records.Record(
        run_id="r",
        suite="rag_faithfulness",
        item_id=item,
        pair=item,
        lang=lang,
        item_sha="s",
        item_frozen=frozen,
        model_key=model,
        model_family="f",
        model_id=model,
        mode="precise",
        status=status,
        text=text,
        total_s=total,
        cache_hit=cache_hit,
        diagnostics={"stop_class": "normal", "script_counts": {"latin": len(text)}},
        score={} if passed is None else {"passed": passed},
    )


def test_report_counts_only_frozen_decided_ok(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINUS_EVAL_HOME", str(tmp_path))
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    a = run / "terminus_q8__precise.jsonl"
    b = run / "qwen37flash__precise.jsonl"
    for rec in [
        _rec("terminus_q8", "i1", True),
        _rec("terminus_q8", "i2", False),
        _rec("terminus_q8", "i3", True, frozen=False),  # draft: not counted
        _rec("terminus_q8", "i4", None, status="gated"),  # gated: not credited
        _rec("terminus_q8", "i5", True, cache_hit=True, total=99.0),  # counted, but no latency
    ]:
        records.append(a, rec)
    for rec in [
        _rec("qwen37flash", "i1", False),
        _rec("qwen37flash", "i2", False),
        _rec("qwen37flash", "i5", True),
    ]:
        records.append(b, rec)
    tables = report.build(["r"], graded=None, perf_dir=None, out_dir=tmp_path / "out")
    data = json.loads((tmp_path / "out" / "data.json").read_text(encoding="utf-8"))
    t8 = next(r for r in data["programmatic"] if r["model"] == "terminus_q8")
    assert (t8["passed"], t8["n"], t8["gated"], t8["draft"]) == (2, 3, 1, 1)
    pair = next(p for p in data["paired"] if p["a"] == "terminus_q8" and p["suite"] == "ALL")
    assert (pair["n"], pair["win"], pair["tie"], pair["loss"]) == (3, 1, 2, 0)
    lat = next(r for r in data["latency"] if r["model"] == "terminus_q8" and r["scope"] == "ALL")
    assert lat["n"] == 2 and lat["total_p90"] == 1.0  # the cached 99 s is excluded
    md = tables.read_text(encoding="utf-8")
    assert "| rag_faithfulness | terminus_q8 | precise | 2/3 |" in md
    assert "sha256" in md


def test_tool_use_episodes_get_their_own_table_and_stay_out_of_p0_scope(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINUS_EVAL_HOME", str(tmp_path))
    run = tmp_path / "runs" / "t"
    run.mkdir(parents=True)
    path = run / "terminus_pq8__precise.jsonl"
    p0 = _rec("terminus_pq8", "i1", True, total=1.0)
    tools = []
    for i, (passed, label, calls, unparsed) in enumerate(
        [(True, "pass", 2, False), (False, "forbidden_call", 3, False), (False, "no_final_answer", 6, True)]
    ):
        r = _rec("terminus_pq8", f"tool-{i}", passed, total=500.0)
        r.suite = "tool_use"
        r.score = {"passed": passed, "label": label, "detail": {"n_calls": calls, "invalid_json": 0}}
        r.diagnostics = {**r.diagnostics, "unparsed_tool_call": unparsed}
        tools.append(r)
    for rec in [p0, *tools]:
        records.append(path, rec)
    tables = report.build(["t"], graded=None, perf_dir=None, out_dir=tmp_path / "out")
    data = json.loads((tmp_path / "out" / "data.json").read_text(encoding="utf-8"))
    (t,) = data["tool_use"]
    assert (t["n"], t["label_pass"], t["label_forbidden_call"], t["label_no_final_answer"]) == (3, 1, 1, 1)
    assert (t["calls_total"], t["unparsed_tool_call_text"]) == (11, 1)
    lat = next(r for r in data["latency"] if r["model"] == "terminus_pq8" and r["scope"] == "ALL")
    assert lat["n"] == 1 and lat["total_p90"] == 1.0  # the 500 s tool episodes are not P0 answers
    assert "| tool_use | terminus_pq8 | precise | 1/3 |" in tables.read_text(encoding="utf-8")


def test_two_runs_with_the_same_model_and_mode_are_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINUS_EVAL_HOME", str(tmp_path))
    for run_id in ("r1", "r2"):
        d = tmp_path / "runs" / run_id
        d.mkdir(parents=True)
        records.append(d / "terminus_q8__precise.jsonl", _rec("terminus_q8", "i1", True))
    try:
        report.load(["r1", "r2"])
    except ValueError as exc:
        assert "two runs" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("duplicate (model, mode) accepted")


def test_runs_with_disjoint_items_merge(tmp_path, monkeypatch):
    # P0 and P1 runs of one model and mode cover different suites.
    monkeypatch.setenv("TERMINUS_EVAL_HOME", str(tmp_path))
    for run_id, item in (("p0", "i1"), ("p1", "i2")):
        d = tmp_path / "runs" / run_id
        d.mkdir(parents=True)
        records.append(d / "terminus_q8__precise.jsonl", _rec("terminus_q8", item, True))
    data = report.load(["p0", "p1"])
    assert len(data.recs[("terminus_q8", "precise")]) == 2
    assert len(data.sources[("terminus_q8", "precise")]) == 2


def test_perplexity_and_kld_logs_are_parsed(tmp_path):
    # Lines as llama-perplexity b10829 prints them in --kl-divergence mode.
    (tmp_path / "kld_q4_vs_q8_ben_Beng.log").write_text(
        "====== Perplexity statistics ======\n"
        "Mean PPL(Q)                   :  28.470749 ±   1.188772\n"
        "Mean PPL(base)                :  25.507489 ±   1.072290\n"
        "Mean PPL(Q)/PPL(base)         :   1.116172 ±   0.010329\n"
        "====== KL divergence statistics ======\n"
        "Mean    KLD:   0.166801 ±   0.003887\n"
        "99.0%   KLD:   1.283089\n"
        "Same top p: 76.627 ± 0.123 %\n",
        encoding="utf-8",
    )
    got = report._ppl(tmp_path)["ben_Beng"]
    assert got == {
        "q4_ppl": 28.470749,
        "q4_ppl_err": 1.188772,
        "q8_ppl": 25.507489,
        "q8_ppl_err": 1.07229,
        "ppl_ratio": 1.116172,
        "ppl_ratio_err": 0.010329,
        "kld_mean": 0.166801,
        "kld_mean_err": 0.003887,
        "kld_p99": 1.283089,
        "same_top_pct": 76.627,
        "same_top_pct_err": 0.123,
    }


def test_rescore_applies_current_scorer_and_keeps_a_backup(tmp_path, monkeypatch):
    from t1eval import rescore
    from t1eval.build_items import load_items

    monkeypatch.setenv("TERMINUS_EVAL_HOME", str(tmp_path))
    item = next(i for i in load_items() if i.id == "rf-absent-01-en")
    rec = _rec("qwen37flash", item.id, False, text="The provided text does not state Friday hours.")
    rec.item_sha = item.sha()
    rec.score = {"passed": False, "label": "answered"}  # as scored before the marker fix
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    path = run / "qwen37flash__precise.jsonl"
    records.append(path, rec)
    changes = rescore.rescore(["r"])["r/qwen37flash__precise.jsonl"]
    assert changes == {"False->True": 1}
    new = records.read(path)[0]
    assert new.score["passed"] is True and new.score["scorer_rev"] == rescore.scorer_rev()
    backups = list(run.glob("*.pre-*"))
    assert len(backups) == 1 and "answered" in backups[0].read_text(encoding="utf-8")
    assert report.load(["r"]).sources  # backups are not picked up as run files
