"""models x modes x suites -> raw records, resumably.

Runs are grouped by (model, mode) so each Terminus server starts once per
group. A killed run restarts where it stopped: items with an ok or gated
record are skipped; errored items are retried. Paid models run only with
allow_paid=True, which the CLI exposes as --allow-paid (user approval).
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import platform
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.providers.base import GenerationParams, Message, Provider
from app.providers.openrouter import OpenRouterProvider
from app.providers.terminus import TerminusProvider
from t1eval import messages as msgs
from t1eval import records, server
from t1eval.budget import Budget, BudgetExceeded, Pricing, estimate_prompt_tokens, snapshot_pricing
from t1eval.build_items import load_items, manifest
from t1eval.cache import ResponseCache, request_key
from t1eval.config import Config, ModelCfg
from t1eval.detect import diagnose
from t1eval.items import Item
from t1eval.paths import REPO, eval_home
from t1eval.scorers import score

logger = logging.getLogger(__name__)


# --- environment snapshot ----------------------------------------------------


def _cmd(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _ram_bytes() -> int | None:
    if platform.system() != "Windows":
        return None

    class MemStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong)
            for n in ("total", "avail", "pagefile", "availpf", "virt", "availvirt", "ext")
        ]

    stat = MemStatus()
    stat.dwLength = ctypes.sizeof(MemStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined]
    return int(stat.total)


def device_info() -> dict[str, Any]:
    gpu = _cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    return {
        "os": platform.platform(),
        "cpu": platform.processor(),
        "ram_bytes": _ram_bytes(),
        "gpu": gpu,
        "python": platform.python_version(),
    }


def git_state() -> dict[str, Any]:
    head = _cmd(["git", "-C", str(REPO), "rev-parse", "HEAD"])
    dirty = bool(_cmd(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"]))
    return {"commit": head, "dirty": dirty}


# --- providers ---------------------------------------------------------------


def provider_for(model: ModelCfg, srv: server.Server | None) -> Provider:
    settings = get_settings()
    if model.backend == "openrouter":
        return OpenRouterProvider(settings)
    assert srv is not None
    tuned = settings.model_copy(
        update={
            "llm_provider": "terminus",
            "terminus_base_url": srv.base_url,
            "terminus_model_label": model.model_id,
            "terminus_gguf_sha256": srv.manifest.get("sha256", ""),
            **({"terminus_timeout_s": model.timeout_s} if model.timeout_s else {}),
        }
    )
    return TerminusProvider(tuned)


def model_identity(model: ModelCfg, srv: server.Server | None) -> dict[str, Any]:
    if srv is None:
        return {"model_id": model.model_id, "backend": model.backend}
    m = srv.manifest
    return {
        "model_id": model.model_id,
        "backend": model.backend,
        "gguf_file": m.get("gguf_file"),
        "gguf_sha256": m.get("sha256"),
        "llama_cpp_commit": m.get("llama_cpp_commit"),
        "server_argv": m.get("argv"),
    }


# --- one item ----------------------------------------------------------------


def _frozen(item: Item, frozen: dict[str, str]) -> bool:
    if frozen.get(item.id) != item.sha():
        return False
    fixture = item.expect.get("fixture")
    if fixture:
        _, sha = msgs.load_fixture(fixture)
        return frozen.get(f"fixture:{fixture}") == sha
    return True


def run_item(
    item: Item,
    *,
    run_id: str,
    model: ModelCfg,
    mode: str,
    params: dict[str, Any],
    provider: Provider,
    identity: dict[str, Any],
    frozen: dict[str, str],
    cache: ResponseCache,
    budget: Budget | None,
    pricing: Pricing | None,
) -> records.Record:
    built = msgs.build(item)
    base = dict(
        run_id=run_id,
        suite=item.suite,
        item_id=item.id,
        pair=item.pair,
        lang=item.lang,
        item_sha=item.sha(),
        item_frozen=_frozen(item, frozen),
        model_key=model.key,
        model_family=model.family,
        model_id=model.model_id,
        model_meta=identity,
        mode=mode,
        params=params,
        messages=built.log_messages if built.log_messages is not None else built.messages,
        ctx=built.ctx,
    )
    if built.gated:
        return records.Record(**base, status="gated", gate_reason=built.gate_reason, text=built.fallback_text)

    key = request_key(identity, built.messages, params)
    cached = cache.get(key)
    cost_est = None
    if cached is None:
        if model.paid:
            assert budget is not None and pricing is not None
            worst = pricing.cost(estimate_prompt_tokens(built.messages), params["max_tokens"])
            try:
                budget.check(worst)
            except BudgetExceeded as exc:
                return records.Record(**base, status="budget_stop", error=str(exc))
        try:
            completion = provider.complete(
                [Message(**m) for m in built.messages],
                params=GenerationParams(**params),
                model=model.model_id if model.backend == "openrouter" else None,
            )
        except Exception as exc:  # noqa: BLE001 -- recorded as error, never scored
            logger.warning("%s %s %s failed: %s", model.key, mode, item.id, exc)
            return records.Record(**base, status="error", error=f"{type(exc).__name__}: {exc}")
        cached = completion.model_dump()
        if built.log_messages is not None and isinstance(cached.get("request"), dict):
            cached["request"] = {**cached["request"], "messages": built.log_messages}
        cache.put(key, cached)
        hit = False
        if model.paid and pricing is not None:
            cost_est = pricing.cost(cached.get("prompt_tokens") or 0, cached.get("completion_tokens") or 0)
            reported = (cached.get("extra") or {}).get("cost_usd")
            assert budget is not None
            budget.book(float(reported) if reported is not None else cost_est)
    else:
        hit = True
        if model.paid and pricing is not None:
            cost_est = pricing.cost(cached.get("prompt_tokens") or 0, cached.get("completion_tokens") or 0)

    text = cached.get("text") or ""
    reasoning = cached.get("reasoning_text") or ""
    total, ttft = cached.get("total_s"), cached.get("ttft_s")
    gen_s = (total - ttft) if (total is not None and ttft is not None and total > ttft) else None
    ctoks = cached.get("completion_tokens")
    rec = records.Record(
        **base,
        status="ok",
        request=cached.get("request") or {},
        text=text,
        reasoning_text=reasoning,
        finish_reason=cached.get("finish_reason"),
        prompt_tokens=cached.get("prompt_tokens"),
        completion_tokens=ctoks,
        reasoning_tokens=cached.get("reasoning_tokens"),
        ttft_s=ttft,
        first_answer_token_s=cached.get("first_answer_token_s"),
        total_s=total,
        tokens_per_s=(ctoks / gen_s) if (ctoks and gen_s) else None,
        chars_per_s=(len(text) + len(reasoning)) / gen_s if gen_s else None,
        attempts=cached.get("attempts") or 1,
        cache_hit=hit,
        cost_est_usd=cost_est,
        cost_reported_usd=(cached.get("extra") or {}).get("cost_usd"),
    )
    rec.diagnostics = diagnose(text, rec.finish_reason, item.lang)
    rec.score = score(item, text, family=model.family, ctx=built.ctx)
    return rec


MAX_RESTARTS = 3


def _log_restart(
    run_dir: Path, model_key: str, mode: str, item_id: str, error: str | None, log: Path
) -> None:
    """Every server restart is kept: it is an environment incident for the report."""
    row = {
        "at": records.now_iso(),
        "model_key": model_key,
        "mode": mode,
        "item_id": item_id,
        "error": error,
        "server_log": str(log),
    }
    with (run_dir / "incidents.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row) + "\n")


# --- a run -------------------------------------------------------------------


def select(
    items: Iterable[Item], suites: list[str] | None, ids: list[str] | None, limit: int | None
) -> list[Item]:
    chosen = [i for i in items if (not suites or i.suite in suites) and (not ids or i.id in ids)]
    if limit:
        per: dict[str, int] = {}
        out = []
        for i in chosen:
            if per.get(i.suite, 0) < limit:
                out.append(i)
                per[i.suite] = per.get(i.suite, 0) + 1
        chosen = out
    return chosen


def run(
    cfg: Config,
    *,
    run_id: str,
    model_keys: list[str],
    modes: list[str],
    suites: list[str] | None = None,
    ids: list[str] | None = None,
    limit: int | None = None,
    allow_paid: bool = False,
) -> Path:
    models = [cfg.models[k] for k in model_keys]
    paid = [m.key for m in models if m.paid]
    if paid and not allow_paid:
        raise PermissionError(f"paid models {paid} need --allow-paid (user approval)")
    if not suites and not ids:
        # No suites named: the P0 matrix only. P1/P2 suites (long context up
        # to 1M tokens, math) run only when named, so a resumed P0 launcher
        # never picks them up.
        default = cfg.suite_defaults.get("priority", "P0")
        suites = [s for s, v in cfg.suites.items() if v.get("priority", default) == "P0"]
    items = select(load_items(), suites, ids, limit)
    if any(i.scorer == "tool_use" for i in items):
        raise ValueError("tool_use items are multi-turn: run them with `python -m t1eval tools-run`")
    run_dir = eval_home() / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    frozen = manifest()
    pricing: dict[str, Pricing] = {}
    for m in models:
        if m.paid:
            pricing[m.key] = snapshot_pricing(m.model_id, run_dir / f"pricing_{m.key}.json")
    # T1EVAL_LEDGER lets two paid runs proceed at once, each with its own
    # ledger file; the caller seeds it so the ledgers together stay under the cap.
    ledger = Path(os.environ.get("T1EVAL_LEDGER") or eval_home() / "budget.json")
    budget = Budget(cfg.run.spend_cap_usd, ledger) if paid else None
    cache = ResponseCache(eval_home() / "cache")
    manifest_path = run_dir / "manifest.json"
    meta = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    meta.setdefault("starts", []).append(
        {
            "at": records.now_iso(),
            "device": device_info(),
            "git": git_state(),
            "models": model_keys,
            "modes": modes,
            "suites": suites,
            "limit": limit,
            "n_items": len(items),
            "frozen_items": sum(1 for i in items if frozen.get(i.id) == i.sha()),
            "config": cfg.model_dump(),
        }
    )
    manifest_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    for model in models:
        for mode in modes:
            out = run_dir / f"{model.key}__{mode}.jsonl"
            done = {r.item_id for r in records.read(out) if r.status in ("ok", "gated")}
            todo = [i for i in items if i.id not in done]
            if not todo:
                continue
            srv = None

            def start_server(model: ModelCfg = model, mode: str = mode) -> server.Server:
                return server.start(
                    model.variant or "",
                    mode,
                    port=cfg.run.terminus_port,
                    distro=cfg.run.wsl_distro,
                    timeout_s=cfg.run.server_start_timeout_s,
                    extra_args=model.serve_args,
                )

            if model.backend == "terminus":
                srv = start_server()
                meta_srv = run_dir / f"server_{model.key}__{mode}.json"
                meta_srv.write_text(json.dumps(srv.manifest, indent=2), encoding="utf-8")
            try:
                provider = provider_for(model, srv)
                identity = model_identity(model, srv)
                restarts = 0
                for n, item in enumerate(todo, 1):
                    while True:
                        rec = run_item(
                            item,
                            run_id=run_id,
                            model=model,
                            mode=mode,
                            params=cfg.params(model, mode, item.suite),
                            provider=provider,
                            identity=identity,
                            frozen=frozen,
                            cache=cache,
                            budget=budget,
                            pricing=pricing.get(model.key),
                        )
                        # A dead local server is an environment failure, not a model
                        # error: log it, restart the server and retry the same item.
                        if rec.status != "error" or srv is None or server.healthy(srv.port):
                            break
                        restarts += 1
                        logger.error(
                            "llama-server down (%s); restart %d/%d", rec.error, restarts, MAX_RESTARTS
                        )
                        _log_restart(run_dir, model.key, mode, item.id, rec.error, srv.log_path)
                        if restarts > MAX_RESTARTS:
                            raise RuntimeError(f"llama-server died {restarts} times; stopping")
                        server.stop(srv, cfg.run.wsl_distro)
                        srv = start_server()
                        provider = provider_for(model, srv)
                        if model_identity(model, srv) != identity:
                            raise RuntimeError("restarted server has a different model identity")
                    records.append(out, rec)
                    logger.info(
                        "[%s %s %d/%d] %s %s %s",
                        model.key,
                        mode,
                        n,
                        len(todo),
                        item.id,
                        rec.status,
                        rec.score.get("label", ""),
                    )
                    if rec.status == "budget_stop":
                        logger.error("budget cap reached; stopping")
                        return run_dir
            finally:
                if srv is not None:
                    server.stop(srv, cfg.run.wsl_distro)
    return run_dir
