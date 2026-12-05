"""Production retrieval, run once per `retrieved` item and cached.

Mirrors api/chat.py exactly for a question with no history: retrieve() with
the item's role on the live institution, then plan_answer() on the condensed
query and its finalists. The plan (messages or the gate's fallback) is saved
to $TERMINUS_EVAL_HOME/contexts/<item_id>.json and replayed unchanged for
every model, so all models see byte-identical prompts.

Cost: with no history condense() makes no call; with the default Strategy A
there is no query translation. That leaves one embedding call per question
(OpenRouter, the index's embedding model). Recorded per item.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.db.connection import connect
from app.generate.answer import plan_answer
from app.providers.openrouter import OpenRouterProvider
from app.retrieve.pipeline import retrieve
from t1eval.build_items import load_items
from t1eval.items import Item
from t1eval.messages import contexts_dir
from t1eval.records import now_iso

logger = logging.getLogger(__name__)


def _filenames(conn, doc_ids: set[str]) -> dict[str, str]:
    if not doc_ids:
        return {}
    with conn.cursor() as cur:
        cur.execute("select id::text, filename from documents where id::text = any(%s)", (list(doc_ids),))
        return dict(cur.fetchall())


def build_one(conn, item: Item, *, institution_id: str, provider, settings) -> dict[str, Any]:
    result = retrieve(
        conn,
        question=item.question,
        institution_id=institution_id,
        role=item.expect.get("role", "student"),
        provider=provider,
        history=None,
        settings=settings,
    )
    plan = plan_answer(
        result.query.text,
        result.finalists,
        query_lang=result.query.lang,
        dense_scores=result.dense_scores,
        settings=settings,
    )
    names = _filenames(conn, {c.doc_id for c in result.finalists})
    return {
        "item_id": item.id,
        "item_sha": item.sha(),
        "built_at": now_iso(),
        "question": item.question,
        "query": result.query.text,
        "query_lang": result.query.lang,
        "strategy": result.strategy,
        "retrieval_errors": result.errors,
        "finalists": [
            {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "page_no": c.page_no, "score": c.score}
            for c in result.finalists
        ],
        "grounded": plan.grounded,
        "reason": plan.reason,
        "response_status": getattr(plan, "response_status", None),
        "fallback_text": plan.fallback_text or "",
        "messages": [{"role": m.role, "content": m.content} for m in plan.messages],
        # Block n -> (filename, page) for citation scoring against gold pages.
        "block_pages": (
            [[names.get(c.doc_id, c.doc_id), c.page_no] for c in plan.citations] if plan.grounded else []
        ),
    }


def build_all(*, institution_id: str, ids: list[str] | None = None, force: bool = False) -> Path:
    settings = get_settings()
    provider = OpenRouterProvider(settings)
    out_dir = contexts_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    items = [i for i in load_items() if i.style == "retrieved" and (not ids or i.id in ids)]
    meta = {
        "built_at": now_iso(),
        "institution_id": institution_id,
        "embedding_model": getattr(settings, "embedding_model", None),
        "cross_lingual_strategy": settings.cross_lingual_strategy,
        "rerank_top_k": settings.rerank_top_k,
        "n_items": len(items),
    }
    with connect(settings) as conn:
        for n, item in enumerate(items, 1):
            path = out_dir / f"{item.id}.json"
            if path.exists() and not force:
                cached = json.loads(path.read_text(encoding="utf-8"))
                if cached.get("item_sha") == item.sha():
                    continue
            plan = build_one(conn, item, institution_id=institution_id, provider=provider, settings=settings)
            path.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
            logger.info("[%d/%d] %s grounded=%s %s", n, len(items), item.id, plan["grounded"], plan["reason"])
    (out_dir / "_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir
