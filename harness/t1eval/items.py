"""Evaluation items: the schema every suite shares, and the builder.

Custom items are authored as Python data in `items_src/` (one module per
suite, English and Bangla side by side so a reviewer sees both at once) and
compiled to `items/<suite>.jsonl` plus `items/REVIEW.md`. After the user
approves them, `items/MANIFEST.sha256` freezes each item's hash; a run whose
item no longer matches the manifest is marked draft and never counted.

Item styles:
  rag    Bulletin's production answer prompt (generate/answer.py) over the
         item's documents, built with the production build_context().
  plain  one fixed neutral system prompt (PLAIN_SYSTEM), identical for all models.
  none   no system prompt at all (identity questions, per the vendor guide).
  custom an item-specific system prompt.
  retrieved  Bulletin's production answer prompt over contexts produced by the
         production retrieval pipeline (run once, cached, replayed for every
         model: contexts.py). Questions whose plan is not grounded (floor gate
         or exam-term clarification) make no LLM call for any model.
  haystack   long-context needle retrieval (longctx.py): the prompt is built
         at run time from a cached haystack; the item holds parameters only.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field

Lang = Literal["en", "bn", "hi", "banglish", "mixed"]
Style = Literal["rag", "plain", "none", "custom", "retrieved", "haystack"]
Grading = Literal["programmatic", "model", "both"]

PLAIN_SYSTEM = "You are a helpful assistant. Answer clearly and concisely."


class Doc(BaseModel):
    title: str
    text: str
    page: int = 1


class Item(BaseModel):
    id: str
    pair: str  # the id shared by the English and Bangla versions of one item
    suite: str
    kind: str
    lang: Lang
    style: Style
    question: str
    docs: list[Doc] = Field(default_factory=list)
    system: str | None = None  # only for style == "custom"
    scorer: str
    expect: dict[str, Any] = Field(default_factory=dict)
    grading: Grading = "programmatic"
    notes: str = ""

    def sha(self) -> str:
        """Content hash: any edit to an item changes it."""
        payload = json.dumps(self.model_dump(), ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pair_items(
    *,
    pair: str,
    suite: str,
    kind: str,
    style: Style,
    scorer: str,
    en: dict[str, Any],
    bn: dict[str, Any],
    grading: Grading = "programmatic",
    notes: str = "",
) -> list[Item]:
    """An English and a Bangla item that test the same thing."""
    out = []
    for lang, spec in (("en", en), ("bn", bn)):
        out.append(
            Item(
                id=f"{pair}-{lang}",
                pair=pair,
                suite=suite,
                kind=kind,
                lang=lang,  # type: ignore[arg-type]
                style=style,
                scorer=scorer,
                grading=grading,
                notes=notes,
                question=spec["q"],
                docs=[Doc(**d) if isinstance(d, dict) else d for d in spec.get("docs", [])],
                system=spec.get("system"),
                expect=spec.get("expect", {}),
            )
        )
    return out
