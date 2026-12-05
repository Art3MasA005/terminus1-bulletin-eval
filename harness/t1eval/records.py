"""The raw record: one JSON line per generation (or per gated item).

Every number in the report is computed from these lines. Nothing in a record
is ever edited after it is written; a re-run writes a new run directory.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

Status = Literal["ok", "gated", "error", "budget_stop", "skipped"]


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Record(BaseModel):
    run_id: str
    suite: str
    item_id: str
    pair: str
    lang: str
    item_sha: str
    item_frozen: bool  # sha matched items/MANIFEST.sha256 at run time; False = draft, never counted
    model_key: str
    model_family: str
    model_id: str  # served identifier, e.g. "qwen/qwen3.7-flash" or "terminus1-q8"
    model_meta: dict[str, Any] = Field(default_factory=dict)  # gguf sha256, llama.cpp commit, quant
    mode: str
    status: Status
    gate_reason: str | None = None
    messages: list[dict[str, str]] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)  # as requested
    request: dict[str, Any] = Field(default_factory=dict)  # body as sent (no credentials)
    text: str = ""
    reasoning_text: str = ""
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    ttft_s: float | None = None
    first_answer_token_s: float | None = None
    total_s: float | None = None
    tokens_per_s: float | None = None
    chars_per_s: float | None = None
    attempts: int = 0
    error: str | None = None
    cache_hit: bool = False
    cost_est_usd: float | None = None
    cost_reported_usd: float | None = None
    ctx: dict[str, Any] = Field(default_factory=dict)  # block -> page map for citation scoring
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    score: dict[str, Any] = Field(default_factory=dict)
    started_at: str = Field(default_factory=now_iso)


def append(path: Path, record: Record) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(record.model_dump_json() + "\n")
        fh.flush()


def read(path: Path) -> list[Record]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(Record(**json.loads(line)))
                except json.JSONDecodeError:
                    # A line cut off by a kill mid-write: the item is simply re-run.
                    continue
    return out


def latest(recs: list[Record]) -> list[Record]:
    """One record per item: the last one written. A retried item's earlier
    error record stays in the file as history but is superseded."""
    by_item: dict[str, Record] = {}
    for r in recs:
        by_item[r.item_id] = r
    return list(by_item.values())
