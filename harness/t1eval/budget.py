"""API spend: a pricing snapshot, a worst-case pre-check, and a hard cap.

Before each paid call the worst case (prompt estimate + max_tokens at the
snapshot price) must fit under the cap, or the run stops with `budget_stop`.
After the call the provider-reported cost is booked when present, else the
estimate from measured tokens. The ledger is shared across runs: the cap is
for the whole evaluation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import httpx

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class Pricing:
    prompt_usd_per_token: float
    completion_usd_per_token: float

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return prompt_tokens * self.prompt_usd_per_token + completion_tokens * self.completion_usd_per_token


def snapshot_pricing(model_id: str, out_path: Path, *, client: httpx.Client | None = None) -> Pricing:
    """Fetch OpenRouter's public model list (no key) and save the model's entry."""
    own = client is None
    client = client or httpx.Client(timeout=30)
    try:
        resp = client.get(OPENROUTER_MODELS_URL)
        resp.raise_for_status()
        entry = next(m for m in resp.json()["data"] if m["id"] == model_id)
    finally:
        if own:
            client.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(entry, indent=2), encoding="utf-8")
    p = entry["pricing"]
    return Pricing(float(p["prompt"]), float(p["completion"]))


def estimate_prompt_tokens(messages: list[dict[str, str]]) -> int:
    """Upper-ish estimate: 1 token per 2 chars (Bangla tokenizes densely), +8 per message."""
    return sum(len(m["content"]) // 2 + 8 for m in messages)


class Budget:
    def __init__(self, cap_usd: float, ledger: Path) -> None:
        self.cap = cap_usd
        self.ledger = ledger
        self.spent = self._load()

    def _load(self) -> float:
        if not self.ledger.exists():
            return 0.0
        return float(json.loads(self.ledger.read_text(encoding="utf-8")).get("spent_usd", 0.0))

    def check(self, worst_case_usd: float) -> None:
        if self.spent + worst_case_usd > self.cap:
            raise BudgetExceeded(
                f"spent ${self.spent:.4f} + worst case ${worst_case_usd:.4f} > cap ${self.cap:.2f}"
            )

    def book(self, usd: float) -> None:
        self.spent += usd
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ledger.with_suffix(".tmp")
        tmp.write_text(json.dumps({"spent_usd": self.spent, "cap_usd": self.cap}), encoding="utf-8")
        tmp.replace(self.ledger)
