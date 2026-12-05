import pytest

from t1eval.budget import Budget, BudgetExceeded, Pricing, estimate_prompt_tokens
from t1eval.cache import ResponseCache, request_key

MSG = [{"role": "user", "content": "hi"}]


def test_request_key_is_stable_and_sensitive():
    model = {"id": "terminus1-q8", "gguf_sha256": "abc"}
    k1 = request_key(model, MSG, {"temperature": 0})
    assert k1 == request_key(dict(reversed(list(model.items()))), MSG, {"temperature": 0})
    assert k1 != request_key(model, MSG, {"temperature": 0.3})
    assert k1 != request_key({**model, "gguf_sha256": "def"}, MSG, {"temperature": 0})


def test_cache_roundtrip(tmp_path):
    cache = ResponseCache(tmp_path)
    assert cache.get("ab" * 32) is None
    cache.put("ab" * 32, {"text": "পরীক্ষা"})
    assert cache.get("ab" * 32) == {"text": "পরীক্ষা"}


def test_budget_stops_before_the_cap(tmp_path):
    ledger = tmp_path / "budget.json"
    budget = Budget(1.0, ledger)
    budget.check(0.6)
    budget.book(0.6)
    with pytest.raises(BudgetExceeded):
        budget.check(0.5)
    budget.check(0.4)
    # The ledger survives a restart: the cap is for the whole evaluation.
    assert Budget(1.0, ledger).spent == pytest.approx(0.6)


def test_pricing_and_estimate():
    p = Pricing(prompt_usd_per_token=0.03e-6, completion_usd_per_token=0.13e-6)
    assert p.cost(1_000_000, 1_000_000) == pytest.approx(0.16)
    assert estimate_prompt_tokens([{"role": "user", "content": "x" * 100}]) == 58
