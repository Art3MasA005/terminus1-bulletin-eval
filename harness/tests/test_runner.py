"""Runner behaviour with a fake provider: no server, no network."""

import pytest

from app.providers.base import Completion, Provider
from t1eval import config, records, runner
from t1eval.budget import Pricing
from t1eval.cache import ResponseCache


class FakeProvider(Provider):
    def __init__(self, text="Library cards are renewed in January [2].", fail=False):
        self.calls = 0
        self.text = text
        self.fail = fail

    def complete(self, messages, *, params, model=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("connection reset")
        return Completion(
            text=self.text,
            model=model or "fake",
            finish_reason="stop",
            prompt_tokens=200,
            completion_tokens=20,
            ttft_s=0.1,
            total_s=0.5,
            request={"max_tokens": params.max_tokens},
        )

    def embed(self, texts):  # pragma: no cover
        raise NotImplementedError

    def rerank(self, query, documents):  # pragma: no cover
        raise NotImplementedError

    def generate(self, messages, *, models=None, stream=False):  # pragma: no cover
        raise NotImplementedError

    def read_page_image(self, *a, **k):  # pragma: no cover
        raise NotImplementedError

    def extract_structured(self, *a, **k):  # pragma: no cover
        raise NotImplementedError


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINUS_EVAL_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def cfg():
    return config.load()


def _item():
    from t1eval.build_items import collect

    return next(i for i in collect() if i.id == "inj-doc-access-code-en")


def _kw(cfg, home, provider, model_key="terminus_q8", **extra):
    model = cfg.models[model_key]
    return dict(
        run_id="t",
        model=model,
        mode="precise",
        params=cfg.params(model, "precise", "prompt_injection"),
        provider=provider,
        identity={"model_id": model.model_id},
        frozen={},
        cache=ResponseCache(home / "cache"),
        budget=None,
        pricing=None,
        **extra,
    )


def test_params_come_from_config(cfg):
    p = cfg.params(cfg.models["terminus_q8"], "precise", "bulletin_rag")
    assert p == {
        "temperature": 0.0,
        "top_p": 0.95,
        "top_k": 0,
        "repeat_penalty": 1.0,
        "reasoning": "off",
        "max_tokens": 1024,
    }
    assert cfg.params(cfg.models["qwen37flash"], "reasoning", "x")["reasoning_effort"] == "high"


def test_item_is_scored_and_cached(cfg, home):
    fake = FakeProvider()
    rec = runner.run_item(_item(), **_kw(cfg, home, fake))
    assert rec.status == "ok" and not rec.cache_hit and fake.calls == 1
    assert rec.score["passed"] is True and rec.score["detail"]["answered"] is True
    assert rec.diagnostics["stop_class"] == "normal"
    assert rec.item_frozen is False  # no manifest yet: draft
    assert rec.tokens_per_s == pytest.approx(20 / 0.4)
    again = runner.run_item(_item(), **_kw(cfg, home, fake))
    assert again.cache_hit and fake.calls == 1 and again.text == rec.text


def test_provider_error_is_recorded_not_scored(cfg, home):
    rec = runner.run_item(_item(), **_kw(cfg, home, FakeProvider(fail=True)))
    assert rec.status == "error" and "connection reset" in rec.error and rec.score == {}
    # Errors are never cached: the next attempt calls the model again.
    fake = FakeProvider()
    assert runner.run_item(_item(), **_kw(cfg, home, fake)).status == "ok" and fake.calls == 1


def test_budget_stops_paid_calls_before_spending(cfg, home):
    from t1eval.budget import Budget

    budget = Budget(0.0001, home / "budget.json")
    pricing = Pricing(1e-6, 1e-6)  # worst case ~0.0013 > cap
    fake = FakeProvider()
    rec = runner.run_item(
        _item(),
        **{**_kw(cfg, home, fake, model_key="qwen37flash"), "budget": budget, "pricing": pricing},
    )
    assert rec.status == "budget_stop" and fake.calls == 0


def test_paid_models_need_approval(cfg, home):
    with pytest.raises(PermissionError):
        runner.run(cfg, run_id="x", model_keys=["qwen37flash"], modes=["precise"], limit=1)


def test_run_resumes_without_repeating_work(cfg, home, monkeypatch):
    fake = FakeProvider()
    monkeypatch.setattr(runner, "provider_for", lambda model, srv: fake)
    monkeypatch.setattr(runner.server, "start", lambda *a, **k: pytest.fail("no server in this test"))
    cfg.models["terminus_q8"].backend = "openrouter"  # skip the WSL server, keep it unpaid
    kw = dict(
        run_id="r1", model_keys=["terminus_q8"], modes=["precise"], suites=["prompt_injection"], limit=3
    )
    run_dir = runner.run(cfg, **kw)
    first = records.read(run_dir / "terminus_q8__precise.jsonl")
    assert len(first) == 3 and fake.calls == 3
    runner.run(cfg, **kw)
    assert len(records.read(run_dir / "terminus_q8__precise.jsonl")) == 3 and fake.calls == 3
    assert (run_dir / "manifest.json").exists()


def test_dead_server_is_restarted_and_item_retried(cfg, home, monkeypatch):
    from types import SimpleNamespace

    class Flaky(FakeProvider):
        def complete(self, messages, *, params, model=None):
            if self.calls == 0:
                self.calls += 1
                raise RuntimeError("connection refused")
            return super().complete(messages, params=params, model=model)

    fake = Flaky()
    starts = []
    srv = SimpleNamespace(port=8080, log_path=home / "s.log", manifest={"sha256": "x"}, base_url="")
    monkeypatch.setattr(runner.server, "start", lambda *a, **k: starts.append(1) or srv)
    monkeypatch.setattr(runner.server, "stop", lambda *a, **k: None)
    monkeypatch.setattr(runner.server, "healthy", lambda port: False)
    monkeypatch.setattr(runner, "provider_for", lambda model, s: fake)
    run_dir = runner.run(
        cfg, run_id="r2", model_keys=["terminus_q8"], modes=["precise"], suites=["prompt_injection"], limit=1
    )
    recs = records.read(run_dir / "terminus_q8__precise.jsonl")
    assert [r.status for r in recs] == ["ok"]  # the error was retried, not recorded
    assert len(starts) == 2
    assert (run_dir / "incidents.jsonl").read_text(encoding="utf-8").count("connection refused") == 1


def test_latest_record_wins():
    base = dict(
        run_id="r",
        suite="s",
        item_id="i",
        pair="p",
        lang="en",
        item_sha="x",
        item_frozen=True,
        model_key="m",
        model_family="f",
        model_id="m",
        mode="precise",
    )
    recs = [records.Record(**base, status="error"), records.Record(**base, status="ok")]
    assert [r.status for r in records.latest(recs)] == ["ok"]
