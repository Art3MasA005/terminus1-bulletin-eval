"""Typed view of config/*.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

from t1eval.paths import CONFIG_DIR


class ModelCfg(BaseModel):
    key: str
    family: str
    backend: Literal["openrouter", "terminus"]
    model_id: str
    variant: str | None = None
    paid: bool = False
    # Extra serve.sh flags, e.g. ["--build", "build", "--ngl", "0"] for CPU-only.
    serve_args: list[str] = []
    # Read timeout for the local server (long prompts process for minutes).
    timeout_s: float | None = None


class RunCfg(BaseModel):
    spend_cap_usd: float
    bootstrap_n: int
    seed: int
    terminus_port: int
    server_start_timeout_s: float
    wsl_distro: str


class Config(BaseModel):
    models: dict[str, ModelCfg]
    modes: dict[str, dict[str, dict[str, Any]]]
    suites: dict[str, dict[str, Any]]
    suite_defaults: dict[str, Any]
    run: RunCfg

    def params(self, model: ModelCfg, mode: str, suite: str) -> dict[str, Any]:
        base = dict(self.modes[mode][model.family])
        limits = {**self.suite_defaults["max_tokens"], **self.suites.get(suite, {}).get("max_tokens", {})}
        base["max_tokens"] = limits[mode]
        return base


def _yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load(config_dir: Path = CONFIG_DIR) -> Config:
    models = {k: ModelCfg(key=k, **v) for k, v in _yaml(config_dir / "models.yaml").items()}
    suites = _yaml(config_dir / "suites.yaml")
    return Config(
        models=models,
        modes=_yaml(config_dir / "modes.yaml"),
        suites={k: (v or {}) for k, v in suites["suites"].items()},
        suite_defaults=suites["defaults"],
        run=RunCfg(**_yaml(config_dir / "run.yaml")),
    )
