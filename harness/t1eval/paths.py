"""Where things live. Raw data, keys, caches and datasets stay outside the repo."""

from __future__ import annotations

import os
import sys
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parents[1]  # the harness folder
# The Bulletin checkout whose backend answers the RAG suites. Defaults to the
# layout inside Bulletin (eval/terminus1); set BULLETIN_REPO when the harness
# lives in its own repository.
REPO = Path(os.environ.get("BULLETIN_REPO") or EVAL_ROOT.parents[1]).resolve()
BACKEND = REPO / "backend"
ITEMS_DIR = EVAL_ROOT / "items"
CONFIG_DIR = EVAL_ROOT / "config"
RUBRICS_DIR = EVAL_ROOT / "rubrics"


def eval_home() -> Path:
    """TERMINUS_EVAL_HOME, default ~/terminus-eval. Never inside the repo."""
    home = Path(os.environ.get("TERMINUS_EVAL_HOME", Path.home() / "terminus-eval")).resolve()
    if REPO in home.parents or home == REPO:
        raise RuntimeError(f"TERMINUS_EVAL_HOME must be outside the repo: {home}")
    return home


def ensure_import_paths() -> None:
    """Make `app.*` (Bulletin backend) and `items_src` importable."""
    for p in (str(BACKEND), str(EVAL_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
