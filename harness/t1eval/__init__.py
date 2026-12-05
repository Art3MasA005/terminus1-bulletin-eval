"""Terminus 1 evaluation harness. Run from the harness folder: python -m t1eval <command>.

Importing the package puts the Bulletin backend (`app.*`) and `items_src` on
sys.path, so module import order never matters.
"""

from t1eval.paths import ensure_import_paths

ensure_import_paths()
