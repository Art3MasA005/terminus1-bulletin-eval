import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BULLETIN = Path(os.environ.get("BULLETIN_REPO") or ROOT.parents[1])
for p in (ROOT, BULLETIN / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
