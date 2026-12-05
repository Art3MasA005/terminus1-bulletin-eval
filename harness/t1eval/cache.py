"""Response cache keyed on the canonical request.

The key covers the model identity (for Terminus: GGUF sha256 + llama.cpp
commit), the exact messages and every generation setting. Credentials never
enter it. A cache hit is recorded as such and still counted: it is the same
request, answered once. Error responses are never cached.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def request_key(
    model_identity: dict[str, Any], messages: list[dict[str, str]], params: dict[str, Any]
) -> str:
    canon = json.dumps(
        {"model": model_identity, "messages": messages, "params": params},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
