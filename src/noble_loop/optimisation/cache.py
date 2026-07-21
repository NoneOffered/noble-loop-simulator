"""Result cache keyed by model version + full input hash."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ResultCache:
    def __init__(self, study_dir: Path) -> None:
        self.study_dir = Path(study_dir)
        self.cache_dir = self.study_dir / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.cache_dir / "index.json"
        self._index: dict[str, str] = {}
        if self.index_path.is_file():
            try:
                self._index = json.loads(self.index_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                self._index = {}

    def _save_index(self) -> None:
        self.index_path.write_text(json.dumps(self._index, indent=2), encoding="utf-8")

    def get(self, input_hash: str) -> dict[str, Any] | None:
        rel = self._index.get(input_hash)
        if not rel:
            return None
        path = self.study_dir / rel
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, input_hash: str, payload: dict[str, Any]) -> Path:
        rel = f"cache/{input_hash}.json"
        path = self.study_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        self._index[input_hash] = rel
        self._save_index()
        return path

    def has(self, input_hash: str) -> bool:
        return self.get(input_hash) is not None

    def delete(self, input_hash: str) -> bool:
        """Remove one cached case by input hash. Returns True if a file was deleted."""
        rel = self._index.pop(input_hash, None)
        self._save_index()
        removed = False
        if rel:
            path = self.study_dir / rel
            if path.is_file():
                try:
                    path.unlink()
                    removed = True
                except OSError:
                    pass
        # Also try the conventional path if index was stale.
        fallback = self.cache_dir / f"{input_hash}.json"
        if fallback.is_file():
            try:
                fallback.unlink()
                removed = True
            except OSError:
                pass
        return removed

    def clear(self) -> int:
        """Delete all cached case results. Returns number of files removed."""
        n = 0
        if self.cache_dir.is_dir():
            for p in self.cache_dir.glob("*.json"):
                try:
                    p.unlink()
                    n += 1
                except OSError:
                    pass
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._index = {}
        self._save_index()
        return n
