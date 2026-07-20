from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any


REQUIRED_MASTERDATA_FILES = (
    "mysekaiFixtures.json",
    "mysekaiCustomFixtures.json",
    "mysekaiRankReleases.json",
    "mysekaiSiteLevels.json",
    "mysekaiSiteLayouts.json",
    "cards.json",
)


class MasterdataUnavailable(RuntimeError):
    pass


class MasterdataStore:
    def __init__(self, root: Path, base_url: str):
        self.root = Path(root)
        self.base_url = base_url.rstrip("/")
        self._locks: dict[str, asyncio.Lock] = {}
        self._memory: dict[str, dict[str, list[dict]]] = {}

    @staticmethod
    def _safe_version(value: str) -> str:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value or "")).strip("-")
        if not safe:
            raise MasterdataUnavailable("empty data version")
        return safe

    def _version_root(self, version: str) -> Path:
        return self.root / self._safe_version(version)

    @staticmethod
    def _atomic_json(path: Path, value: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(temporary, path)

    def _load_cached(self, version: str) -> dict[str, list[dict]] | None:
        root = self._version_root(version)
        result: dict[str, list[dict]] = {}
        try:
            for filename in REQUIRED_MASTERDATA_FILES:
                value = json.loads((root / filename).read_text(encoding="utf-8"))
                if not isinstance(value, list):
                    return None
                result[filename] = value
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None
        return result

    async def get(self, client: Any, version: str) -> dict[str, list[dict]]:
        if version in self._memory:
            return self._memory[version]
        cached = self._load_cached(version)
        if cached is not None:
            self._memory[version] = cached
            return cached
        lock = self._locks.setdefault(version, asyncio.Lock())
        async with lock:
            cached = self._load_cached(version)
            if cached is not None:
                self._memory[version] = cached
                return cached
            async def fetch(filename: str) -> tuple[str, list[dict]]:
                try:
                    response = await client.get(
                        f"{self.base_url}/{filename}", timeout=45
                    )
                    response.raise_for_status()
                    value = response.json()
                except Exception as exc:
                    raise MasterdataUnavailable(
                        f"cannot download {filename}: {exc}"
                    ) from exc
                if not isinstance(value, list):
                    raise MasterdataUnavailable(f"{filename} is not a JSON array")
                return filename, value

            rows = await asyncio.gather(*(fetch(name) for name in REQUIRED_MASTERDATA_FILES))
            result = dict(rows)
            root = self._version_root(version)
            for filename, value in result.items():
                await asyncio.to_thread(self._atomic_json, root / filename, value)
            self._memory[version] = result
            return result
