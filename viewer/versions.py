from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


class VersionUnavailable(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class VersionInfo:
    app_version: str
    data_version: str
    asset_version: str
    app_hash: str = ""
    asset_hash: str = ""


class VersionResolver:
    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> VersionInfo:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise VersionUnavailable(f"cannot read version file {self.path}: {exc}") from exc
        result = VersionInfo(
            app_version=str(value.get("appVersion") or value.get("app_version") or ""),
            data_version=str(value.get("dataVersion") or value.get("data_version") or ""),
            asset_version=str(value.get("assetVersion") or value.get("asset_version") or ""),
            app_hash=str(
                value.get("appHash")
                or value.get("clientAppHash")
                or value.get("app_hash")
                or ""
            ),
            asset_hash=str(
                value.get("assetHash")
                or value.get("asset_hash")
                or ""
            ),
        )
        if not all((result.app_version, result.data_version, result.asset_version)):
            raise VersionUnavailable(f"version file is incomplete: {self.path}")
        return result
