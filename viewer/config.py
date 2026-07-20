from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

import yaml

from viewer import PROJECT_ROOT


DEFAULT_MASTERDATA_BASE_URL = (
    "https://raw.githubusercontent.com/kotori8823/"
    "sekai-sc-master-db/refs/heads/master/"
)

DEFAULT_ASSET_VERSION_URL = ""
DEFAULT_ASSET_INFO_URL = ""
DEFAULT_ASSET_BUNDLE_URL = ""
DEFAULT_TARGET_HOME_URL = ""


@dataclass(frozen=True, slots=True)
class RegionSettings:
    version_file: Path
    masterdata_base_url: str
    asset_provider: str
    asset_version_url: str
    asset_app_info_url: str
    asset_info_url: str
    asset_bundle_url: str
    asset_secondary_bundle_url: str
    asset_os: str
    asset_cookie: str
    asset_cookie_bootstrap_url: str
    asset_cookie_refresh_margin_seconds: int


@dataclass(frozen=True, slots=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8810
    public_base_url: str = ""
    data_root: Path = PROJECT_ROOT / "data"
    game_api_target_home_url: str = DEFAULT_TARGET_HOME_URL
    version_file: Path = PROJECT_ROOT / "data" / "appHash" / "cn" / "appHash.json"
    masterdata_base_url: str = DEFAULT_MASTERDATA_BASE_URL
    asset_version_url: str = DEFAULT_ASSET_VERSION_URL
    asset_info_url: str = DEFAULT_ASSET_INFO_URL
    asset_bundle_url: str = DEFAULT_ASSET_BUNDLE_URL
    asset_aes_key: bytes = b""
    asset_aes_iv: bytes = b""
    asset_download_concurrency: int = 8
    asset_retry_attempts: int = 4
    asset_retry_initial_backoff_ms: int = 1000
    asset_retry_max_backoff_ms: int = 4000
    asset_download_chunk_size: int = 262144
    regions: Mapping[str, RegionSettings] = field(default_factory=dict)
    renderer_timeout_seconds: float = 240.0
    renderer_workers: int = 3
    renderer_max_jobs: int = 3
    renderer_two_frame_pipeline: bool = True
    indoor_render_size: int = 960
    indoor_output_size: int = 720
    static_render_size: int = 1920
    static_output_size: int = 3840
    static_jpeg_quality: int = 90
    outer_prerender: bool = True
    outer_prerender_regions: tuple[str, ...] = ("cn", "jp")
    outer_frame_cache_compression_level: int = 3
    native_renderer_binary: Path = PROJECT_ROOT / "native-renderer" / "target" / "release" / "pjsk-mysekai-raster"
    error_cache_seconds: float = 60.0

    def region(self, name: str) -> RegionSettings:
        if name not in self.regions:
            raise ValueError(f"Unknown region: {name}")
        return self.regions[name]


def _nested(value: dict[str, Any], *keys: str, default: Any = None) -> Any:
    current: Any = value
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key)
    return default if current is None else current


def _region_names(raw: dict[str, Any]) -> set[str]:
    names = {"cn"}
    for section in ("versions", "masterdata", "assets"):
        values = raw.get(section)
        if not isinstance(values, dict):
            continue
        names.update(
            name
            for name, value in values.items()
            if isinstance(value, dict) and name not in {"cdn", "common"}
        )
    return names


def _region_value(
    raw: dict[str, Any], section: str, region: str, key: str, default: Any,
) -> Any:
    nested = _nested(raw, section, region, key, default=None)
    if nested is not None:
        return nested
    if region == "cn":
        legacy_section = "cdn" if section == "assets" else None
        if legacy_section is not None:
            return _nested(raw, section, legacy_section, key, default=default)
        return _nested(raw, section, key, default=default)
    return default


def _rstrip_url(value: Any) -> str:
    return str(value).rstrip("/")


def _masterdata_url(value: Any) -> str:
    return _rstrip_url(value) + "/"


def _required_aes_value(raw: dict[str, Any], key: str) -> bytes:
    value = str(_nested(raw, "assets", "common", key, default=""))
    encoded = value.encode("utf-8")
    if len(encoded) != 16:
        raise ValueError(f"assets.common.{key} must be exactly 16 UTF-8 bytes")
    return encoded


def _load_regions(raw: dict[str, Any]) -> dict[str, RegionSettings]:
    regions: dict[str, RegionSettings] = {}
    for name in _region_names(raw):
        provider_default = "colorful_palette" if name == "jp" else "nuverse"
        regions[name] = RegionSettings(
            version_file=Path(_region_value(
                raw,
                "versions",
                name,
                "file",
                str(PROJECT_ROOT / "data" / "appHash" / name / "appHash.json"),
            )).resolve(),
            masterdata_base_url=_masterdata_url(_region_value(
                raw, "masterdata", name, "base_url", DEFAULT_MASTERDATA_BASE_URL,
            )),
            asset_provider=str(_region_value(
                raw, "assets", name, "provider", provider_default,
            )).strip(),
            asset_version_url=_rstrip_url(_region_value(
                raw, "assets", name, "version_url", DEFAULT_ASSET_VERSION_URL,
            )),
            asset_app_info_url=_rstrip_url(_region_value(raw, "assets", name, "app_info_url", "")),
            asset_info_url=_rstrip_url(_region_value(
                raw, "assets", name, "info_url", DEFAULT_ASSET_INFO_URL,
            )),
            asset_bundle_url=_rstrip_url(_region_value(
                raw, "assets", name, "bundle_url", DEFAULT_ASSET_BUNDLE_URL,
            )),
            asset_secondary_bundle_url=_rstrip_url(_region_value(
                raw, "assets", name, "secondary_bundle_url", "",
            )),
            asset_os=str(_region_value(raw, "assets", name, "os", "")).strip(),
            asset_cookie=os.getenv(
                f"PJSK_VIEWER_{name.upper()}_ASSET_COOKIE",
                str(_region_value(raw, "assets", name, "cookie", "")),
            ).strip(),
            asset_cookie_bootstrap_url=_rstrip_url(_region_value(
                raw, "assets", name, "cookie_bootstrap_url", "",
            )),
            asset_cookie_refresh_margin_seconds=max(0, int(_region_value(
                raw, "assets", name, "cookie_refresh_margin_seconds", 300,
            ))),
        )
    return regions


def load_settings(path: Path | None = None) -> Settings:
    config_path = path or PROJECT_ROOT / "config.yaml"
    raw: dict[str, Any] = {}
    if config_path.is_file():
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded
    regions = _load_regions(raw)
    cn_region = replace(
        regions["cn"],
        version_file=Path(os.getenv(
            "PJSK_VIEWER_VERSION_FILE", str(regions["cn"].version_file),
        )).resolve(),
        masterdata_base_url=_masterdata_url(os.getenv(
            "PJSK_VIEWER_MASTERDATA_URL", regions["cn"].masterdata_base_url,
        )),
    )
    regions["cn"] = cn_region
    static_render_size = max(256, min(1920, int(_nested(
        raw, "renderer", "static_render_size", default=1920,
    ))))
    static_output_size = max(512, min(3840, int(_nested(
        raw, "renderer", "static_output_size", default=3840,
    ))))
    if static_output_size != static_render_size * 2:
        raise ValueError("renderer.static_output_size must equal static_render_size * 2")
    return Settings(
        host=os.getenv("PJSK_VIEWER_HOST", _nested(raw, "server", "host", default="127.0.0.1")),
        port=int(os.getenv("PJSK_VIEWER_PORT", _nested(raw, "server", "port", default=8810))),
        public_base_url=os.getenv(
            "PJSK_VIEWER_PUBLIC_URL",
            _nested(raw, "server", "public_base_url", default=""),
        ).rstrip("/"),
        data_root=Path(os.getenv("PJSK_VIEWER_DATA_ROOT", _nested(raw, "paths", "data_root", default=str(PROJECT_ROOT / "data")))).resolve(),
        game_api_target_home_url=os.getenv(
            "PJSK_VIEWER_GAME_API_TARGET_HOME_URL",
            _nested(
                raw,
                "game_api",
                "target_home_url",
                default=DEFAULT_TARGET_HOME_URL,
            ),
        ),
        version_file=cn_region.version_file,
        masterdata_base_url=cn_region.masterdata_base_url,
        asset_version_url=cn_region.asset_version_url,
        asset_info_url=cn_region.asset_info_url,
        asset_bundle_url=cn_region.asset_bundle_url,
        asset_aes_key=_required_aes_value(raw, "aes_key"),
        asset_aes_iv=_required_aes_value(raw, "aes_iv"),
        asset_download_concurrency=max(1, int(_nested(
            raw, "assets", "common", "download_concurrency", default=8,
        ))),
        asset_retry_attempts=max(1, int(_nested(
            raw, "assets", "common", "retry_attempts", default=4,
        ))),
        asset_retry_initial_backoff_ms=max(0, int(_nested(
            raw, "assets", "common", "retry_initial_backoff_ms", default=1000,
        ))),
        asset_retry_max_backoff_ms=max(0, int(_nested(
            raw, "assets", "common", "retry_max_backoff_ms", default=4000,
        ))),
        asset_download_chunk_size=max(4096, int(_nested(
            raw, "assets", "common", "chunk_size", default=262144,
        ))),
        regions=regions,
        renderer_timeout_seconds=float(_nested(raw, "renderer", "timeout_seconds", default=240.0)),
        renderer_workers=max(1, min(3, int(os.getenv(
            "PJSK_VIEWER_RENDER_WORKERS",
            _nested(raw, "renderer", "workers", default=3),
        )))),
        renderer_max_jobs=max(1, min(3, int(os.getenv(
            "PJSK_VIEWER_RENDER_MAX_JOBS",
            _nested(raw, "renderer", "max_jobs", default=3),
        )))),
        renderer_two_frame_pipeline=str(os.getenv(
            "PJSK_VIEWER_TWO_FRAME_PIPELINE",
            _nested(raw, "renderer", "two_frame_pipeline", default=True),
        )).lower() in {"1", "true", "yes", "on"},
        indoor_render_size=max(256, min(1920, int(_nested(
            raw, "renderer", "indoor_render_size", default=960,
        )))),
        indoor_output_size=max(256, min(1920, int(_nested(
            raw, "renderer", "indoor_output_size", default=720,
        )))),
        static_render_size=static_render_size,
        static_output_size=static_output_size,
        static_jpeg_quality=max(1, min(100, int(_nested(
            raw, "renderer", "static_jpeg_quality", default=90,
        )))),
        outer_prerender=str(_nested(
            raw, "renderer", "outer_prerender", default=True,
        )).lower() in {"1", "true", "yes", "on"},
        outer_prerender_regions=tuple(
            str(value).strip().lower()
            for value in (_nested(
                raw,
                "renderer",
                "outer_prerender_regions",
                default=["cn", "jp"],
            ) or ())
            if str(value).strip().lower() in regions
        ),
        outer_frame_cache_compression_level=max(-7, min(22, int(_nested(
            raw,
            "renderer",
            "outer_frame_cache_compression_level",
            default=3,
        )))),
        native_renderer_binary=Path(os.getenv(
            "PJSK_VIEWER_NATIVE_RENDERER",
            _nested(
                raw,
                "renderer",
                "native_binary",
                default=str(PROJECT_ROOT / "native-renderer" / "target" / "release" / "pjsk-mysekai-raster"),
            ),
        )).resolve(),
        error_cache_seconds=float(_nested(raw, "renderer", "error_cache_seconds", default=60.0)),
    )
