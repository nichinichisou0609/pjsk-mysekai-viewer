from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import time

import httpx

from viewer.config import load_settings
from viewer.home_layout import normalize_home_layout
from viewer.service import HomeRenderService


async def prepare(config: Path, snapshot_path: Path, site_id: int) -> None:
    total_started = time.perf_counter()
    settings = load_settings(config)
    service = HomeRenderService(settings)
    versions = service.version_resolvers["cn"].load()
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    async with httpx.AsyncClient() as client:
        masterdata_started = time.perf_counter()
        masterdata = await service.masterdata_stores["cn"].get(
            client, versions.data_version,
        )
        masterdata_ms = (time.perf_counter() - masterdata_started) * 1000
        normalize_started = time.perf_counter()
        layout = normalize_home_layout(
            snapshot,
            masterdata,
            {},
            app_version=versions.app_version,
            data_version=versions.data_version,
            asset_version=versions.asset_version,
            site_id=site_id,
        )
        normalize_ms = (time.perf_counter() - normalize_started) * 1000
        outer_started = time.perf_counter()
        outer = await service._ensure_outer_scene(
            client, layout=layout, region="cn", versions=versions,
        )
        outer_ms = (time.perf_counter() - outer_started) * 1000
        scene_started = time.perf_counter()
        scene = await service._ensure_scene(
            client,
            layout=layout,
            region="cn",
            app_version=versions.app_version,
            app_hash=versions.app_hash,
            asset_version=versions.asset_version,
            asset_hash=versions.asset_hash,
        )
        scene_ms = (time.perf_counter() - scene_started) * 1000
    print(json.dumps({
        "layout_hash": layout.layout_hash,
        "layout_size": [layout.width, layout.depth, layout.height],
        "fixture_count": len(layout.fixtures),
        "scene": str(scene.with_name("native_scene.json")),
        "outer_scene": str(outer.with_name("native_scene.json")),
        "timings_ms": {
            "masterdata": round(masterdata_ms, 3),
            "normalize": round(normalize_ms, 3),
            "outer_scene": round(outer_ms, 3),
            "user_scene": round(scene_ms, 3),
            "total": round((time.perf_counter() - total_started) * 1000, 3),
        },
    }, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--site-id", type=int, default=1)
    args = parser.parse_args()
    asyncio.run(prepare(args.config, args.snapshot, args.site_id))


if __name__ == "__main__":
    main()
