from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def sanitize_snapshot(snapshot: dict[str, Any], site_id: int) -> dict[str, Any]:
    sites = snapshot.get("userMysekaiSiteHousingLayouts") or []
    site = next(
        (row for row in sites if int(row.get("mysekaiSiteId") or 0) == site_id),
        None,
    )
    if not isinstance(site, dict):
        raise ValueError(f"snapshot does not contain MySekai site {site_id}")

    layouts = site.get("mysekaiSiteHousingLayouts") or []
    fixture_rows = [
        fixture
        for layout in layouts
        for fixture in (layout.get("mysekaiFixtures") or [])
    ]
    original_ids = sorted({str(row.get("mysekaiUniqueId") or "") for row in fixture_rows})
    if "" in original_ids or len(original_ids) != len(fixture_rows):
        raise ValueError("fixture unique IDs must be present and unique")
    anonymized_ids = {
        value: f"fixture-{index:04d}"
        for index, value in enumerate(original_ids, start=1)
    }

    sanitized_layouts: list[dict[str, Any]] = []
    for layout in layouts:
        unexpected = [
            key
            for key, value in layout.items()
            if key.startswith("mysekai")
            and key not in {"mysekaiLayoutType", "mysekaiFixtures"}
            and value
        ]
        if unexpected:
            raise ValueError(
                "custom fixture arrays require an explicit privacy review: "
                + ", ".join(sorted(unexpected))
            )
        fixtures = []
        for row in layout.get("mysekaiFixtures") or []:
            position = row.get("position") or {}
            fixtures.append({
                "mysekaiUniqueId": anonymized_ids[str(row["mysekaiUniqueId"])],
                "mysekaiFixtureId": int(row.get("mysekaiFixtureId") or 0),
                "textureId": int(row.get("textureId") or 0),
                "position": {
                    "x": position.get("x", 0),
                    "y": position.get("y", 0),
                    "z": position.get("z", 0),
                },
                "rotation": row.get("rotation", 0),
            })
        sanitized_layouts.append({
            "mysekaiLayoutType": str(layout.get("mysekaiLayoutType") or ""),
            "mysekaiFixtures": fixtures,
        })

    appearances = []
    for row in site.get("mysekaiFixtureSurfaceAppearances") or []:
        appearances.append({
            "mysekaiFixtureSurfaceAppearanceType": str(
                row.get("mysekaiFixtureSurfaceAppearanceType") or ""
            ),
            "mysekaiFixtureId": int(row.get("mysekaiFixtureId") or 0),
            "textureId": int(row.get("textureId") or 0),
        })

    return {
        "mysekaiRank": int(snapshot.get("mysekaiRank") or 1),
        "userMysekaiSiteHousingLayouts": [{
            "mysekaiSiteId": site_id,
            "mysekaiSiteHousingLayouts": sanitized_layouts,
            "mysekaiFixtureSurfaceAppearances": appearances,
        }],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--site-id", type=int, default=1)
    args = parser.parse_args()

    snapshot = json.loads(args.input.read_text(encoding="utf-8"))
    sanitized = sanitize_snapshot(snapshot, args.site_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(sanitized, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
