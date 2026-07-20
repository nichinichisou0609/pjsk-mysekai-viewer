from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping


HOME_API_SITE_ID = 1
HOME_SITE_IDS = {"outside": 1, "1f": 2, "2f": 3, "3f": 4}
HOME_LAYOUT_SCHEMA_VERSION = 5
HOME_RENDERER_VERSION = 49
HOME_LAYOUT_TYPES = (
    "floor",
    "rug",
    "road",
    "wall_left",
    "wall_right",
    "wall_front",
    "wall_back",
)
HOME_CUSTOM_ARRAYS = (
    "mysekaiCanvases",
    "mysekaiGrowingPlants",
    "mysekaiCustomFixtureCollections",
    "mysekaiCustomFixturePenlights",
    "mysekaiCustomFixtureHonors",
    "mysekaiCustomFixtureBondsHonors",
    "mysekaiCustomFixtureRecordJackets",
    "mysekaiCustomFixturePhotos",
)


@dataclass(frozen=True, slots=True)
class HomeFixturePlacement:
    unique_id: str
    fixture_id: int
    asset_name: str
    layout_type: str
    fixture_type: str
    handle_type: str
    texture_id: int
    x: float
    y: float
    z: float
    rotation_y: float
    grid_width: float = 1.0
    grid_depth: float = 1.0
    grid_height: float = 1.0
    put_type: str = ""
    custom_kind: str = ""
    custom_data: tuple[tuple[str, Any], ...] = ()
    display_asset_name: str = ""
    display_trained: bool = False


@dataclass(frozen=True, slots=True)
class HomeLayout:
    layout_hash: str
    site_id: int
    rank: int
    site_level_id: int
    site_level: int
    width: float
    depth: float
    height: float
    fixtures: tuple[HomeFixturePlacement, ...]
    surface_appearances: tuple[tuple[str, int, int, str], ...]
    version_envelope: tuple[tuple[str, str | int], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rank(snapshot: Mapping[str, Any], suite: Mapping[str, Any]) -> int:
    updated = snapshot.get("updatedResources") or snapshot
    candidates = (
        snapshot.get("mysekaiRank"),
        (updated.get("userMysekaiGamedata") or {}).get("mysekaiRank"),
        suite.get("mysekaiRank"),
        (suite.get("userMysekaiGamedata") or {}).get("mysekaiRank"),
        (suite.get("userGamedata") or {}).get("mysekaiRank"),
    )
    return max(1, next((int(value) for value in candidates if value is not None), 1))


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return tuple(
            (str(key), _freeze_json(item))
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    if isinstance(value, float):
        return round(value, 6)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _positive_dimension(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 1.0
    return number if math.isfinite(number) and number > 0.0 else 1.0


def _site_level(
    rank: int,
    masterdata: Mapping[str, list[dict]],
    site_id: int,
) -> tuple[int, int, float, float, float]:
    unlocked = {
        int(row.get("externalId") or 0)
        for row in masterdata.get("mysekaiRankReleases.json", [])
        if row.get("mysekaiRankRelaseType") == "mysekai_site_level"
        and int(row.get("mysekaiRank") or 0) <= rank
    }
    levels = sorted(
        (
            row
            for row in masterdata.get("mysekaiSiteLevels.json", [])
            if int(row.get("mysekaiSiteId") or 0) == site_id
            and int(row.get("id") or 0) in unlocked
        ),
        key=lambda row: int(row.get("level") or 0),
        reverse=True,
    )
    selected = levels[0] if levels else {"id": 0, "level": 1}
    level_id = int(selected.get("id") or 0)
    floor = next(
        (
            row
            for row in masterdata.get("mysekaiSiteLayouts.json", [])
            if int(row.get("mysekaiSiteLevelId") or 0) == level_id
            and row.get("mysekaiLayoutType") == "floor"
        ),
        {},
    )
    return (
        level_id,
        int(selected.get("level") or 1),
        float(floor.get("width") or 80),
        float(floor.get("depth") or 80),
        float(floor.get("height") or 10),
    )


def normalize_home_layout(
    snapshot: Mapping[str, Any],
    masterdata: Mapping[str, list[dict]],
    suite: Mapping[str, Any],
    *,
    app_version: str,
    data_version: str,
    asset_version: str,
    site_id: int = HOME_API_SITE_ID,
) -> HomeLayout:
    updated_value = snapshot.get("updatedResources")
    updated = updated_value if isinstance(updated_value, Mapping) else snapshot
    site_layouts = (
        updated.get("userMysekaiSiteHousingLayouts")
        or snapshot.get("userMysekaiSiteHousingLayouts")
        or []
    )
    site = next(
        (
            row
            for row in site_layouts
            if isinstance(row, Mapping)
            and int(row.get("mysekaiSiteId") or 0) == int(site_id)
        ),
        None,
    )
    if not isinstance(site, Mapping):
        raise ValueError("fresh MySekai response has no Home site layout")

    rank = _rank(snapshot, suite)
    level_id, level, width, depth, height = _site_level(rank, masterdata, int(site_id))
    fixtures_by_id = {
        int(row.get("id") or 0): row
        for row in masterdata.get("mysekaiFixtures.json", []) or []
        if isinstance(row, Mapping)
    }
    custom_by_id = {
        int(row.get("id") or 0): row
        for row in masterdata.get("mysekaiCustomFixtures.json", []) or []
        if isinstance(row, Mapping)
    }
    cards_by_id = {
        int(row.get("id") or 0): row
        for row in masterdata.get("cards.json", []) or []
        if isinstance(row, Mapping)
    }

    placements: list[HomeFixturePlacement] = []
    for group in site.get("mysekaiSiteHousingLayouts", []) or []:
        if not isinstance(group, Mapping):
            continue
        layout_type = str(group.get("mysekaiLayoutType") or "")
        for array_name in ("mysekaiFixtures", *HOME_CUSTOM_ARRAYS):
            for row in group.get(array_name, []) or []:
                if not isinstance(row, Mapping):
                    continue
                fixture_id = int(row.get("mysekaiFixtureId") or 0)
                custom_id = int(row.get("mysekaiCustomFixtureId") or 0)
                definition = (
                    fixtures_by_id.get(fixture_id)
                    or custom_by_id.get(custom_id)
                    or {}
                )
                position = row.get("position") or {}
                fallback_payload = json.dumps(
                    _freeze_json(row),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                fallback_id = hashlib.sha256(
                    fallback_payload.encode("utf-8"),
                ).hexdigest()[:16]
                unique_id = str(
                    row.get("mysekaiUniqueId")
                    or (
                        f"{layout_type}:{array_name}:{fixture_id}:"
                        f"{custom_id}:{fallback_id}"
                    )
                )
                custom_data = tuple(sorted(
                    (str(key), _freeze_json(value))
                    for key, value in row.items()
                    if key not in {
                        "position",
                        "rotation",
                        "mysekaiFixtureId",
                        "textureId",
                        "mysekaiUniqueId",
                    }
                ))
                grid_size = definition.get("gridSize") or {}
                is_custom = bool(custom_id)
                card = cards_by_id.get(int(row.get("cardId") or 0), {})
                placements.append(HomeFixturePlacement(
                    unique_id=unique_id,
                    fixture_id=fixture_id or custom_id,
                    asset_name=str(definition.get("assetbundleName") or ""),
                    layout_type=layout_type,
                    fixture_type=str(definition.get("mysekaiFixtureType") or ""),
                    handle_type=str(definition.get("mysekaiFixtureHandleType") or ""),
                    texture_id=int(row.get("textureId") or 0),
                    x=round(float(position.get("x") or 0.0), 6),
                    y=round(float(position.get("y") or 0.0), 6),
                    z=round(-float(position.get("z") or 0.0), 6),
                    rotation_y=round(-float(row.get("rotation") or 0.0), 6),
                    grid_width=_positive_dimension(
                        definition.get("width") if is_custom else grid_size.get("width"),
                    ),
                    grid_depth=_positive_dimension(
                        definition.get("depth") if is_custom else grid_size.get("depth"),
                    ),
                    grid_height=_positive_dimension(
                        definition.get("height") if is_custom else grid_size.get("height"),
                    ),
                    put_type=str(definition.get("mysekaiFixturePutType") or ""),
                    custom_kind="" if array_name == "mysekaiFixtures" else array_name,
                    custom_data=custom_data,
                    display_asset_name=(
                        str(card.get("assetbundleName") or "")
                        if array_name == "mysekaiCanvases"
                        else ""
                    ),
                    display_trained=(
                        bool(row.get("isSpecialTraining"))
                        if array_name == "mysekaiCanvases"
                        else False
                    ),
                ))

    placements.sort(key=lambda row: (
        row.unique_id,
        row.fixture_id,
        row.layout_type,
        row.x,
        row.y,
        row.z,
        row.rotation_y,
    ))
    surfaces = tuple(sorted(
        (
            str(row.get("mysekaiFixtureSurfaceAppearanceType") or ""),
            int(row.get("mysekaiFixtureId") or 0),
            int(row.get("textureId") or 0),
            str((fixtures_by_id.get(int(row.get("mysekaiFixtureId") or 0)) or {}).get("assetbundleName") or ""),
        )
        for row in site.get("mysekaiFixtureSurfaceAppearances", []) or []
        if isinstance(row, Mapping)
    ))
    envelope = tuple(sorted({
        "app_version": str(app_version),
        "data_version": str(data_version),
        "asset_version": str(asset_version),
        "schema_version": HOME_LAYOUT_SCHEMA_VERSION,
        "renderer_version": HOME_RENDERER_VERSION,
    }.items()))
    canonical = {
        "site_id": int(site_id),
        "rank": rank,
        "site_level_id": level_id,
        "site_level": level,
        "width": width,
        "depth": depth,
        "height": height,
        "fixtures": [asdict(row) for row in placements],
        "surface_appearances": surfaces,
        "version_envelope": envelope,
    }
    payload = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return HomeLayout(
        layout_hash=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        site_id=int(site_id),
        rank=rank,
        site_level_id=level_id,
        site_level=level,
        width=width,
        depth=depth,
        height=height,
        fixtures=tuple(placements),
        surface_appearances=surfaces,
        version_envelope=envelope,
    )
