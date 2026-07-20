from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True, slots=True)
class CameraFrame:
    left: float
    right: float
    bottom: float
    top: float
    near: float
    far: float
    world_to_image: tuple[float, float, float, float, float, float]


@dataclass(frozen=True, slots=True)
class HomeSceneManifest:
    schema_version: int
    layout_hash: str
    asset_version: str
    image_width: int
    image_height: int
    frame: CameraFrame
    meshes: tuple[dict[str, Any], ...]
    materials: tuple[dict[str, Any], ...]
    nodes: tuple[dict[str, Any], ...]
    degraded_assets: tuple[str, ...]
    background_top: tuple[float, float, float] | None = None
    background_bottom: tuple[float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        value = {
            "schema_version": int(self.schema_version),
            "layout_hash": self.layout_hash,
            "asset_version": self.asset_version,
            "image": {
                "width": int(self.image_width),
                "height": int(self.image_height),
            },
            "camera": {
                "left": self.frame.left,
                "right": self.frame.right,
                "bottom": self.frame.bottom,
                "top": self.frame.top,
                "near": self.frame.near,
                "far": self.frame.far,
            },
            "world_to_image": list(self.frame.world_to_image),
            "meshes": list(self.meshes),
            "materials": list(self.materials),
            "nodes": list(self.nodes),
            "degraded_assets": list(self.degraded_assets),
        }
        if self.background_top is not None and self.background_bottom is not None:
            value["background"] = {
                "top": list(self.background_top),
                "bottom": list(self.background_bottom),
            }
        return value

    def write(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
        temporary.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temporary, path)
        return path


def build_camera_frame(
    *,
    width: float,
    depth: float,
    image_size: int = 2048,
    margin: float = 2.0,
) -> CameraFrame:
    extent = max(float(width), float(depth)) / 2.0 + float(margin)
    left, right, bottom, top = -extent, extent, -extent, extent
    scale_x = image_size / (right - left)
    scale_z = image_size / (top - bottom)
    matrix = (-scale_x, 0.0, 0.0, -scale_z, right * scale_x, top * scale_z)
    return CameraFrame(left, right, bottom, top, -100.0, 100.0, matrix)


def world_to_pixel(
    matrix: Sequence[float],
    x: float,
    z: float,
) -> tuple[float, float]:
    a, b, c, d, e, f = map(float, matrix)
    return a * float(x) + c * float(z) + e, b * float(x) + d * float(z) + f
