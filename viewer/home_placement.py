from __future__ import annotations

import math
from dataclasses import dataclass

from viewer.home_layout import HomeFixturePlacement, HomeLayout


FIXTURE_ROOT_SCALE = 4.0
WALL_EPSILON = 0.01


@dataclass(frozen=True, slots=True)
class HomePlacementTransform:
    x: float
    y: float
    z: float
    rotation_y: float
    scale: float


def _is_odd(value: float) -> bool:
    return int(round(float(value))) % 2 == 1


def _rotate_about(
    x: float,
    z: float,
    pivot_x: float,
    pivot_z: float,
    rotation_y: float,
) -> tuple[float, float]:
    angle = math.radians(float(rotation_y))
    cosine = math.cos(angle)
    sine = math.sin(angle)
    dx = x - pivot_x
    dz = z - pivot_z
    return (
        pivot_x + cosine * dx + sine * dz,
        pivot_z - sine * dx + cosine * dz,
    )


def _wall_anchor(
    layout: HomeLayout,
    placement: HomeFixturePlacement,
) -> tuple[float, float]:
    half_width = float(layout.width) / 2.0
    half_depth = float(layout.depth) / 2.0
    layout_type = placement.layout_type
    if layout_type == "wall_back":
        x, z = placement.x + 1.0, -half_depth + WALL_EPSILON
    elif layout_type == "wall_front":
        x, z = -placement.x - 1.0, half_depth - WALL_EPSILON
    elif layout_type == "wall_left":
        x, z = -half_width + WALL_EPSILON, -placement.x - 1.0
    else:
        x, z = half_width - WALL_EPSILON, placement.x + 1.0

    wall_width = max(placement.grid_width, placement.grid_depth)
    if _is_odd(wall_width):
        if layout_type == "wall_back":
            x -= 0.5
        elif layout_type == "wall_front":
            x += 0.5
        elif layout_type == "wall_left":
            z += 0.5
        else:
            z -= 0.5
    return x, z


def build_placement_transform(
    layout: HomeLayout,
    placement: HomeFixturePlacement,
    *,
    y_offset: float = 0.0,
) -> HomePlacementTransform:
    if placement.layout_type.startswith("wall_"):
        x, z = _wall_anchor(layout, placement)
    else:
        width_odd = _is_odd(placement.grid_width)
        depth_odd = _is_odd(placement.grid_depth)
        x = float(placement.x) + (0.5 if width_odd else 1.0)
        z = float(placement.z) - (0.5 if depth_odd else 1.0)
        pivot_x, pivot_z = x, z
        if width_odd != depth_odd:
            if placement.grid_width > placement.grid_depth:
                pivot_z -= 0.5
            else:
                pivot_x += 0.5
        x, z = _rotate_about(
            x,
            z,
            pivot_x,
            pivot_z,
            placement.rotation_y,
        )
    return HomePlacementTransform(
        x=float(x),
        y=float(placement.y) + float(y_offset),
        z=float(z),
        rotation_y=float(placement.rotation_y),
        scale=FIXTURE_ROOT_SCALE,
    )
