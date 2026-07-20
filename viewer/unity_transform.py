from __future__ import annotations

import math
import struct
from typing import Any, Mapping, TypeAlias


Matrix4: TypeAlias = tuple[tuple[float, float, float, float], ...]
Point3: TypeAlias = tuple[float, float, float]
_SEMANTIC_ANCHOR_NAMES = frozenset({"loc_inside", "loc_outside", "system_ui"})


def unity_trs_matrix(transform: Any) -> Matrix4:
    position = transform.m_LocalPosition
    rotation = transform.m_LocalRotation
    scale = transform.m_LocalScale
    x, y, z, w = (
        float(rotation.x), float(rotation.y), float(rotation.z), float(rotation.w)
    )
    norm = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    sx, sy, sz = float(scale.x), float(scale.y), float(scale.z)
    return (
        ((1 - 2 * (y * y + z * z)) * sx, 2 * (x * y - z * w) * sy,
         2 * (x * z + y * w) * sz, float(position.x)),
        (2 * (x * y + z * w) * sx, (1 - 2 * (x * x + z * z)) * sy,
         2 * (y * z - x * w) * sz, float(position.y)),
        (2 * (x * z - y * w) * sx, 2 * (y * z + x * w) * sy,
         (1 - 2 * (x * x + y * y)) * sz, float(position.z)),
        (0.0, 0.0, 0.0, 1.0),
    )


def matrix_multiply(first: Matrix4, second: Matrix4) -> Matrix4:
    return tuple(tuple(
        sum(first[row][cursor] * second[cursor][column] for cursor in range(4))
        for column in range(4)
    ) for row in range(4))


def _component_pointer(component: Any) -> Any:
    return getattr(component, "component", component)


def transform_for_game_object(game_object: Any) -> Any | None:
    for component in getattr(game_object, "m_Component", ()) or ():
        pointer = _component_pointer(component)
        if getattr(getattr(pointer, "type", None), "name", "") == "Transform":
            return pointer.read()
    return None


def _xyz(value: Any, default: float = 0.0) -> Point3:
    if isinstance(value, Mapping):
        return tuple(float(value.get(key, default) or 0.0) for key in ("x", "y", "z"))
    return tuple(float(getattr(value, key, default) or 0.0) for key in ("x", "y", "z"))


def _mesh_vertices(mesh: Any) -> list[Point3]:
    values = (
        getattr(mesh, "m_Vertices", None)
        or getattr(mesh, "vertices", None)
        or []
    )
    return [_xyz(value) for value in values]


def _mesh_indices(mesh: Any) -> list[int]:
    values = (
        getattr(mesh, "m_IndexBuffer", None)
        or getattr(mesh, "m_Indices", None)
        or getattr(mesh, "triangles", None)
        or []
    )
    if isinstance(values, bytes):
        width = 4 if int(getattr(mesh, "m_IndexFormat", 0) or 0) else 2
        code = "I" if width == 4 else "H"
        count = len(values) // width
        return list(struct.unpack(f"<{count}{code}", values[:count * width]))
    return [int(value) for value in values]


def decode_unity_mesh(mesh: Any) -> tuple[list[Point3], list[int]]:
    """Decode a Unity Mesh for render export."""
    vertices = _mesh_vertices(mesh)
    indices = _mesh_indices(mesh)
    if vertices and indices:
        return vertices, indices
    try:
        from UnityPy.helpers.MeshHelper import MeshHandler

        handler = MeshHandler(mesh)
        handler.process()
    except Exception:
        return vertices, indices
    decoded_vertices = [
        (float(point[0]), float(point[1]), float(point[2]))
        for point in (handler.m_Vertices or [])
    ]
    decoded_indices = [int(value) for value in (handler.m_IndexBuffer or [])]
    return decoded_vertices or vertices, decoded_indices or indices


def extract_semantic_anchors(
    environment: Any,
    hierarchy: "UnityTransformHierarchy",
) -> dict[str, Point3]:
    anchors: dict[str, Point3] = {}
    for obj in getattr(environment, "objects", ()):
        if str(getattr(getattr(obj, "type", None), "name", "")) != "GameObject":
            continue
        try:
            game_object = obj.read() if hasattr(obj, "read") else obj
            name = str(getattr(game_object, "m_Name", ""))
            if name not in _SEMANTIC_ANCHOR_NAMES:
                continue
            transform = transform_for_game_object(game_object)
            if transform is None:
                continue
            matrix = hierarchy.world_matrix(transform)
            anchors[name] = (
                float(matrix[0][3]),
                float(matrix[1][3]),
                float(matrix[2][3]),
            )
        except (AttributeError, TypeError, ValueError):
            continue
    return anchors


class UnityTransformHierarchy:
    def __init__(self) -> None:
        self.matrix_cache: dict[int, Matrix4] = {}
        self.active_cache: dict[int, bool] = {}

    @staticmethod
    def transform_id(transform: Any) -> int:
        return int(
            getattr(getattr(transform, "object_reader", None), "path_id", 0)
            or id(transform)
        )

    @staticmethod
    def parent_transform(transform: Any) -> Any | None:
        pointer = getattr(transform, "m_Father", None)
        if not pointer or not int(getattr(pointer, "path_id", 0) or 0):
            return None
        return pointer.read()

    def is_active(self, transform: Any) -> bool:
        key = self.transform_id(transform)
        if key in self.active_cache:
            return self.active_cache[key]
        game_object = transform.m_GameObject.read()
        parent = self.parent_transform(transform)
        active = bool(getattr(game_object, "m_IsActive", True)) and (
            parent is None or self.is_active(parent)
        )
        self.active_cache[key] = active
        return active

    def root_name(self, transform: Any) -> str:
        cursor = transform
        while True:
            parent = self.parent_transform(cursor)
            if parent is None:
                return str(getattr(cursor.m_GameObject.read(), "m_Name", ""))
            cursor = parent

    def world_matrix(self, transform: Any) -> Matrix4:
        key = self.transform_id(transform)
        if key in self.matrix_cache:
            return self.matrix_cache[key]
        local = unity_trs_matrix(transform)
        parent = self.parent_transform(transform)
        result = (
            local
            if parent is None
            else matrix_multiply(self.world_matrix(parent), local)
        )
        self.matrix_cache[key] = result
        return result
