from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable


_EFFECT_PRIORITY = (
    ("water", frozenset({"water"})),
    ("splash", frozenset({"splash", "sprash"})),
    ("steam", frozenset({"steam"})),
    ("fire", frozenset({"fire", "flame"})),
    ("glow", frozenset({"glow", "light"})),
    ("ring", frozenset({"ring"})),
)
_EXCLUDED_TOKENS = frozenset({
    "shadow",
    "kage",
    "sdw",
    "trail",
    "line",
    "beam",
})
_BILLBOARD_MODES = {
    0: "camera",
    2: "horizontal",
    3: "vertical",
}


@dataclass(frozen=True, slots=True)
class StaticParticleProxy:
    renderer: Any
    transform: Any
    mesh: Any | None
    name: str
    category: str
    render_mode: int
    billboard_mode: str | None
    scale: tuple[float, float, float]
    rotation_radians: float


def _tokens(value: str) -> frozenset[str]:
    normalized = re.sub(
        r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])",
        "_",
        str(value or "").strip().lower(),
    )
    return frozenset(
        item
        for item in re.split(r"[^a-z0-9]+", normalized)
        if item
    )


def classify_particle_effect(*names: str) -> str | None:
    tokens = frozenset().union(*(_tokens(name) for name in names))
    if tokens & _EXCLUDED_TOKENS:
        return None
    for category, required in _EFFECT_PRIORITY:
        if tokens & required:
            return category
    return None


def _curve_at_half(curve: Any, default: float) -> float:
    keys = sorted(
        getattr(curve, "m_Curve", ()) or (),
        key=lambda item: float(getattr(item, "time", 0.0)),
    )
    if not keys:
        return float(default)
    if len(keys) == 1:
        return float(getattr(keys[0], "value", default))
    target = 0.5
    left, right = keys[0], keys[-1]
    for first, second in zip(keys, keys[1:]):
        if float(first.time) <= target <= float(second.time):
            left, right = first, second
            break
    span = float(right.time) - float(left.time)
    if span <= 0:
        return float(left.value)
    t = min(1.0, max(0.0, (target - float(left.time)) / span))
    h00 = 2 * t**3 - 3 * t**2 + 1
    h10 = t**3 - 2 * t**2 + t
    h01 = -2 * t**3 + 3 * t**2
    h11 = t**3 - t**2
    return (
        h00 * float(left.value)
        + h10 * span * float(getattr(left, "outSlope", 0.0))
        + h01 * float(right.value)
        + h11 * span * float(getattr(right, "inSlope", 0.0))
    )


def representative_curve_value(value: Any, default: float) -> float:
    if value is None:
        return float(default)
    state = int(getattr(value, "minMaxState", 0) or 0)
    maximum = float(getattr(value, "scalar", default) or 0.0)
    minimum = float(getattr(value, "minScalar", maximum) or 0.0)
    if state == 0:
        return maximum
    if state == 3:
        return (minimum + maximum) / 2.0
    maximum_curve = (
        _curve_at_half(getattr(value, "maxCurve", None), 1.0)
        * maximum
    )
    if state == 1:
        return maximum_curve
    minimum_curve = (
        _curve_at_half(getattr(value, "minCurve", None), 1.0)
        * minimum
    )
    return (minimum_curve + maximum_curve) / 2.0


def _read(pointer: Any) -> Any | None:
    if pointer is None:
        return None
    if hasattr(pointer, "path_id") and not int(pointer.path_id or 0):
        return None
    try:
        return pointer.read() if hasattr(pointer, "read") else pointer
    except (ValueError, KeyError, AttributeError, OSError):
        return None


def _components(game_object: Any) -> Iterable[Any]:
    for item in getattr(game_object, "m_Component", ()) or ():
        value = _read(getattr(item, "component", item))
        if value is not None:
            yield value


def _component_type(value: Any) -> str:
    reader = getattr(value, "object_reader", None)
    return str(
        getattr(getattr(reader, "type", None), "name", "")
        or value.__class__.__name__
    )


def _static_particle_proxy(renderer: Any) -> StaticParticleProxy | None:
    game_object = _read(getattr(renderer, "m_GameObject", None))
    if game_object is None:
        return None
    values = tuple(_components(game_object))
    transform = next(
        (item for item in values if _component_type(item) == "Transform"),
        None,
    )
    particle = next(
        (item for item in values if _component_type(item) == "ParticleSystem"),
        None,
    )
    if transform is None or particle is None:
        return None
    name = str(getattr(game_object, "m_Name", ""))
    mesh = _read(getattr(renderer, "m_Mesh", None))
    material_names = []
    for pointer in getattr(renderer, "m_Materials", ()) or ():
        material = _read(pointer)
        if material is not None:
            material_names.append(str(getattr(material, "m_Name", "")))
    category = classify_particle_effect(
        name,
        str(getattr(mesh, "m_Name", "")),
        *material_names,
    )
    try:
        render_mode = int(getattr(renderer, "m_RenderMode", -1))
    except (TypeError, ValueError):
        render_mode = -1
    if (
        category is None
        or render_mode not in {0, 2, 3, 4}
        or (render_mode == 4 and mesh is None)
    ):
        return None
    initial = getattr(
        particle,
        "InitialModule",
        getattr(particle, "m_InitialModule", None),
    )
    size = representative_curve_value(
        getattr(initial, "startSize", None),
        1.0,
    )
    if bool(getattr(initial, "size3D", False)):
        scale = (
            size,
            representative_curve_value(
                getattr(initial, "startSizeY", None),
                size,
            ),
            representative_curve_value(
                getattr(initial, "startSizeZ", None),
                size,
            ),
        )
    else:
        scale = (size, size, size)
    return StaticParticleProxy(
        renderer=renderer,
        transform=transform,
        mesh=mesh,
        name=name,
        category=category,
        render_mode=render_mode,
        billboard_mode=_BILLBOARD_MODES.get(render_mode),
        scale=scale,
        rotation_radians=representative_curve_value(
            getattr(initial, "startRotation", None),
            0.0,
        ),
    )


def collect_static_particle_proxies(
    environment: Any,
) -> tuple[StaticParticleProxy, ...]:
    result = []
    for obj in getattr(environment, "objects", ()):
        if str(getattr(getattr(obj, "type", None), "name", "")) != "ParticleSystemRenderer":
            continue
        renderer = _read(obj)
        if renderer is None or not bool(getattr(renderer, "m_Enabled", True)):
            continue
        try:
            proxy = _static_particle_proxy(renderer)
        except (TypeError, ValueError, AttributeError, OSError):
            continue
        if proxy is not None:
            result.append(proxy)
    return tuple(result)
