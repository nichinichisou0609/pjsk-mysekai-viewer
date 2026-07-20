from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Sequence

from PIL import Image

from viewer.home_layout import HomeFixturePlacement, HomeLayout
from viewer.home_particle_effects import collect_static_particle_proxies
from viewer.home_placement import (
    FIXTURE_ROOT_SCALE,
    HomePlacementTransform,
    build_placement_transform,
)
from viewer.home_scene import HomeSceneManifest, build_camera_frame
from viewer.assets import (
    AssetUnavailable,
    NuverseAssetBundleProvider,
    decode_mysekai_bundle,
)
from viewer.unity_transform import (
    UnityTransformHierarchy,
    decode_unity_mesh,
    extract_semantic_anchors,
    transform_for_game_object,
)
from viewer import PROJECT_ROOT


HOME_RENDER_FIELD_PATH = "mysekai/site/field/home"
HOME_RENDER_GRASS_PATH = "mysekai/site/field/grasslands"
HOME_RENDER_ENVIRONMENT_COMMON_PATH = "mysekai/site/environment/common"
HOME_RENDER_ROOM_FIELD_PATH = "mysekai/site/field/my_room"
HOME_RENDER_ROOM_COMMON_PATH = "mysekai/site/my_room_asset/common"
HOME_RENDER_FIXTURE_PREFIX = "mysekai/fixture"
HOME_RENDER_EXPORTER_VERSION = 11
HOME_RENDER_FIELD_EXPORTER_VERSION = 13
CANVAS_FIXTURE_IDS = frozenset(range(439, 445))
CANVAS_TEXTURE_CACHE_VERSION = 1
HOME_GRASS_TEXTURE_NAMES = (
    "tex_site_base_grasslands_grass01",
    "tex_site_base_grasslands_grass02",
)
_FOLIAGE_MATERIAL_TOKENS = (
    "tree",
    "leaf",
    "palm",
    "plant",
    "flower",
    "grass",
    "shrub",
    "bush",
    "hydrangea",
    "lilyofthevalley",
    "pansy",
    "rose",
    "tulip",
    "clover",
)
_DEPENDENCY_KEYS = ("dependencies", "dependencyBundleNames", "deps")


def _canvas_texture_reference(
    placement: HomeFixturePlacement,
) -> tuple[str, str] | None:
    fixture_id = int(placement.fixture_id)
    asset_name = str(placement.display_asset_name or "").strip()
    if fixture_id not in CANVAS_FIXTURE_IDS or not asset_name:
        return None
    status = "after_training" if placement.display_trained else "normal"
    if fixture_id in {439, 442}:
        return "thumbnail/chara", f"{asset_name}_{status}"
    if fixture_id in {441, 444}:
        return f"character/member_small/{asset_name}", f"card_{status}"
    return f"character/member_cutout/{asset_name}", status


def _canvas_bundle_roots(layout: HomeLayout) -> tuple[str, ...]:
    return tuple(sorted({
        reference[0]
        for placement in layout.fixtures
        if (reference := _canvas_texture_reference(placement)) is not None
    }))


@dataclass(frozen=True, slots=True)
class HomeRenderBundleSet:
    root: Path
    paths: tuple[str, ...]
    files: dict[str, Path]
    closures: dict[str, tuple[str, ...]]
    failed: dict[str, str] = field(default_factory=dict)

    def bundle_bytes(self, path: str) -> bytes:
        return decode_mysekai_bundle(self.files[path].read_bytes())

    def bundle_group(self, root_path: str) -> tuple[str, ...]:
        return self.closures[root_path]


@dataclass(frozen=True, slots=True)
class ExportedRenderBundle:
    meshes: tuple[dict[str, Any], ...]
    materials: tuple[dict[str, Any], ...]
    textures: tuple[dict[str, Any], ...]
    nodes: tuple[dict[str, Any], ...]
    degraded_assets: tuple[str, ...] = ()
    anchors: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    stack_height: float | None = None


@dataclass(frozen=True, slots=True)
class CachedRenderExport:
    root: Path
    exported: ExportedRenderBundle


@dataclass(frozen=True, slots=True)
class HomeRenderExportReport:
    cache_hits: int
    cache_misses: int
    worker_count: int
    elapsed_seconds: float
    failed: dict[str, str]


def _render_export_cache_dir(cache_root: Path, asset_path: str) -> Path:
    digest = hashlib.sha256(asset_path.encode("utf-8")).hexdigest()
    return Path(cache_root) / digest


def _render_export_uris(exported: ExportedRenderBundle) -> tuple[str, ...]:
    values: set[str] = set()
    for mesh in exported.meshes:
        for key in ("positions", "normals", "uv0", "uv1", "colors"):
            uri = (mesh.get(key) or {}).get("uri")
            if uri:
                values.add(str(uri))
        for submesh in mesh.get("submeshes", ()):
            uri = submesh.get("indices_uri")
            if uri:
                values.add(str(uri))
    for material in exported.materials:
        for key in (
            "texture_uri",
            "overlay_texture_uri",
            "overlay2_texture_uri",
        ):
            uri = material.get(key)
            if uri:
                values.add(str(uri))
        for variant in (material.get("texture_variants") or {}).values():
            if isinstance(variant, Mapping) and variant.get("uri"):
                values.add(str(variant["uri"]))
    for texture in exported.textures:
        uri = texture.get("uri")
        if uri:
            values.add(str(uri))
    return tuple(sorted(values))


def _safe_export_file(root: Path, uri: str) -> Path | None:
    normalized = _normalize_bundle_path(uri)
    if normalized is None or not normalized.startswith(("mesh/", "texture/")):
        return None
    path = Path(root) / normalized
    try:
        path.resolve().relative_to(Path(root).resolve())
    except ValueError:
        return None
    return path


def _exported_render_bundle(value: Mapping[str, Any]) -> ExportedRenderBundle:
    return ExportedRenderBundle(
        meshes=tuple(dict(item) for item in value.get("meshes", ())),
        materials=tuple(dict(item) for item in value.get("materials", ())),
        textures=tuple(dict(item) for item in value.get("textures", ())),
        nodes=tuple(dict(item) for item in value.get("nodes", ())),
        degraded_assets=tuple(str(item) for item in value.get("degraded_assets", ())),
        anchors={
            str(name): tuple(float(number) for number in position)
            for name, position in (value.get("anchors") or {}).items()
            if isinstance(position, (list, tuple)) and len(position) == 3
        },
        stack_height=(
            float(value["stack_height"])
            if value.get("stack_height") is not None
            else None
        ),
    )


def _valid_render_export(asset_path: str, exported: ExportedRenderBundle) -> bool:
    if asset_path == HOME_RENDER_GRASS_PATH:
        return bool(exported.materials and exported.textures)
    return bool(exported.meshes and exported.nodes)


def load_render_export_cache(
    cache_root: Path,
    *,
    asset_path: str,
    asset_version: str,
) -> CachedRenderExport | None:
    root = _render_export_cache_dir(cache_root, asset_path)
    try:
        value = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if (
            int(value.get("exporter_version", 0)) != HOME_RENDER_EXPORTER_VERSION
            or value.get("asset_path") != asset_path
            or str(value.get("asset_version")) != str(asset_version)
        ):
            return None
        exported = _exported_render_bundle(value.get("exported") or {})
        if not _valid_render_export(asset_path, exported):
            return None
        for uri in _render_export_uris(exported):
            path = _safe_export_file(root, uri)
            if path is None or not path.is_file():
                return None
        return CachedRenderExport(root, exported)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def publish_render_export_cache(
    cache_root: Path,
    *,
    asset_path: str,
    asset_version: str,
    exported: ExportedRenderBundle,
    source_dir: Path,
) -> CachedRenderExport:
    cache_root = Path(cache_root)
    final = _render_export_cache_dir(cache_root, asset_path)
    cached = load_render_export_cache(
        cache_root,
        asset_path=asset_path,
        asset_version=asset_version,
    )
    if cached is not None:
        return cached
    if not _valid_render_export(asset_path, exported):
        raise ValueError(f"Render export contains no usable geometry: {asset_path}")
    cache_root.mkdir(parents=True, exist_ok=True)
    lock = cache_root / f".lock-{final.name}"
    deadline = time.monotonic() + 60.0
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            cached = load_render_export_cache(
                cache_root,
                asset_path=asset_path,
                asset_version=asset_version,
            )
            if cached is not None:
                return cached
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for render export cache: {asset_path}",
                )
            time.sleep(0.05)

    temporary = cache_root / f".tmp-{uuid.uuid4().hex[:12]}"
    try:
        cached = load_render_export_cache(
            cache_root,
            asset_path=asset_path,
            asset_version=asset_version,
        )
        if cached is not None:
            return cached
        temporary.mkdir(parents=True)
        for uri in _render_export_uris(exported):
            source = _safe_export_file(source_dir, uri)
            target = _safe_export_file(temporary, uri)
            if source is None or target is None or not source.is_file():
                raise ValueError(f"Missing render export blob: {uri}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        manifest = {
            "exporter_version": HOME_RENDER_EXPORTER_VERSION,
            "asset_path": asset_path,
            "asset_version": str(asset_version),
            "exported": {
                "meshes": exported.meshes,
                "materials": exported.materials,
                "textures": exported.textures,
                "nodes": exported.nodes,
                "degraded_assets": exported.degraded_assets,
                "anchors": exported.anchors,
                "stack_height": exported.stack_height,
            },
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        cached = load_render_export_cache(
            cache_root,
            asset_path=asset_path,
            asset_version=asset_version,
        )
        if cached is not None:
            return cached
        if final.exists():
            cached = load_render_export_cache(
                cache_root,
                asset_path=asset_path,
                asset_version=asset_version,
            )
            if cached is not None:
                return cached
            shutil.rmtree(final)
        for attempt in range(10):
            try:
                os.replace(temporary, final)
                break
            except OSError:
                cached = load_render_export_cache(
                    cache_root,
                    asset_path=asset_path,
                    asset_version=asset_version,
                )
                if cached is not None:
                    return cached
                if attempt == 9:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
        lock.rmdir()
    cached = load_render_export_cache(
        cache_root,
        asset_path=asset_path,
        asset_version=asset_version,
    )
    if cached is None:
        raise ValueError(f"Published render export cache is invalid: {asset_path}")
    return cached


def stage_render_export_files(
    cached: CachedRenderExport,
    output_dir: Path,
    *,
    link_file: Callable[[str | os.PathLike[str], str | os.PathLike[str]], Any] = os.link,
) -> None:
    output_dir = Path(output_dir)
    for uri in _render_export_uris(cached.exported):
        source = _safe_export_file(cached.root, uri)
        target = _safe_export_file(output_dir, uri)
        if source is None or target is None or not source.is_file():
            raise ValueError(f"Missing cached render export blob: {uri}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            continue
        try:
            link_file(source, target)
        except OSError:
            shutil.copy2(source, target)


def _type_name(obj: Any) -> str:
    return str(getattr(getattr(obj, "type", None), "name", ""))


def _read(value: Any) -> Any | None:
    if value is None:
        return None
    if hasattr(value, "path_id") and not int(getattr(value, "path_id", 0) or 0):
        return None
    try:
        return value.read() if hasattr(value, "read") else value
    except (ValueError, KeyError, AttributeError, OSError):
        return None


def _fixture_stack_height(
    environment: Any,
    source_file_names: frozenset[str] | None,
) -> float | None:
    for obj in getattr(environment, "objects", ()):
        if _type_name(obj) != "MonoBehaviour":
            continue
        if source_file_names is not None:
            source_name = str(getattr(getattr(obj, "assets_file", None), "name", ""))
            if source_name not in source_file_names:
                continue
        try:
            value = obj.read_typetree()
        except Exception:
            continue
        if not isinstance(value, Mapping):
            continue
        if str(value.get("m_Name") or "") != "fixture_metadata":
            continue
        try:
            height = float(value["stackHeight"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(height) and height >= 0.0:
            return height
    return None


def _game_object(component: Any) -> Any | None:
    return _read(getattr(component, "m_GameObject", None))


def _game_object_id(game_object: Any) -> int:
    return int(
        getattr(getattr(game_object, "object_reader", None), "path_id", 0)
        or getattr(game_object, "path_id", 0)
        or id(game_object)
    )


def _component_values(game_object: Any) -> Iterable[Any]:
    for item in getattr(game_object, "m_Component", ()) or ():
        component = getattr(item, "component", item)
        value = _read(component)
        if value is not None:
            yield value


def _component_type(value: Any) -> str:
    reader = getattr(value, "object_reader", None)
    type_name = str(getattr(getattr(reader, "type", None), "name", ""))
    if type_name:
        return type_name
    return value.__class__.__name__


def _xyz(value: Any, size: int = 3) -> tuple[float, ...]:
    if isinstance(value, Mapping):
        keys = ("x", "y", "z", "w")[:size]
        return tuple(float(value.get(key, 0.0) or 0.0) for key in keys)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(float(value[index]) if index < len(value) else 0.0 for index in range(size))
    keys = ("x", "y", "z", "w")[:size]
    return tuple(float(getattr(value, key, 0.0) or 0.0) for key in keys)


def _rgba(value: Any) -> list[float]:
    if isinstance(value, Mapping):
        return [float(value.get(key, 1.0) if value.get(key) is not None else 1.0) for key in ("r", "g", "b", "a")]
    return [float(getattr(value, key, 1.0)) for key in ("r", "g", "b", "a")]


def _property_map(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return {str(key): item for key, item in value.items()}
    result: dict[str, Any] = {}
    for item in value or ():
        if isinstance(item, (list, tuple)) and len(item) == 2:
            key, val = item
        elif isinstance(item, Mapping):
            key = item.get("first") or item.get("key")
            val = item.get("second") if "second" in item else item.get("value")
        else:
            key = getattr(item, "first", getattr(item, "key", None))
            val = getattr(item, "second", getattr(item, "value", None))
        if key is not None:
            result[str(key)] = val
    return result


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        return
    temporary = _atomic_temporary_path(path)
    temporary.write_bytes(data)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_temporary_path(path: Path) -> Path:
    return Path(path).with_name(f".tmp-{uuid.uuid4().hex[:12]}")


def _is_shadow_render_name(value: str) -> bool:
    name = str(value or "").strip().lower()
    return "shadow" in name or "_sdw" in name or "kage" in name


def _float32(values: Iterable[float]) -> bytes:
    flattened = [float(value) for value in values]
    return struct.pack(f"<{len(flattened)}f", *flattened)


def _uint32(values: Iterable[int]) -> bytes:
    flattened = [int(value) for value in values]
    return struct.pack(f"<{len(flattened)}I", *flattened)


def _vertex_color(value: Any) -> tuple[float, float, float, float]:
    components = _xyz(value, 4)
    scale = 255.0 if any(component > 1.0 for component in components) else 1.0
    return tuple(
        min(1.0, max(0.0, component / scale))
        for component in components
    )


def _mesh_channels(mesh: Any) -> tuple[
    list[tuple[float, float, float]],
    list[int],
    list[tuple[float, float, float]],
    list[tuple[float, float]],
    list[tuple[float, float]],
    list[tuple[float, float, float, float]],
]:
    vertices, indices = decode_unity_mesh(mesh)
    normals = [_xyz(value) for value in (getattr(mesh, "m_Normals", None) or getattr(mesh, "normals", None) or ())]
    uv0 = [tuple(_xyz(value, 2)) for value in (getattr(mesh, "m_UV0", None) or getattr(mesh, "uv", None) or ())]
    uv1 = [tuple(_xyz(value, 2)) for value in (getattr(mesh, "m_UV1", None) or getattr(mesh, "uv1", None) or ())]
    vertex_colors = [
        _vertex_color(value)
        for value in (
            getattr(mesh, "m_Colors", None)
            or getattr(mesh, "colors", None)
            or ()
        )
    ]
    if vertices and (normals or uv0 or uv1 or vertex_colors):
        return vertices, indices, normals, uv0, uv1, vertex_colors
    try:
        from UnityPy.helpers.MeshHelper import MeshHandler

        handler = MeshHandler(mesh)
        handler.process()
        vertices = [tuple(map(float, value[:3])) for value in (handler.m_Vertices or vertices)]
        indices = [int(value) for value in (handler.m_IndexBuffer or indices)]
        normals = [tuple(map(float, value[:3])) for value in (handler.m_Normals or normals)]
        uv0 = [tuple(map(float, value[:2])) for value in (handler.m_UV0 or uv0)]
        uv1 = [tuple(map(float, value[:2])) for value in (handler.m_UV1 or uv1)]
        vertex_colors = [
            _vertex_color(value)
            for value in (handler.m_Colors or vertex_colors)
        ]
    except Exception:
        pass
    return vertices, indices, normals, uv0, uv1, vertex_colors


def _submesh_ranges(mesh: Any, index_count: int) -> list[tuple[int, int]]:
    submeshes = getattr(mesh, "m_SubMeshes", None) or ()
    if not submeshes:
        return [(0, index_count)]
    index_size = 2 if int(getattr(mesh, "m_IndexFormat", 0) or 0) == 0 else 4
    result: list[tuple[int, int]] = []
    for submesh in submeshes:
        first_byte = int(getattr(submesh, "firstByte", getattr(submesh, "m_FirstByte", 0)) or 0)
        count = int(getattr(submesh, "indexCount", getattr(submesh, "m_IndexCount", 0)) or 0)
        start = max(0, first_byte // index_size)
        result.append((start, max(0, min(count, index_count - start))))
    return result or [(0, index_count)]


def _texture_png(texture: Any) -> bytes | None:
    try:
        image = texture.image
        if not isinstance(image, Image.Image):
            return None
        output = io.BytesIO()
        image.convert("RGBA").save(output, format="PNG", optimize=False)
        return output.getvalue()
    except Exception:
        return None


def _export_texture(texture: Any, output_dir: Path) -> tuple[dict[str, Any], str] | None:
    png = _texture_png(texture)
    if not png:
        return None
    digest = hashlib.sha256(png).hexdigest()
    uri = f"texture/{digest}.png"
    _atomic_write(output_dir / uri, png)
    with Image.open(io.BytesIO(png)) as image:
        width, height = image.size
    return ({
        "texture_id": digest,
        "name": str(getattr(texture, "m_Name", "")),
        "uri": uri,
        "width": int(width),
        "height": int(height),
    }, uri)


def _material_properties(
    material: Any,
    output_dir: Path,
    *,
    effect_material: bool = False,
    available_textures: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], bool]:
    saved = getattr(material, "m_SavedProperties", None)
    colors = _property_map(getattr(saved, "m_Colors", None))
    floats = _property_map(getattr(saved, "m_Floats", None))
    textures = _property_map(getattr(saved, "m_TexEnvs", None))
    base_color = colors.get("_BaseColor") or colors.get("_Color") or {}
    tint_color = colors.get("_TintColor") or base_color
    color = _rgba(tint_color if effect_material else base_color)
    exported_textures: dict[str, dict[str, Any]] = {}

    def export_texture_slot(*names: str):
        for name in names:
            texture_value = textures.get(name)
            if isinstance(texture_value, Mapping):
                pointer = texture_value.get("m_Texture")
            elif texture_value is not None:
                pointer = getattr(texture_value, "m_Texture", texture_value)
            else:
                pointer = None
            texture = _read(pointer)
            if texture is None:
                continue
            exported = _export_texture(texture, output_dir)
            if exported is None:
                continue
            manifest, uri = exported
            exported_textures[manifest["texture_id"]] = manifest
            return texture, uri
        return None, None

    texture, texture_uri = export_texture_slot("_BaseMap", "_MainTex")
    overlay, overlay_uri = export_texture_slot("_OverlayColorMap")
    overlay2, overlay2_uri = export_texture_slot("_OverlayColorMap2nd")
    shader = _read(getattr(material, "m_Shader", None))
    shader_name = str(getattr(shader, "m_Name", ""))
    supported = "standard" in shader_name.lower() or "unlit" in shader_name.lower()
    queue = int(getattr(material, "m_CustomRenderQueue", -1) or -1)
    mode = float(floats.get("_Mode", floats.get("_Surface", 0.0)) or 0.0)
    transparent = queue >= 3000 or mode >= 2 or color[3] < 0.999
    cull = float(floats.get("_Cull", floats.get("_CullMode", 2.0)) or 0.0)
    blend_src = int(float(
        floats.get("_BlendSrc", floats.get("_SrcBlend", 5.0)) or 5.0
    ))
    blend_dst = int(float(
        floats.get("_BlendDst", floats.get("_DstBlend", 10.0)) or 10.0
    ))
    material_name = str(getattr(material, "m_Name", ""))
    alpha_clip = (
        float(floats.get("_UseAlphaClip", 0.0) or 0.0) > 0.5
        or mode == 1.0
    )
    foliage = alpha_clip and any(
        token in material_name.lower()
        for token in _FOLIAGE_MATERIAL_TOKENS
    )
    value = {
        "type": "basic" if "unlit" in shader_name.lower() else "lambert",
        "name": material_name,
        "color": color,
        "transparent": transparent,
        "alpha_cutoff": (
            float(floats.get("_Cutoff", floats.get("_AlphaClipThreshold", 0.0)) or 0.0)
            if alpha_clip
            else 0.0
        ),
        "double_sided": cull == 0.0 or foliage,
    }
    if texture_uri:
        value["texture_uri"] = texture_uri
        value["texture_name"] = str(getattr(texture, "m_Name", ""))
        texture_name = str(getattr(texture, "m_Name", ""))
        match = re.fullmatch(r"(.+)_([1-9]\d*)", texture_name)
        if match and available_textures:
            prefix = f"{match.group(1)}_"
            variants: dict[str, dict[str, str]] = {}
            for candidate_name, candidate in available_textures.items():
                if not candidate_name.startswith(prefix):
                    continue
                variant_id = candidate_name[len(prefix):]
                if not variant_id.isdigit() or int(variant_id) <= 0:
                    continue
                exported = _export_texture(candidate, output_dir)
                if exported is None:
                    continue
                manifest, uri = exported
                exported_textures[manifest["texture_id"]] = manifest
                variants[str(int(variant_id))] = {
                    "name": candidate_name,
                    "uri": uri,
                }
            if variants:
                value["texture_variants"] = dict(sorted(
                    variants.items(),
                    key=lambda item: int(item[0]),
                ))
    if overlay_uri:
        value["overlay_texture_uri"] = overlay_uri
        value["overlay_texture_name"] = str(getattr(overlay, "m_Name", ""))
    if overlay2_uri:
        value["overlay2_texture_uri"] = overlay2_uri
        value["overlay2_texture_name"] = str(getattr(overlay2, "m_Name", ""))
    value.update({
        "use_overlay_texture": bool(float(floats.get("_UseOverlayTexture", 0.0) or 0.0) > 0.5 and overlay_uri),
        "use_overlay_texture2": bool(float(floats.get("_UseOverlayTexture2nd", 0.0) or 0.0) > 0.5 and overlay2_uri),
        "use_overlay_texture_vertex_alpha": bool(float(floats.get("_UseOverlayTextureVertexAlpha", 0.0) or 0.0) > 0.5),
        "use_overlay_texture_vertex_alpha2": bool(float(floats.get("_UseOverlayTextureVertexAlpha2nd", 0.0) or 0.0) > 0.5),
        "overlay_uv": int(float(floats.get("_TextureCoord_Overlay1st", 0.0) or 0.0)),
        "overlay2_uv": int(float(floats.get("_TextureCoord_Overlay2nd", 0.0) or 0.0)),
    })
    if effect_material:
        value.update({
            "effect_material": True,
            "transparent": True,
            "double_sided": True,
            "blend_mode": "additive" if blend_dst == 1 else "normal",
            "blend_src": blend_src,
            "blend_dst": blend_dst,
            "emission_intensity": max(
                0.0,
                float(floats.get("_EmissionIntensity", 0.0) or 0.0),
            ),
            "texture_is_opaque_white": _texture_is_opaque_white(texture),
        })
    identity = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    value["material_id"] = identity
    return value, exported_textures, not supported


def _texture_is_opaque_white(texture: Any) -> bool:
    try:
        image = texture.image.convert("RGBA")
        return all(channel == (255, 255) for channel in image.getextrema())
    except Exception:
        return False


def _is_opaque_white_water_control_layer(
    proxy_name: str,
    category: str,
    material: Mapping[str, Any],
) -> bool:
    names = " ".join((
        str(proxy_name or ""),
        str(material.get("name") or ""),
    )).lower()
    return (
        str(category or "").strip().lower() == "water"
        and "surface02" in names
        and material.get("blend_mode") == "normal"
        and material.get("texture_is_opaque_white") is True
    )


def _canonical_fence_part_role(
    asset_name: str,
    object_name: str,
    mesh_name: str,
) -> str | None:
    if "_fence_" not in str(asset_name or "").lower():
        return None
    object_name = str(object_name or "").strip().lower()
    mesh_name = str(mesh_name or "").strip().lower()
    if object_name != mesh_name:
        return None
    return {
        "mdl_pole_center": "post",
        "mdl_wing_short": "short",
        "mdl_wing_long": "long",
    }.get(mesh_name)


def _renderer_sources(environment: Any) -> list[tuple[Any, Any, Any]]:
    filters: dict[int, Any] = {}
    renderers: list[tuple[Any, Any]] = []
    for obj in getattr(environment, "objects", ()):
        type_name = _type_name(obj)
        if type_name not in {"MeshFilter", "MeshRenderer", "SkinnedMeshRenderer"}:
            continue
        component = _read(obj)
        if component is None:
            continue
        game_object = _game_object(component)
        if game_object is None:
            continue
        key = _game_object_id(game_object)
        if type_name == "MeshFilter":
            mesh = _read(getattr(component, "m_Mesh", None))
            if mesh is not None:
                filters[key] = mesh
        elif bool(getattr(component, "m_Enabled", True)):
            renderers.append((component, game_object))
    result = []
    for renderer, game_object in renderers:
        mesh = _read(getattr(renderer, "m_Mesh", None)) or filters.get(_game_object_id(game_object))
        transform = transform_for_game_object(game_object)
        if mesh is not None and transform is not None:
            result.append((renderer, mesh, transform))
    return result


def _billboard_mesh(name: str) -> Any:
    return SimpleNamespace(
        m_Name=f"{name}:static-billboard",
        m_Vertices=(
            (-0.5, -0.5, 0.0),
            (0.5, -0.5, 0.0),
            (0.5, 0.5, 0.0),
            (-0.5, 0.5, 0.0),
        ),
        m_Normals=((0.0, 0.0, 1.0),) * 4,
        m_UV0=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
        m_IndexBuffer=(0, 1, 2, 0, 2, 3),
        m_SubMeshes=(SimpleNamespace(firstByte=0, indexCount=6),),
        m_IndexFormat=0,
    )


def _source_file_name(component: Any) -> str:
    reader = getattr(component, "object_reader", None)
    assets_file = getattr(reader, "assets_file", None)
    return str(getattr(assets_file, "name", ""))


def _root_game_object_id(transform: Any, hierarchy: UnityTransformHierarchy) -> int:
    cursor = transform
    while True:
        parent = hierarchy.parent_transform(cursor)
        if parent is None:
            return _game_object_id(_read(getattr(cursor, "m_GameObject", None)))
        cursor = parent


def _matrix_to_trs(matrix: Sequence[Sequence[float]]) -> tuple[list[float], list[float], list[float]]:
    position = [float(matrix[0][3]), float(matrix[1][3]), -float(matrix[2][3])]
    columns = [[float(matrix[row][column]) for row in range(3)] for column in range(3)]
    scale = [math.sqrt(sum(value * value for value in column)) or 1.0 for column in columns]
    rotation = [[matrix[row][column] / scale[column] for column in range(3)] for row in range(3)]
    trace = rotation[0][0] + rotation[1][1] + rotation[2][2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        qw = 0.25 * s
        qx = (rotation[2][1] - rotation[1][2]) / s
        qy = (rotation[0][2] - rotation[2][0]) / s
        qz = (rotation[1][0] - rotation[0][1]) / s
    elif rotation[0][0] > rotation[1][1] and rotation[0][0] > rotation[2][2]:
        s = math.sqrt(1.0 + rotation[0][0] - rotation[1][1] - rotation[2][2]) * 2
        qw = (rotation[2][1] - rotation[1][2]) / s
        qx = 0.25 * s
        qy = (rotation[0][1] + rotation[1][0]) / s
        qz = (rotation[0][2] + rotation[2][0]) / s
    elif rotation[1][1] > rotation[2][2]:
        s = math.sqrt(1.0 + rotation[1][1] - rotation[0][0] - rotation[2][2]) * 2
        qw = (rotation[0][2] - rotation[2][0]) / s
        qx = (rotation[0][1] + rotation[1][0]) / s
        qy = 0.25 * s
        qz = (rotation[1][2] + rotation[2][1]) / s
    else:
        s = math.sqrt(1.0 + rotation[2][2] - rotation[0][0] - rotation[1][1]) * 2
        qw = (rotation[1][0] - rotation[0][1]) / s
        qx = (rotation[0][2] + rotation[2][0]) / s
        qy = (rotation[1][2] + rotation[2][1]) / s
        qz = 0.25 * s
    return position, [-qx, -qy, qz, qw], scale


def _export_mesh(mesh: Any, material_ids: Sequence[str | None], output_dir: Path) -> dict[str, Any] | None:
    vertices, indices, normals, uv0, uv1, vertex_colors = _mesh_channels(mesh)
    if not vertices or len(indices) < 3:
        return None
    positions_data = _float32(value for point in vertices for value in (point[0], point[1], -point[2]))
    normals_data = _float32(value for point in normals for value in (point[0], point[1], -point[2])) if len(normals) == len(vertices) else b""
    uv_data = _float32(value for point in uv0 for value in point[:2]) if len(uv0) == len(vertices) else b""
    uv1_data = _float32(value for point in uv1 for value in point[:2]) if len(uv1) == len(vertices) else b""
    colors_data = _float32(value for color in vertex_colors for value in color) if len(vertex_colors) == len(vertices) else b""
    positions_hash = hashlib.sha256(positions_data).hexdigest()
    positions_uri = f"mesh/{positions_hash}.positions.f32"
    _atomic_write(output_dir / positions_uri, positions_data)
    value: dict[str, Any] = {
        "positions": {"uri": positions_uri, "item_size": 3, "count": len(vertices)},
        "submeshes": [],
    }
    identity_parts = [positions_data]
    if normals_data:
        digest = hashlib.sha256(normals_data).hexdigest()
        uri = f"mesh/{digest}.normals.f32"
        _atomic_write(output_dir / uri, normals_data)
        value["normals"] = {"uri": uri, "item_size": 3, "count": len(normals)}
        identity_parts.append(normals_data)
    if uv_data:
        digest = hashlib.sha256(uv_data).hexdigest()
        uri = f"mesh/{digest}.uv0.f32"
        _atomic_write(output_dir / uri, uv_data)
        value["uv0"] = {"uri": uri, "item_size": 2, "count": len(uv0)}
        identity_parts.append(uv_data)
    if uv1_data:
        digest = hashlib.sha256(uv1_data).hexdigest()
        uri = f"mesh/{digest}.uv1.f32"
        _atomic_write(output_dir / uri, uv1_data)
        value["uv1"] = {"uri": uri, "item_size": 2, "count": len(uv1)}
        identity_parts.append(uv1_data)
    if colors_data:
        digest = hashlib.sha256(colors_data).hexdigest()
        uri = f"mesh/{digest}.colors.f32"
        _atomic_write(output_dir / uri, colors_data)
        value["colors"] = {
            "uri": uri,
            "item_size": 4,
            "count": len(vertex_colors),
        }
        identity_parts.append(colors_data)
    for index, (start, count) in enumerate(_submesh_ranges(mesh, len(indices))):
        material_id = material_ids[min(index, len(material_ids) - 1)] if material_ids else "default"
        if material_id is None:
            continue
        source = indices[start:start + count]
        reversed_indices = [item for offset in range(0, len(source) - 2, 3) for item in (source[offset], source[offset + 2], source[offset + 1])]
        data = _uint32(reversed_indices)
        digest = hashlib.sha256(data).hexdigest()
        uri = f"mesh/{digest}.{index}.indices.u32"
        _atomic_write(output_dir / uri, data)
        value["submeshes"].append({"indices_uri": uri, "count": len(reversed_indices), "material_id": material_id})
        identity_parts.extend((data, material_id.encode()))
    if not value["submeshes"]:
        return None
    mesh_id = hashlib.sha256(b"\0".join(identity_parts)).hexdigest()
    value["mesh_id"] = mesh_id
    return value


def _build_home_ground(
    layout: HomeLayout,
    grass: ExportedRenderBundle,
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    width = max(1.0, float(layout.width))
    depth = max(1.0, float(layout.depth))
    half_width = width / 2.0
    half_depth = depth / 2.0
    positions_data = _float32((
        -half_width, 0.0, -half_depth,
        half_width, 0.0, -half_depth,
        half_width, 0.0, half_depth,
        -half_width, 0.0, half_depth,
    ))
    normals_data = _float32((0.0, 1.0, 0.0) * 4)
    uv_data = _float32((0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0))
    indices_data = _uint32((0, 2, 1, 0, 3, 2))

    source = next((
        item
        for texture_name in HOME_GRASS_TEXTURE_NAMES
        for item in grass.materials
        if str(item.get("texture_name") or "").lower()
        == texture_name
        and item.get("texture_uri")
    ), None)
    material: dict[str, Any] = {
        "type": "lambert",
        "name": "home-field-ground",
        "color": [1.0, 1.0, 1.0, 1.0] if source else [0.56, 0.72, 0.48, 1.0],
        "transparent": False,
        "alpha_cutoff": 0.0,
        "double_sided": True,
    }
    if source is not None:
        material["texture_uri"] = source["texture_uri"]
        material["texture_name"] = source["texture_name"]
        material["texture_repeat"] = [width / 8.0, depth / 8.0]
    material_payload = json.dumps(
        material,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    material["material_id"] = hashlib.sha256(material_payload).hexdigest()

    positions_hash = hashlib.sha256(positions_data).hexdigest()
    normals_hash = hashlib.sha256(normals_data).hexdigest()
    uv_hash = hashlib.sha256(uv_data).hexdigest()
    indices_hash = hashlib.sha256(indices_data).hexdigest()
    positions_uri = f"mesh/{positions_hash}.positions.f32"
    normals_uri = f"mesh/{normals_hash}.normals.f32"
    uv_uri = f"mesh/{uv_hash}.uv0.f32"
    indices_uri = f"mesh/{indices_hash}.0.indices.u32"
    _atomic_write(output_dir / positions_uri, positions_data)
    _atomic_write(output_dir / normals_uri, normals_data)
    _atomic_write(output_dir / uv_uri, uv_data)
    _atomic_write(output_dir / indices_uri, indices_data)
    mesh_id = hashlib.sha256(b"\0".join((
        positions_data,
        normals_data,
        uv_data,
        indices_data,
        material["material_id"].encode(),
    ))).hexdigest()
    mesh = {
        "mesh_id": mesh_id,
        "positions": {"uri": positions_uri, "item_size": 3, "count": 4},
        "normals": {"uri": normals_uri, "item_size": 3, "count": 4},
        "uv0": {"uri": uv_uri, "item_size": 2, "count": 4},
        "submeshes": [{
            "indices_uri": indices_uri,
            "count": 6,
            "material_id": material["material_id"],
        }],
    }
    node = {
        "name": "home-field-ground",
        "asset_name": "grasslands",
        "mesh_id": mesh_id,
        # Cover the field prefab's centre ground.  The client overlays the
        # editable site surface here; leaving this below the original ground
        # exposes its cross-shaped UV/material seams.
        "position": [0.0, 0.02, 0.0],
        "rotation": [0.0, 0.0, 0.0, 1.0],
        "scale": [1.0, 1.0, 1.0],
    }
    return mesh, material, node


def export_render_bundle(
    decoded_bundle: bytes,
    asset_name: str,
    output_dir: Path,
    *,
    loader: Callable[[bytes], Any] | None = None,
    source_file_names: frozenset[str] | None = None,
    root_names: frozenset[str] | None = None,
    root_object_ids: frozenset[int] | None = None,
) -> ExportedRenderBundle:
    if loader is None:
        try:
            import UnityPy
        except ImportError as exc:  # pragma: no cover
            raise AssetUnavailable("UnityPy is required to export Home render assets") from exc
        UnityPy.config.FALLBACK_UNITY_VERSION = "2022.3.21f1"
        loader = UnityPy.load
    environment = loader(bytes(decoded_bundle))
    output_dir = Path(output_dir)
    hierarchy = UnityTransformHierarchy()
    meshes: dict[str, dict[str, Any]] = {}
    materials: dict[str, dict[str, Any]] = {}
    textures: dict[str, dict[str, Any]] = {}
    nodes: list[dict[str, Any]] = []
    degraded: set[str] = set()
    available_textures = {
        str(getattr(texture, "m_Name", "")): texture
        for obj in getattr(environment, "objects", ())
        if _type_name(obj) == "Texture2D"
        and (texture := _read(obj)) is not None
        and getattr(texture, "m_Name", "")
    }
    exported_fence_parts: set[str] = set()
    anchors = extract_semantic_anchors(environment, hierarchy)
    stack_height = _fixture_stack_height(environment, source_file_names)
    for renderer, mesh, transform in _renderer_sources(environment):
        try:
            if source_file_names is not None and _source_file_name(renderer) not in source_file_names:
                continue
            if root_names is not None and hierarchy.root_name(transform) not in root_names:
                continue
            if root_object_ids is not None and _root_game_object_id(transform, hierarchy) not in root_object_ids:
                continue
            game_object = _game_object(renderer)
            object_name = str(getattr(game_object, "m_Name", ""))
            mesh_name = str(getattr(mesh, "m_Name", ""))
            fence_role = _canonical_fence_part_role(
                asset_name,
                object_name,
                mesh_name,
            )
            if not hierarchy.is_active(transform) and fence_role is None:
                continue
            if fence_role is not None and fence_role in exported_fence_parts:
                continue
            if _is_shadow_render_name(object_name) or _is_shadow_render_name(mesh_name):
                continue
            material_ids: list[str | None] = []
            for pointer in getattr(renderer, "m_Materials", ()) or ():
                material = _read(pointer)
                if material is None:
                    material_ids.append(None)
                    continue
                material_name = str(getattr(material, "m_Name", ""))
                if _is_shadow_render_name(material_name):
                    material_ids.append(None)
                    continue
                value, exported_textures, is_degraded = _material_properties(
                    material,
                    output_dir,
                    available_textures=available_textures,
                )
                materials[value["material_id"]] = value
                textures.update(exported_textures)
                material_ids.append(value["material_id"])
                if is_degraded:
                    degraded.add(f"{asset_name}:material:{value['name']}")
            if not material_ids:
                default = {
                    "material_id": "default",
                    "type": "lambert",
                    "name": "default",
                    "color": [1.0, 0.0, 1.0, 1.0],
                    "transparent": False,
                    "alpha_cutoff": 0.0,
                    "double_sided": True,
                }
                materials["default"] = default
                material_ids.append("default")
                degraded.add(f"{asset_name}:material:missing")
            mesh_value = _export_mesh(mesh, material_ids, output_dir)
            if mesh_value is None:
                degraded.add(f"{asset_name}:mesh:empty")
                continue
            meshes[mesh_value["mesh_id"]] = mesh_value
            if fence_role is None:
                position, rotation, scale = _matrix_to_trs(
                    hierarchy.world_matrix(transform),
                )
                node_name = object_name or asset_name
            else:
                position = [0.0, 0.0, 0.0]
                rotation = [0.0, 0.0, 0.0, 1.0]
                scale = [1.0, 1.0, 1.0]
                node_name = f"__fence_{fence_role}"
                exported_fence_parts.add(fence_role)
            nodes.append({
                "name": node_name,
                "source_root": str(hierarchy.root_name(transform) or ""),
                "asset_name": asset_name,
                "mesh_id": mesh_value["mesh_id"],
                "position": position,
                "rotation": rotation,
                "scale": scale,
            })
        except Exception as exc:
            degraded.add(f"{asset_name}:renderer:{type(exc).__name__}")
    for proxy in collect_static_particle_proxies(environment):
        try:
            renderer = proxy.renderer
            transform = proxy.transform
            if (
                source_file_names is not None
                and _source_file_name(renderer) not in source_file_names
            ):
                continue
            if (
                root_names is not None
                and hierarchy.root_name(transform) not in root_names
            ):
                continue
            if (
                root_object_ids is not None
                and _root_game_object_id(transform, hierarchy)
                not in root_object_ids
            ):
                continue
            if not hierarchy.is_active(transform):
                continue
            if _is_shadow_render_name(proxy.name):
                continue
            mesh = (
                proxy.mesh
                if proxy.render_mode == 4
                else _billboard_mesh(proxy.name)
            )
            material_ids: list[str] = []
            skipped_control_layer = False
            for pointer in getattr(renderer, "m_Materials", ()) or ():
                material = _read(pointer)
                if material is None:
                    continue
                material_name = str(getattr(material, "m_Name", ""))
                if _is_shadow_render_name(material_name):
                    continue
                value, exported_textures, is_degraded = _material_properties(
                    material,
                    output_dir,
                    effect_material=True,
                    available_textures=available_textures,
                )
                if _is_opaque_white_water_control_layer(
                    proxy.name,
                    proxy.category,
                    value,
                ):
                    skipped_control_layer = True
                    continue
                if not value.get("texture_uri"):
                    degraded.add(
                        f"{asset_name}:particle:{proxy.name}:texture"
                    )
                    continue
                materials[value["material_id"]] = value
                textures.update(exported_textures)
                material_ids.append(value["material_id"])
                if is_degraded:
                    degraded.add(
                        f"{asset_name}:particle-material:{value['name']}"
                    )
            if not material_ids:
                if not skipped_control_layer:
                    degraded.add(f"{asset_name}:particle:{proxy.name}:material")
                continue
            mesh_value = _export_mesh(mesh, material_ids, output_dir)
            if mesh_value is None:
                degraded.add(f"{asset_name}:particle:{proxy.name}:mesh")
                continue
            meshes[mesh_value["mesh_id"]] = mesh_value
            position, rotation, scale = _matrix_to_trs(
                hierarchy.world_matrix(transform)
            )
            node = {
                "name": proxy.name,
                "source_root": str(hierarchy.root_name(transform) or ""),
                "asset_name": asset_name,
                "mesh_id": mesh_value["mesh_id"],
                "position": position,
                "rotation": rotation,
                "scale": [
                    scale[index] * proxy.scale[index]
                    for index in range(3)
                ],
                "effect_category": proxy.category,
                "particle_rotation": proxy.rotation_radians,
            }
            if proxy.billboard_mode:
                node["billboard_mode"] = proxy.billboard_mode
            nodes.append(node)
        except Exception as exc:
            degraded.add(
                f"{asset_name}:particle:{proxy.name}:{type(exc).__name__}"
            )
    return ExportedRenderBundle(
        tuple(meshes.values()),
        tuple(materials.values()),
        tuple(textures.values()),
        tuple(nodes),
        tuple(sorted(degraded)),
        anchors,
        stack_height,
    )


def export_grass_texture(
    environment: Any,
    output_dir: Path,
) -> ExportedRenderBundle:
    textures_by_name: dict[str, Any] = {}
    for obj in getattr(environment, "objects", ()):
        if _type_name(obj) != "Texture2D":
            continue
        texture = _read(obj)
        if texture is None:
            continue
        name = str(getattr(texture, "m_Name", "")).lower()
        if name in HOME_GRASS_TEXTURE_NAMES:
            textures_by_name[name] = texture
    for name in HOME_GRASS_TEXTURE_NAMES:
        texture = textures_by_name.get(name)
        if texture is None:
            continue
        exported = _export_texture(texture, Path(output_dir))
        if exported is None:
            continue
        texture_value, texture_uri = exported
        material = {
            "type": "lambert",
            "name": "home-field-grass-source",
            "color": [1.0, 1.0, 1.0, 1.0],
            "transparent": False,
            "alpha_cutoff": 0.0,
            "double_sided": True,
            "texture_uri": texture_uri,
            "texture_name": str(getattr(texture, "m_Name", "")),
        }
        material["material_id"] = hashlib.sha256(json.dumps(
            material,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()).hexdigest()
        return ExportedRenderBundle(
            (),
            (material,),
            (texture_value,),
            (),
        )
    return ExportedRenderBundle(
        (),
        (),
        (),
        (),
        ("grasslands:texture:missing",),
    )


def render_export_worker_count(cpu_count: int | None = None) -> int:
    available = max(1, int(cpu_count or os.cpu_count() or 1))
    return min(3, max(1, available - 1))


def _root_selection(
    environment: Any,
    asset_path: str,
) -> tuple[frozenset[str] | None, frozenset[str] | None, frozenset[int] | None]:
    source_file_names = frozenset(
        str(getattr(getattr(obj, "assets_file", None), "name", ""))
        for obj in getattr(environment, "objects", ())
        if getattr(getattr(obj, "assets_file", None), "name", "")
    ) or None
    normalized_asset = asset_path.lower().strip("/")
    markers = [f"/{normalized_asset}/"]
    if normalized_asset.startswith("mysekai/site/"):
        suffix = normalized_asset.removeprefix("mysekai/site/")
        markers.append(f"/mysekai/site/field/{suffix}/")
    candidates: list[tuple[str, Any]] = []
    for container_path, pointer in getattr(environment, "container", {}).items():
        normalized = str(container_path).replace("\\", "/").lower()
        marker = next((value for value in markers if value in normalized), None)
        if marker is None or not normalized.endswith(".prefab"):
            continue
        relative = normalized.split(marker, 1)[1]
        if (
            "/" not in relative
            or asset_path == HOME_RENDER_ROOM_COMMON_PATH
            or (
                asset_path == HOME_RENDER_FIELD_PATH
                and re.fullmatch(r"obstacle/rank[1-5]\.prefab", relative)
            )
        ):
            candidates.append((relative, pointer))
    exact_name = f"{asset_path.rsplit('/', 1)[-1].lower()}.prefab"
    exact = [item for item in candidates if item[0] == exact_name]
    if asset_path == HOME_RENDER_FIELD_PATH:
        selected_candidates = [
            item
            for item in candidates
            if item[0] == exact_name
            or re.fullmatch(r"obstacle/rank[1-5]\.prefab", item[0])
        ]
    else:
        selected_candidates = exact or candidates
    selected = tuple(pointer for _relative, pointer in selected_candidates)
    game_objects = tuple(
        game_object
        for game_object in (_read(pointer) for pointer in selected)
        if game_object is not None
    )
    root_names = frozenset(
        str(getattr(game_object, "m_Name", ""))
        for game_object in game_objects
        if getattr(game_object, "m_Name", "")
    ) or None
    root_ids = frozenset(_game_object_id(game_object) for game_object in game_objects) or None
    return source_file_names, root_names, root_ids


def _load_environment(loader: Callable[..., Any], payloads: Sequence[bytes]) -> Any:
    if len(payloads) == 1:
        return loader(payloads[0])
    return loader(*payloads)


def _sunny_sky_background(
    bundles: HomeRenderBundleSet,
    *,
    loader: Callable[..., Any] | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """Read the sunny sky ramp used by the game from environment/common."""
    if HOME_RENDER_ENVIRONMENT_COMMON_PATH not in bundles.closures:
        return None
    if loader is None:
        try:
            import UnityPy
        except ImportError as exc:  # pragma: no cover
            raise AssetUnavailable(
                "UnityPy is required to read the MySekai sky ramp"
            ) from exc
        UnityPy.config.FALLBACK_UNITY_VERSION = "2022.3.21f1"
        loader = UnityPy.load
    payloads = tuple(
        bundles.bundle_bytes(item)
        for item in bundles.bundle_group(HOME_RENDER_ENVIRONMENT_COMMON_PATH)
    )
    environment = _load_environment(loader, payloads)
    for obj in getattr(environment, "objects", ()):
        if _type_name(obj) != "MonoBehaviour":
            continue
        try:
            value = obj.read_typetree()
        except Exception:
            continue
        if not isinstance(value, Mapping) or value.get("m_Name") != "ramp_sky_001":
            continue
        gradient = value.get("_gradient")
        if not isinstance(gradient, Mapping):
            continue
        key_count = max(0, min(8, int(gradient.get("m_NumColorKeys") or 0)))
        keys: list[tuple[int, tuple[float, float, float]]] = []
        for index in range(key_count):
            color = gradient.get(f"key{index}")
            if not isinstance(color, Mapping):
                continue
            try:
                rgb = tuple(float(color[channel]) for channel in ("r", "g", "b"))
                time_value = int(gradient.get(f"ctime{index}") or 0)
            except (KeyError, TypeError, ValueError):
                continue
            if all(math.isfinite(component) for component in rgb):
                keys.append((time_value, rgb))
        if len(keys) >= 2:
            keys.sort(key=lambda item: item[0])

            def sample(position: float) -> tuple[float, float, float]:
                tick = max(0.0, min(1.0, position)) * 65535.0
                if tick <= keys[0][0]:
                    return keys[0][1]
                for previous, current in zip(keys, keys[1:]):
                    if tick <= current[0]:
                        span = max(1, current[0] - previous[0])
                        ratio = (tick - previous[0]) / span
                        return tuple(
                            previous[1][channel] * (1.0 - ratio)
                            + current[1][channel] * ratio
                            for channel in range(3)
                        )
                return keys[-1][1]

            # The full sunny ramp ends in white at the horizon.  A top-down
            # orbit has no visible horizon, so use the same portion sampled by
            # the upper sky instead of turning the lower half of the GIF white.
            return sample(0.0), sample(24.0 / 31.0)
    return None


def _export_asset_with_loader(
    asset_path: str,
    payloads: Sequence[bytes],
    output_dir: Path,
    loader: Callable[..., Any],
) -> ExportedRenderBundle:
    environment = _load_environment(loader, payloads)
    if asset_path == HOME_RENDER_GRASS_PATH:
        return export_grass_texture(environment, output_dir)
    root_environment = loader(payloads[-1])
    source_file_names, root_names, root_ids = _root_selection(
        root_environment,
        asset_path,
    )
    exported = export_render_bundle(
        payloads[-1],
        asset_path.rsplit("/", 1)[-1],
        output_dir,
        loader=lambda _payload: environment,
        source_file_names=source_file_names,
        root_names=root_names,
        root_object_ids=root_ids,
    )
    if asset_path.startswith("mysekai/site/field/my_room_asset/skin/"):
        available_textures = {
            str(getattr(texture, "m_Name", "")): texture
            for obj in getattr(environment, "objects", ())
            if _type_name(obj) == "Texture2D"
            and (texture := _read(obj)) is not None
            and getattr(texture, "m_Name", "")
        }
        materials = {item["material_id"]: dict(item) for item in exported.materials}
        textures = {item["texture_id"]: dict(item) for item in exported.textures}
        degraded = set(exported.degraded_assets)
        for obj in getattr(environment, "objects", ()):
            if _type_name(obj) != "Material":
                continue
            material = _read(obj)
            name = str(getattr(material, "m_Name", ""))
            if not ("_floor_floor1" in name or "_wall_wall1" in name):
                continue
            value, material_textures, is_degraded = _material_properties(
                material,
                output_dir,
                available_textures=available_textures,
            )
            materials[value["material_id"]] = value
            textures.update(material_textures)
            if is_degraded:
                degraded.add(f"{asset_path}:material:{name}")
        exported = ExportedRenderBundle(
            exported.meshes,
            tuple(materials.values()),
            tuple(textures.values()),
            exported.nodes,
            tuple(sorted(degraded)),
            exported.anchors,
            exported.stack_height,
        )
    return exported


def _export_render_asset_worker(
    asset_path: str,
    asset_version: str,
    bundle_files: tuple[str, ...],
    cache_root_value: str,
) -> str:
    try:
        import UnityPy
    except ImportError as exc:  # pragma: no cover
        raise AssetUnavailable("UnityPy is required to export Home render assets") from exc
    UnityPy.config.FALLBACK_UNITY_VERSION = "2022.3.21f1"
    cache_root = Path(cache_root_value)
    temporary = cache_root / ".workers" / f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
    temporary.mkdir(parents=True)
    try:
        payloads = tuple(
            decode_mysekai_bundle(Path(path).read_bytes())
            for path in bundle_files
        )
        exported = _export_asset_with_loader(
            asset_path,
            payloads,
            temporary,
            UnityPy.load,
        )
        publish_render_export_cache(
            cache_root,
            asset_path=asset_path,
            asset_version=asset_version,
            exported=exported,
            source_dir=temporary,
        )
        return asset_path
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def _normalize_bundle_path(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    path = value.replace("\\", "/").strip("/")
    if not path or ".." in path.split("/"):
        return None
    return path


async def _run_sync_complete(callback: Callable[..., Any], *args: Any) -> Any:
    worker = asyncio.create_task(asyncio.to_thread(callback, *args))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        try:
            await worker
        except Exception:
            pass
        raise


async def ensure_home_render_bundles(
    client: Any,
    *,
    server_config_id: int,
    server: str,
    app_version: str,
    asset_version: str,
    layout: HomeLayout,
    root: Path | None = None,
    provider: Any | None = None,
    asset_version_url: str = "",
    asset_info_url: str = "",
    asset_bundle_url: str = "",
    asset_aes_key: bytes = b"",
    asset_aes_iv: bytes = b"",
    continue_on_error: bool = False,
    required_roots: Sequence[str] | None = None,
) -> HomeRenderBundleSet:
    if provider is None:
        if str(server) != "cn":
            raise AssetUnavailable(
                f"Home render bundle provider is required for region {server!r}"
            )
        provider = NuverseAssetBundleProvider(
            client,
            app_version,
            version_url=asset_version_url,
            info_url=asset_info_url,
            bundle_url=asset_bundle_url,
            aes_key=asset_aes_key,
            aes_iv=asset_aes_iv,
        )
    layout_site_id = int(getattr(layout, "site_id", 1))
    if required_roots is not None:
        roots = tuple(dict.fromkeys(str(value) for value in required_roots))
    elif layout_site_id == 1:
        roots = (
            HOME_RENDER_FIELD_PATH,
            HOME_RENDER_GRASS_PATH,
            HOME_RENDER_ENVIRONMENT_COMMON_PATH,
            f"mysekai/site/house/lv_{layout.site_level:02d}",
            *(f"{HOME_RENDER_FIXTURE_PREFIX}/{name}" for name in sorted({row.asset_name for row in layout.fixtures if row.asset_name})),
        )
    else:
        surfaces = {
            str(kind): (int(fixture_id), int(texture_id), str(asset_name))
            for kind, fixture_id, texture_id, asset_name in layout.surface_appearances
        }
        floor = surfaces.get("floor_appearance")
        wall = surfaces.get("wall_appearance")
        if not floor or not wall or not floor[2] or not wall[2]:
            raise AssetUnavailable("room surface appearances are incomplete")
        roots = (
            HOME_RENDER_ROOM_FIELD_PATH,
            HOME_RENDER_ROOM_COMMON_PATH,
            f"mysekai/site/field/my_room_asset/skin/{floor[2]}",
            f"mysekai/site/field/my_room_asset/skin/{wall[2]}",
            *(f"{HOME_RENDER_FIXTURE_PREFIX}/{name}" for name in sorted({row.asset_name for row in layout.fixtures if row.asset_name})),
        )
    roots = tuple(dict.fromkeys((*roots, *_canvas_bundle_roots(layout))))
    resolving: set[str] = set()
    closure_cache: dict[str, tuple[str, ...]] = {}

    async def resolve(path: str) -> tuple[str, ...]:
        normalized = _normalize_bundle_path(path)
        if normalized is None:
            return ()
        cached = closure_cache.get(normalized)
        if cached is not None:
            return cached
        if normalized in resolving:
            raise AssetUnavailable(f"Cyclic Home render bundle dependency: {normalized}")
        resolving.add(normalized)
        try:
            entry = await provider.bundle_entry(normalized)
            ordered: list[str] = []
            seen: set[str] = set()
            for key in _DEPENDENCY_KEYS:
                values = entry.get(key)
                if not isinstance(values, list):
                    continue
                for value in values:
                    dependency = _normalize_bundle_path(value)
                    if dependency is not None:
                        for item in await resolve(dependency):
                            if item not in seen:
                                seen.add(item)
                                ordered.append(item)
            ordered.append(normalized)
            closure_cache[normalized] = tuple(ordered)
            return closure_cache[normalized]
        finally:
            resolving.discard(normalized)

    closures: dict[str, tuple[str, ...]] = {}
    failed_roots: dict[str, str] = {}
    for path in roots:
        try:
            closures[path] = await resolve(path)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not continue_on_error:
                raise
            failed_roots[path] = f"{type(exc).__name__}: {exc}"
    ordered = list(dict.fromkeys(
        item
        for root_path in closures
        for item in closures[root_path]
    ))

    cache_root = Path(root) if root is not None else PROJECT_ROOT / "data" / "mysekai" / "home_assets"
    bundle_root = cache_root / str(int(server_config_id)) / str(asset_version) / "bundles"
    targets: dict[str, Path] = {}
    for path in ordered:
        digest = hashlib.sha256(path.encode("utf-8")).hexdigest()
        targets[path] = bundle_root / f"{digest}.bundle"

    async def download(path: str, target: Path) -> None:
        digest = hashlib.sha256(path.encode("utf-8")).hexdigest()
        metadata = bundle_root / f"{digest}.json"
        download_to_cache = getattr(provider, "download_bundle", None)
        if callable(download_to_cache):
            await download_to_cache(path, target, metadata)
        else:
            if target.is_file():
                return
            payload = await provider.fetch_bundle(path)
            await _run_sync_complete(_atomic_write, target, bytes(payload))

    pending = tuple(
        (path, target)
        for path, target in targets.items()
    )
    results = await asyncio.gather(*(
        download(path, target)
        for path, target in pending
    ), return_exceptions=True)
    failed_downloads: dict[str, Exception] = {}
    for (path, _target), result in zip(pending, results):
        if isinstance(result, asyncio.CancelledError):
            raise result
        if isinstance(result, Exception):
            failed_downloads[path] = result
    if failed_downloads and not continue_on_error:
        raise next(iter(failed_downloads.values()))

    successful_closures: dict[str, tuple[str, ...]] = {}
    for root_path, closure in closures.items():
        failures = [
            (path, failed_downloads[path])
            for path in closure
            if path in failed_downloads
        ]
        if failures:
            failed_roots[root_path] = "; ".join(
                f"{path}: {type(exc).__name__}: {exc}"
                for path, exc in failures
            )
            continue
        successful_closures[root_path] = closure

    successful_paths = tuple(
        path
        for path in ordered
        if path not in failed_downloads and targets[path].is_file()
    )

    def publish_metadata() -> dict[str, Path]:
        files: dict[str, Path] = {}
        for path in successful_paths:
            target = targets[path]
            digest = hashlib.sha256(path.encode("utf-8")).hexdigest()
            metadata = bundle_root / f"{digest}.json"
            if not metadata.is_file():
                _atomic_write(metadata, json.dumps({
                    "path": path,
                    "file_size": target.stat().st_size,
                }, sort_keys=True).encode("utf-8"))
            files[path] = target
        return files

    files = await _run_sync_complete(publish_metadata)
    return HomeRenderBundleSet(
        bundle_root,
        successful_paths,
        files,
        successful_closures,
        failed_roots,
    )


def _compose_y_placement(
    node: Mapping[str, Any],
    transform: HomePlacementTransform,
) -> dict[str, Any]:
    angle = math.radians(transform.rotation_y)
    cosine, sine = math.cos(angle), math.sin(angle)
    px, py, pz = (float(value) for value in node.get("position", (0, 0, 0)))
    px *= transform.scale
    py *= transform.scale
    pz *= transform.scale
    position = [
        transform.x + cosine * px + sine * pz,
        transform.y + py,
        transform.z - sine * px + cosine * pz,
    ]
    half = angle / 2.0
    placement = (0.0, math.sin(half), 0.0, math.cos(half))
    qx, qy, qz, qw = (float(value) for value in node.get("rotation", (0, 0, 0, 1)))
    ax, ay, az, aw = placement
    rotation = [
        aw * qx + ax * qw + ay * qz - az * qy,
        aw * qy - ax * qz + ay * qw + az * qx,
        aw * qz + ax * qy - ay * qx + az * qw,
        aw * qw - ax * qx - ay * qy - az * qz,
    ]
    result = dict(node)
    result["position"] = position
    result["rotation"] = rotation
    result["scale"] = [
        float(value) * transform.scale
        for value in node.get("scale", (1, 1, 1))
    ]
    return result


WATER_SURFACE_LIFT = 0.08
WATER_SURFACE_Y_LIMIT = 0.12
FENCE_ASSET_TOKEN = "_fence_"
INDOOR_STACKING_OVERLAP_THRESHOLD = 0.20
INDOOR_STACKING_EPSILON = 0.001
TRANSPARENT_BLOCK_MIN_OPACITY = 0.09
TRANSPARENT_BLOCK_MAX_OPACITY = 0.50
TRANSPARENT_BLOCK_FRESNEL_POWER = 5.0


def _fixture_material(
    source: Mapping[str, Any],
    placement: HomeFixturePlacement,
) -> dict[str, Any]:
    material = dict(source)
    if placement.handle_type.lower() == "block_transparent":
        material.update({
            "color": [1.0, 1.0, 1.0, 1.0],
            "transparent": True,
            "fresnel_min_opacity": TRANSPARENT_BLOCK_MIN_OPACITY,
            "fresnel_max_opacity": TRANSPARENT_BLOCK_MAX_OPACITY,
            "fresnel_power": TRANSPARENT_BLOCK_FRESNEL_POWER,
        })
    return material


def _cached_canvas_texture_is_valid(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return path.stat().st_size > 64
    except (OSError, ValueError):
        return False


def _extract_canvas_textures(
    layout: HomeLayout,
    bundles: HomeRenderBundleSet,
    output_dir: Path,
    *,
    loader: Callable[..., Any] | None = None,
) -> dict[str, dict[str, Any]]:
    requests: dict[tuple[str, str], list[str]] = {}
    for placement in layout.fixtures:
        reference = _canvas_texture_reference(placement)
        if reference is not None:
            requests.setdefault(reference, []).append(placement.unique_id)
    if not requests:
        return {}
    if loader is None:
        try:
            import UnityPy
        except ImportError as exc:  # pragma: no cover
            raise AssetUnavailable("UnityPy is required to export canvas cards") from exc
        UnityPy.config.FALLBACK_UNITY_VERSION = "2022.3.21f1"
        loader = UnityPy.load

    cache_root = (
        bundles.root.parent
        / f"canvas_textures-v{CANVAS_TEXTURE_CACHE_VERSION}"
    )
    cached_paths: dict[tuple[str, str], Path] = {}
    missing_by_bundle: dict[str, set[str]] = {}
    for bundle_path, texture_name in requests:
        identity = hashlib.sha256(
            f"{bundle_path}\0{texture_name}".encode("utf-8")
        ).hexdigest()
        path = cache_root / f"{identity}.png"
        if _cached_canvas_texture_is_valid(path):
            cached_paths[(bundle_path, texture_name)] = path
        else:
            path.unlink(missing_ok=True)
            missing_by_bundle.setdefault(bundle_path, set()).add(texture_name)

    for bundle_path, texture_names in missing_by_bundle.items():
        if bundle_path not in bundles.closures:
            continue
        environment = _load_environment(loader, tuple(
            bundles.bundle_bytes(item)
            for item in bundles.bundle_group(bundle_path)
        ))
        available: dict[str, Any] = {}
        for obj in getattr(environment, "objects", ()):
            if _type_name(obj) != "Texture2D":
                continue
            texture = _read(obj)
            name = str(getattr(texture, "m_Name", "")) if texture is not None else ""
            if name in texture_names:
                available[name] = texture
        for texture_name in texture_names:
            texture = available.get(texture_name)
            if texture is None or (png := _texture_png(texture)) is None:
                continue
            identity = hashlib.sha256(
                f"{bundle_path}\0{texture_name}".encode("utf-8")
            ).hexdigest()
            path = cache_root / f"{identity}.png"
            _atomic_write(path, png)
            cached_paths[(bundle_path, texture_name)] = path

    manifests: dict[str, dict[str, Any]] = {}
    staged: dict[tuple[str, str], dict[str, Any]] = {}
    for reference, unique_ids in requests.items():
        path = cached_paths.get(reference)
        if path is None or not _cached_canvas_texture_is_valid(path):
            continue
        manifest = staged.get(reference)
        if manifest is None:
            png = path.read_bytes()
            digest = hashlib.sha256(png).hexdigest()
            uri = f"texture/{digest}.png"
            target = output_dir / uri
            if not target.is_file():
                _atomic_write(target, png)
            with Image.open(io.BytesIO(png)) as image:
                width, height = image.size
            manifest = {
                "texture_id": digest,
                "name": reference[1],
                "uri": uri,
                "width": int(width),
                "height": int(height),
            }
            staged[reference] = manifest
        for unique_id in unique_ids:
            manifests[unique_id] = manifest
    return manifests


def _apply_canvas_texture(
    node: Mapping[str, Any],
    placement: HomeFixturePlacement,
    texture: Mapping[str, Any] | None,
    meshes: dict[str, dict[str, Any]],
    materials: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    result = dict(node)
    if texture is None or int(placement.fixture_id) not in CANVAS_FIXTURE_IDS:
        return result
    source_mesh = meshes.get(str(result.get("mesh_id") or ""))
    if source_mesh is None:
        return result
    overrides: dict[str, str] = {}
    for submesh in source_mesh.get("submeshes", ()):
        source_id = str(submesh.get("material_id") or "")
        source = materials.get(source_id)
        material_name = str((source or {}).get("name") or "").lower()
        if source is None or "canvas" not in material_name or "_main" not in material_name:
            continue
        material = dict(source)
        material.update({
            "texture_uri": str(texture["uri"]),
            "texture_name": str(texture["name"]),
            "color": [1.0, 1.0, 1.0, 1.0],
            "transparent": True,
            "alpha_cutoff": 0.02,
            "double_sided": False,
        })
        material.pop("material_id", None)
        material_id = hashlib.sha256(json.dumps(
            material,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()).hexdigest()
        material["material_id"] = material_id
        materials[material_id] = material
        overrides[source_id] = material_id
    if not overrides:
        return result
    mesh = dict(source_mesh)
    mesh["submeshes"] = [
        {
            **dict(submesh),
            "material_id": overrides.get(
                str(submesh.get("material_id") or ""),
                submesh.get("material_id"),
            ),
        }
        for submesh in source_mesh.get("submeshes", ())
    ]
    mesh_id = hashlib.sha256(json.dumps({
        "source": source_mesh.get("mesh_id"),
        "canvas_texture": str(texture.get("texture_id") or texture.get("uri")),
        "overrides": sorted(overrides.items()),
    }, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    mesh["mesh_id"] = mesh_id
    meshes[mesh_id] = mesh
    result["mesh_id"] = mesh_id
    return result


@dataclass(slots=True)
class _IndoorStackRecord:
    placement: HomeFixturePlacement
    nodes: list[dict[str, Any]]
    bounds: tuple[float, float, float, float, float, float]
    root_y: float
    stack_height: float | None


def _mesh_positions(
    output_dir: Path,
    mesh: Mapping[str, Any],
    cache: dict[str, tuple[tuple[float, float, float], ...]],
) -> tuple[tuple[float, float, float], ...]:
    mesh_id = str(mesh.get("mesh_id") or "")
    cached = cache.get(mesh_id)
    if cached is not None:
        return cached
    value = mesh.get("positions") or {}
    uri = str(value.get("uri") or "")
    if not uri:
        cache[mesh_id] = ()
        return ()
    data = (output_dir / uri).read_bytes()
    if len(data) % 12:
        raise AssetUnavailable(f"invalid mesh positions: {uri}")
    positions = tuple(struct.iter_unpack("<fff", data))
    cache[mesh_id] = positions
    return positions


def _fixture_world_bounds(
    output_dir: Path,
    nodes: Sequence[Mapping[str, Any]],
    meshes: Mapping[str, Mapping[str, Any]],
    position_cache: dict[str, tuple[tuple[float, float, float], ...]],
) -> tuple[float, float, float, float, float, float] | None:
    minimum = [math.inf, math.inf, math.inf]
    maximum = [-math.inf, -math.inf, -math.inf]
    found = False
    for node in nodes:
        mesh = meshes.get(str(node.get("mesh_id") or ""))
        if mesh is None:
            continue
        px, py, pz = (float(value) for value in node.get("position", (0, 0, 0)))
        sx, sy, sz = (float(value) for value in node.get("scale", (1, 1, 1)))
        qx, qy, qz, qw = (float(value) for value in node.get("rotation", (0, 0, 0, 1)))
        length = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if length > 1e-12:
            qx, qy, qz, qw = (value / length for value in (qx, qy, qz, qw))
        xx, yy, zz = qx * qx, qy * qy, qz * qz
        xy, xz, yz = qx * qy, qx * qz, qy * qz
        wx, wy, wz = qw * qx, qw * qy, qw * qz
        rotation = (
            (1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)),
            (2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)),
            (2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)),
        )
        for x, y, z in _mesh_positions(output_dir, mesh, position_cache):
            x, y, z = x * sx, y * sy, z * sz
            world = (
                px + rotation[0][0] * x + rotation[0][1] * y + rotation[0][2] * z,
                py + rotation[1][0] * x + rotation[1][1] * y + rotation[1][2] * z,
                pz + rotation[2][0] * x + rotation[2][1] * y + rotation[2][2] * z,
            )
            if not all(math.isfinite(value) for value in world):
                continue
            found = True
            for axis, value in enumerate(world):
                minimum[axis] = min(minimum[axis], value)
                maximum[axis] = max(maximum[axis], value)
    if not found:
        return None
    return (
        minimum[0], minimum[1], minimum[2],
        maximum[0], maximum[1], maximum[2],
    )


def _xz_overlap_ratio(
    first: tuple[float, float, float, float, float, float],
    second: tuple[float, float, float, float, float, float],
) -> float:
    min_x = max(first[0], second[0])
    max_x = min(first[3], second[3])
    min_z = max(first[2], second[2])
    max_z = min(first[5], second[5])
    if min_x > max_x or min_z > max_z:
        return 0.0
    first_area = (first[3] - first[0]) * (first[5] - first[2])
    second_area = (second[3] - second[0]) * (second[5] - second[2])
    denominator = min(first_area, second_area)
    if denominator <= 1e-12:
        return 0.0
    return (max_x - min_x) * (max_z - min_z) / denominator


def _apply_indoor_fixture_stacking(records: Sequence[_IndoorStackRecord]) -> None:
    bases = [
        record
        for record in records
        if record.placement.put_type in {"put_base", "put_either"}
    ]
    for target in sorted(
        (
            record
            for record in records
            if record.placement.put_type == "put_target"
            or (
                record.placement.put_type == "put_either"
                and record.placement.y > 0.0
            )
        ),
        key=lambda record: record.root_y,
    ):
        selected_base: _IndoorStackRecord | None = None
        support_top: float | None = None
        for base in bases:
            if base is target:
                continue
            if _xz_overlap_ratio(target.bounds, base.bounds) < INDOOR_STACKING_OVERLAP_THRESHOLD:
                continue
            base_top = (
                base.root_y + base.stack_height * FIXTURE_ROOT_SCALE
                if base.stack_height is not None and base.stack_height > 0.0
                else base.bounds[4]
            )
            if base_top > target.root_y + INDOOR_STACKING_EPSILON:
                continue
            if support_top is None or base_top > support_top:
                support_top = base_top
                selected_base = base
        if support_top is None or selected_base is None:
            continue
        if selected_base.stack_height is not None:
            # The client places the target root at FixtureBundleMeta.stackHeight.
            # Renderer bounds can include taller structural or helper geometry.
            offset = support_top - target.root_y
        else:
            offset = support_top - target.bounds[1] + INDOOR_STACKING_EPSILON
        for node in target.nodes:
            position = list(node.get("position") or (0.0, 0.0, 0.0))
            position[1] = float(position[1]) + offset
            node["position"] = position
        value = target.bounds
        target.bounds = (
            value[0], value[1] + offset, value[2],
            value[3], value[4] + offset, value[5],
        )
        target.root_y += offset


def _water_render_lift(node: Mapping[str, Any]) -> float:
    """Return a render-only lift for water planes buried in fixture geometry."""
    if str(node.get("effect_category") or "").strip().lower() != "water":
        return 0.0
    position = node.get("position")
    if not isinstance(position, Sequence) or len(position) < 2:
        return 0.0
    try:
        y = float(position[1])
    except (TypeError, ValueError):
        return 0.0
    return WATER_SURFACE_LIFT if y <= WATER_SURFACE_Y_LIMIT else 0.0


def _skip_pool_noise_layer(node: Mapping[str, Any]) -> bool:
    """Skip the high-frequency additive noise layer on the Pierce pool.

    This particular effect samples a tiled noise texture additively.  With a
    CPU renderer and a moving orbit camera it produces temporal shimmer, while
    the pool's normal water layers still provide the visible surface.
    """
    return (
        str(node.get("asset_name") or "") == "mdl_ext0019_pierce_pool1"
        and str(node.get("name") or "").lower().endswith("water_01")
    )


def _fence_part_nodes(
    nodes: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any] | None]:
    by_name = {
        str(node.get("name") or "").strip().lower(): dict(node)
        for node in nodes
        if str(node.get("name") or "").strip()
    }
    return {
        "post": (
            by_name.get("__fence_post")
            or by_name.get("left")
            or by_name.get("right")
        ),
        "short": (
            by_name.get("__fence_short")
            or by_name.get("default")
        ),
        "long": (
            by_name.get("__fence_long")
            or by_name.get("default")
        ),
    }


def _fence_neighbor_links(
    point: tuple[float, float],
    points: set[tuple[float, float]],
) -> tuple[tuple[float, float, int], ...]:
    """Match the client's raw-point step-1/step-2 fence graph."""
    x, z = (float(point[0]), float(point[1]))
    links: list[tuple[float, float, int]] = []
    for step in (1, 2):
        for dx, dz in ((step, 0), (0, step)):
            candidate = (
                round(x + dx, 6),
                round(z + dz, 6),
            )
            if candidate in points:
                links.append((candidate[0], candidate[1], step))
    return tuple(links)


def _is_fence_placement(placement: HomeFixturePlacement) -> bool:
    handle_type = str(placement.handle_type or "").strip().lower()
    asset_name = str(placement.asset_name or "").strip().lower()
    return handle_type == "fence" or FENCE_ASSET_TOKEN in asset_name


def _compose_fence_beam(
    node: Mapping[str, Any],
    target_transform: HomePlacementTransform,
    source_point: tuple[float, float],
    target_point: tuple[float, float],
) -> dict[str, Any]:
    dx = float(target_point[0]) - float(source_point[0])
    dz = float(target_point[1]) - float(source_point[1])
    beam_transform = HomePlacementTransform(
        x=target_transform.x,
        y=target_transform.y,
        z=target_transform.z,
        rotation_y=180.0 if abs(dx) > abs(dz) else 90.0,
        scale=target_transform.scale,
    )
    beam = dict(node)
    beam["position"] = [0.0, 0.0, 0.0]
    return _compose_y_placement(beam, beam_transform)


def _apply_texture_variant(
    node: Mapping[str, Any],
    texture_id: int,
    meshes: dict[str, dict[str, Any]],
    materials: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    result = dict(node)
    source_mesh = meshes.get(str(result.get("mesh_id") or ""))
    if source_mesh is None or int(texture_id) <= 0:
        return result
    overrides: dict[str, str] = {}
    for submesh in source_mesh.get("submeshes", ()):
        source_id = str(submesh.get("material_id") or "")
        source = materials.get(source_id)
        variant = (
            (source or {}).get("texture_variants") or {}
        ).get(str(int(texture_id)))
        if not source or not isinstance(variant, Mapping) or not variant.get("uri"):
            continue
        if str(variant["uri"]) == str(source.get("texture_uri") or ""):
            continue
        material = dict(source)
        material["texture_uri"] = str(variant["uri"])
        material["texture_name"] = str(variant.get("name") or "")
        material.pop("material_id", None)
        material_id = hashlib.sha256(json.dumps(
            material,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()).hexdigest()
        material["material_id"] = material_id
        materials[material_id] = material
        overrides[source_id] = material_id
    if not overrides:
        return result
    mesh = dict(source_mesh)
    mesh["submeshes"] = [
        {
            **dict(submesh),
            "material_id": overrides.get(
                str(submesh.get("material_id") or ""),
                submesh.get("material_id"),
            ),
        }
        for submesh in source_mesh.get("submeshes", ())
    ]
    mesh_id = hashlib.sha256(json.dumps({
        "source": source_mesh.get("mesh_id"),
        "overrides": sorted(overrides.items()),
    }, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    mesh["mesh_id"] = mesh_id
    meshes[mesh_id] = mesh
    result["mesh_id"] = mesh_id
    return result


def _scale_scene_root(node: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(node)
    result["position"] = [
        float(value) * FIXTURE_ROOT_SCALE
        for value in node.get("position", (0, 0, 0))
    ]
    result["scale"] = [
        float(value) * FIXTURE_ROOT_SCALE
        for value in node.get("scale", (1, 1, 1))
    ]
    return result


def _should_render_static_home_node(
    asset_path: str,
    node: Mapping[str, Any],
    *,
    site_level: int,
) -> bool:
    normalized_path = str(asset_path or "").replace("\\", "/").lower()
    if normalized_path.startswith("mysekai/site/house/"):
        return False
    if normalized_path == HOME_RENDER_FIELD_PATH:
        # The field prefab contains the non-editable ground/side meshes and
        # detached vegetation that form the client's complete outer scenery.
        # Collision, navigation and other helpers have no MeshRenderer and are
        # already excluded by the Unity exporter.
        source_root = str(node.get("source_root") or "").strip().lower()
        if source_root == "home":
            return True
        return source_root == f"rank{int(site_level)}"
    return True


def _render_export_cache_root(
    bundles: HomeRenderBundleSet,
    asset_path: str,
) -> Path:
    version = (
        HOME_RENDER_FIELD_EXPORTER_VERSION
        if asset_path == HOME_RENDER_FIELD_PATH
        else HOME_RENDER_EXPORTER_VERSION
    )
    return bundles.root.parent / f"render_exports-v{version}"


def ensure_home_render_exports(
    bundles: HomeRenderBundleSet,
    asset_paths: Iterable[str],
    *,
    asset_version: str,
    loader: Callable[..., Any] | None = None,
    executor_factory: Callable[..., Any] | None = None,
    cpu_count: int | None = None,
    continue_on_error: bool = False,
) -> tuple[dict[str, CachedRenderExport], HomeRenderExportReport]:
    paths = tuple(dict.fromkeys(asset_paths))
    for path in paths:
        if path not in bundles.closures:
            raise ValueError(f"Home render bundle closure is missing: {path}")

    started = time.perf_counter()
    cached_exports = {
        path: cached
        for path in paths
        if (cached := load_render_export_cache(
            _render_export_cache_root(bundles, path),
            asset_path=path,
            asset_version=asset_version,
        )) is not None
    }
    misses = [path for path in paths if path not in cached_exports]
    failed: dict[str, str] = {}

    def record_failure(path: str, exc: Exception) -> None:
        failed[path] = f"{type(exc).__name__}: {exc}"

    if loader is not None:
        for path in misses:
            cache_root = _render_export_cache_root(bundles, path)
            temporary = cache_root / ".inprocess" / uuid.uuid4().hex
            temporary.mkdir(parents=True)
            try:
                payloads = tuple(
                    bundles.bundle_bytes(item)
                    for item in bundles.bundle_group(path)
                )
                exported = _export_asset_with_loader(
                    path,
                    payloads,
                    temporary,
                    loader,
                )
                cached_exports[path] = publish_render_export_cache(
                    cache_root,
                    asset_path=path,
                    asset_version=asset_version,
                    exported=exported,
                    source_dir=temporary,
                )
            except Exception as exc:
                if not continue_on_error:
                    raise
                record_failure(path, exc)
            finally:
                shutil.rmtree(temporary, ignore_errors=True)
    elif misses:
        pool_factory = executor_factory or ProcessPoolExecutor
        with pool_factory(max_workers=render_export_worker_count(cpu_count)) as executor:
            futures = {
                executor.submit(
                    _export_render_asset_worker,
                    path,
                    str(asset_version),
                    tuple(str(bundles.files[item]) for item in bundles.bundle_group(path)),
                    str(_render_export_cache_root(bundles, path)),
                ): path
                for path in misses
            }
            for future in as_completed(futures):
                path = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    if not continue_on_error:
                        raise
                    record_failure(path, exc)
        for path in misses:
            if path in failed:
                continue
            try:
                cached = load_render_export_cache(
                    _render_export_cache_root(bundles, path),
                    asset_path=path,
                    asset_version=asset_version,
                )
                if cached is None:
                    raise AssetUnavailable(
                        f"Home render export cache was not published: {path}",
                    )
                cached_exports[path] = cached
            except Exception as exc:
                if not continue_on_error:
                    raise
                record_failure(path, exc)

    return cached_exports, HomeRenderExportReport(
        cache_hits=len(paths) - len(misses),
        cache_misses=len(misses),
        worker_count=(
            render_export_worker_count(cpu_count)
            if loader is None and misses
            else (1 if misses else 0)
        ),
        elapsed_seconds=time.perf_counter() - started,
        failed=failed,
    )


def export_home_scene(
    layout: HomeLayout,
    bundles: HomeRenderBundleSet,
    output_dir: Path,
    *,
    asset_version: str,
    loader: Callable[..., Any] | None = None,
    executor_factory: Callable[..., Any] | None = None,
    cpu_count: int | None = None,
    timing_reporter: Callable[[str, float, Mapping[str, Any]], None] | None = None,
    include_outer_scenery: bool = True,
) -> HomeSceneManifest:
    if layout.site_id != 1:
        return export_room_scene(
            layout,
            bundles,
            output_dir,
            asset_version=asset_version,
            loader=loader,
            executor_factory=executor_factory,
            cpu_count=cpu_count,
            timing_reporter=timing_reporter,
        )
    output_dir = Path(output_dir)
    static_roots = [f"mysekai/site/house/lv_{layout.site_level:02d}"]
    if include_outer_scenery:
        static_roots.insert(0, HOME_RENDER_FIELD_PATH)
    roots = [*static_roots, HOME_RENDER_GRASS_PATH]
    roots.extend(f"{HOME_RENDER_FIXTURE_PREFIX}/{name}" for name in sorted({row.asset_name for row in layout.fixtures if row.asset_name}))
    cached_exports, export_report = ensure_home_render_exports(
        bundles,
        roots,
        asset_version=asset_version,
        loader=loader,
        executor_factory=executor_factory,
        cpu_count=cpu_count,
    )
    if timing_reporter is not None:
        timing_reporter("asset_export", export_report.elapsed_seconds, {
            "cache_hits": export_report.cache_hits,
            "cache_misses": export_report.cache_misses,
            "worker_count": export_report.worker_count,
        })
    assembly_started = time.perf_counter()
    for cached in cached_exports.values():
        stage_render_export_files(cached, output_dir)
    exports = {
        path: cached_exports[path].exported
        for path in roots
    }
    meshes: dict[str, dict[str, Any]] = {}
    materials: dict[str, dict[str, Any]] = {}
    nodes: list[dict[str, Any]] = []
    degraded: set[str] = set()
    canvas_textures = _extract_canvas_textures(
        layout,
        bundles,
        output_dir,
        loader=loader,
    )
    sunny_background = _sunny_sky_background(bundles, loader=loader)
    if sunny_background is None:
        # Preserve a pleasant result if a future bundle changes the ramp
        # serialization while still preferring the actual game asset above.
        sunny_background = (
            (0.635294, 0.841928, 0.984314),
            (0.779525, 0.904441, 0.990517),
        )
        degraded.add("environment:ramp_sky_001")
    ground_mesh, ground_material, ground_node = _build_home_ground(
        layout,
        exports[HOME_RENDER_GRASS_PATH],
        output_dir,
    )
    meshes[ground_mesh["mesh_id"]] = ground_mesh
    materials[ground_material["material_id"]] = ground_material
    nodes.append(ground_node)
    degraded.update(exports[HOME_RENDER_GRASS_PATH].degraded_assets)
    for path in static_roots:
        exported = exports[path]
        meshes.update((item["mesh_id"], item) for item in exported.meshes)
        materials.update((item["material_id"], item) for item in exported.materials)
        for node in exported.nodes:
            if not _should_render_static_home_node(
                path,
                node,
                site_level=layout.site_level,
            ):
                continue
            rendered = _scale_scene_root(node)
            if path.startswith("mysekai/site/house/"):
                rendered["position"] = list(rendered["position"])
                rendered["position"][1] += 0.02
            nodes.append(rendered)
        degraded.update(exported.degraded_assets)

    fence_points_by_fixture: dict[int, set[tuple[float, float]]] = {}
    fence_placements_by_fixture: dict[
        int,
        dict[tuple[float, float], HomeFixturePlacement],
    ] = {}
    fence_transforms: dict[str, HomePlacementTransform] = {}
    for placement in layout.fixtures:
        if not _is_fence_placement(placement) or not placement.asset_name:
            continue
        transform = build_placement_transform(
            layout,
            placement,
            y_offset=0.04,
        )
        fixture_key = int(placement.fixture_id)
        point = (round(placement.x, 6), round(placement.z, 6))
        fence_points_by_fixture.setdefault(fixture_key, set()).add(point)
        fence_placements_by_fixture.setdefault(fixture_key, {}).setdefault(
            point,
            placement,
        )
        fence_transforms[placement.unique_id] = transform

    for placement in layout.fixtures:
        if not placement.asset_name:
            degraded.add(placement.unique_id)
            continue
        path = f"{HOME_RENDER_FIXTURE_PREFIX}/{placement.asset_name}"
        exported = exports[path]
        meshes.update((item["mesh_id"], item) for item in exported.meshes)
        materials.update(
            (item["material_id"], _fixture_material(item, placement))
            for item in exported.materials
        )
        degraded.update(exported.degraded_assets)

        transform = fence_transforms.get(placement.unique_id)
        if _is_fence_placement(placement) and transform is not None:
            parts = _fence_part_nodes(exported.nodes)
            post = parts["post"]
            short = parts["short"]
            long = parts["long"]
            fixture_key = int(placement.fixture_id)
            points = fence_points_by_fixture.get(fixture_key, set())
            placements_by_point = fence_placements_by_fixture.get(fixture_key, {})
            if post is None or short is None or long is None:
                degraded.add(f"{placement.asset_name}:fence:parts-missing")
            else:
                centered_post = dict(post)
                centered_post["position"] = [0.0, 0.0, 0.0]
                placed_post = _compose_y_placement(centered_post, transform)
                placed_post = _apply_texture_variant(
                    placed_post,
                    placement.texture_id,
                    meshes,
                    materials,
                )
                placed_post["name"] = f"{placement.unique_id}:post"
                nodes.append(placed_post)
                source_point = (
                    round(placement.x, 6),
                    round(placement.z, 6),
                )
                for target_x, target_z, step in _fence_neighbor_links(
                    source_point,
                    points,
                ):
                    target_point = (target_x, target_z)
                    target_placement = placements_by_point.get(target_point)
                    if target_placement is None:
                        continue
                    target_transform = build_placement_transform(
                        layout,
                        target_placement,
                        y_offset=0.04,
                    )
                    placed_beam = _compose_fence_beam(
                        short if step == 1 else long,
                        target_transform,
                        source_point,
                        target_point,
                    )
                    placed_beam = _apply_texture_variant(
                        placed_beam,
                        placement.texture_id,
                        meshes,
                        materials,
                    )
                    placed_beam["name"] = (
                        f"{placement.unique_id}:beam:{target_x}:{target_z}:{step}"
                    )
                    nodes.append(placed_beam)
                continue

        if transform is None:
            transform = build_placement_transform(
                layout,
                placement,
                y_offset=0.04,
            )
        for node in exported.nodes:
            if str(node.get("name") or "").startswith("__fence_"):
                continue
            if _skip_pool_noise_layer(node):
                continue
            placed = _compose_y_placement(node, transform)
            lift = _water_render_lift(placed)
            if lift:
                placed["position"] = list(placed["position"])
                placed["position"][1] += lift
            placed = _apply_texture_variant(
                placed,
                placement.texture_id,
                meshes,
                materials,
            )
            placed = _apply_canvas_texture(
                placed,
                placement,
                canvas_textures.get(placement.unique_id),
                meshes,
                materials,
            )
            placed["name"] = f"{placement.unique_id}:{node.get('name', placement.asset_name)}"
            nodes.append(placed)
    manifest = HomeSceneManifest(
        schema_version=1,
        layout_hash=layout.layout_hash,
        asset_version=str(asset_version),
        image_width=2048,
        image_height=2048,
        frame=build_camera_frame(width=layout.width, depth=layout.depth),
        meshes=tuple(meshes.values()),
        materials=tuple(materials.values()),
        nodes=tuple(nodes),
        degraded_assets=tuple(sorted(degraded)),
        background_top=sunny_background[0],
        background_bottom=sunny_background[1],
    )
    if timing_reporter is not None:
        timing_reporter("scene_assembly", time.perf_counter() - assembly_started, {
            "assets": len(roots),
            "nodes": len(nodes),
        })
    return manifest


def export_outer_scene(
    layout: HomeLayout,
    bundles: HomeRenderBundleSet,
    output_dir: Path,
    *,
    asset_version: str,
    loader: Callable[..., Any] | None = None,
    executor_factory: Callable[..., Any] | None = None,
    cpu_count: int | None = None,
) -> HomeSceneManifest:
    """Export the immutable outdoor field and the selected Rank vegetation."""
    if layout.site_id != 1:
        raise ValueError("outer scenery is only available for site1")
    output_dir = Path(output_dir)
    cached_exports, _report = ensure_home_render_exports(
        bundles,
        (HOME_RENDER_FIELD_PATH,),
        asset_version=asset_version,
        loader=loader,
        executor_factory=executor_factory,
        cpu_count=cpu_count,
    )
    cached = cached_exports[HOME_RENDER_FIELD_PATH]
    stage_render_export_files(cached, output_dir)
    exported = cached.exported
    nodes = tuple(
        _scale_scene_root(node)
        for node in exported.nodes
        if _should_render_static_home_node(
            HOME_RENDER_FIELD_PATH,
            node,
            site_level=layout.site_level,
        )
    )
    if not nodes:
        raise AssetUnavailable(
            f"field/home contains no scenery for Rank {layout.site_level}"
        )
    background = _sunny_sky_background(bundles, loader=loader)
    degraded = set(exported.degraded_assets)
    if background is None:
        background = (
            (0.635294, 0.841928, 0.984314),
            (0.779525, 0.904441, 0.990517),
        )
        degraded.add("environment:ramp_sky_001")
    return HomeSceneManifest(
        schema_version=1,
        layout_hash=f"outer-rank{layout.site_level}",
        asset_version=str(asset_version),
        image_width=2048,
        image_height=2048,
        frame=build_camera_frame(width=layout.width, depth=layout.depth),
        meshes=exported.meshes,
        materials=exported.materials,
        nodes=nodes,
        degraded_assets=tuple(sorted(degraded)),
        background_top=background[0],
        background_bottom=background[1],
    )


def export_room_scene(
    layout: HomeLayout,
    bundles: HomeRenderBundleSet,
    output_dir: Path,
    *,
    asset_version: str,
    loader: Callable[..., Any] | None = None,
    executor_factory: Callable[..., Any] | None = None,
    cpu_count: int | None = None,
    timing_reporter: Callable[[str, float, Mapping[str, Any]], None] | None = None,
) -> HomeSceneManifest:
    """Assemble a compact indoor room from the common room and skin bundles."""
    output_dir = Path(output_dir)
    surfaces = {
        str(kind): (int(fixture_id), int(texture_id), str(asset_name))
        for kind, fixture_id, texture_id, asset_name in layout.surface_appearances
    }
    floor = surfaces.get("floor_appearance")
    wall = surfaces.get("wall_appearance")
    if not floor or not wall or not floor[2] or not wall[2]:
        raise AssetUnavailable("room surface appearances are incomplete")
    roots = [
        HOME_RENDER_ROOM_FIELD_PATH,
        HOME_RENDER_ROOM_COMMON_PATH,
        f"mysekai/site/field/my_room_asset/skin/{floor[2]}",
        f"mysekai/site/field/my_room_asset/skin/{wall[2]}",
    ]
    roots.extend(
        f"{HOME_RENDER_FIXTURE_PREFIX}/{name}"
        for name in sorted({row.asset_name for row in layout.fixtures if row.asset_name})
    )
    cached_exports, report = ensure_home_render_exports(
        bundles,
        roots,
        asset_version=asset_version,
        loader=loader,
        executor_factory=executor_factory,
        cpu_count=cpu_count,
    )
    if timing_reporter is not None:
        timing_reporter("asset_export", report.elapsed_seconds, {
            "cache_hits": report.cache_hits,
            "cache_misses": report.cache_misses,
            "worker_count": report.worker_count,
        })
    for cached in cached_exports.values():
        stage_render_export_files(cached, output_dir)
    exports = {path: cached_exports[path].exported for path in roots}
    meshes: dict[str, dict[str, Any]] = {}
    materials: dict[str, dict[str, Any]] = {}
    nodes: list[dict[str, Any]] = []
    degraded: set[str] = set()
    canvas_textures = _extract_canvas_textures(
        layout,
        bundles,
        output_dir,
        loader=loader,
    )

    common = exports[HOME_RENDER_ROOM_COMMON_PATH]
    floor_skin = exports[roots[2]]
    wall_skin = exports[roots[3]]
    all_skin_materials = list(floor_skin.materials) + list(wall_skin.materials)
    materials.update((item["material_id"], dict(item)) for item in all_skin_materials)
    floor_material = next(
        (item for item in floor_skin.materials if "_floor_floor1" in str(item.get("name") or "")),
        None,
    )
    wall_material = next(
        (item for item in wall_skin.materials if "_wall_wall1" in str(item.get("name") or "")),
        None,
    )
    if floor_material is None or wall_material is None:
        raise AssetUnavailable("room skin has no floor or wall material")
    # The Unity skin materials carry a 0.5 preview tint.  The game applies
    # the skin texture with a white runtime tint; retaining the serialized
    # tint makes every wall look gray and noticeably darker than the client.
    floor_material = dict(floor_material)
    wall_material = dict(wall_material)
    for material in (floor_material, wall_material):
        color = list(material.get("color") or (1.0, 1.0, 1.0, 1.0))
        while len(color) < 4:
            color.append(1.0)
        material["color"] = [1.0, 1.0, 1.0, color[3]]
    materials[floor_material["material_id"]] = floor_material
    materials[wall_material["material_id"]] = wall_material
    for exported in (common, floor_skin, wall_skin, exports[HOME_RENDER_ROOM_FIELD_PATH]):
        meshes.update((item["mesh_id"], dict(item)) for item in exported.meshes)
        materials.update((item["material_id"], dict(item)) for item in exported.materials)
        degraded.update(exported.degraded_assets)

    # Keep only the room size prefab matching the unlocked level.  Level 3 is
    # the small room, level 4 medium, and level 5/site3/site4 large.
    size_name = {3: "small", 4: "medium", 5: "large"}.get(layout.site_level)
    if size_name is None:
        raise AssetUnavailable(f"unsupported room level: {layout.site_level}")
    for mesh in meshes.values():
        for part in mesh.get("submeshes", ()):
            material_name = next(
                (str(item.get("name") or "") for item in common.materials
                 if item.get("material_id") == part.get("material_id")),
                "",
            ).lower()
            if "floor" in material_name:
                part["material_id"] = floor_material["material_id"]
            elif "wall" in material_name or "entrance" in material_name:
                part["material_id"] = wall_material["material_id"]

    for node in common.nodes:
        source = str(node.get("source_root") or node.get("name") or "").lower()
        name = str(node.get("name") or "").lower()
        if "sky" in name or source == HOME_RENDER_ROOM_FIELD_PATH.rsplit("/", 1)[-1]:
            continue
        if "mdl_site_floor_" in source and size_name not in source:
            continue
        if "mdl_site_wall_" in source and size_name not in source:
            continue
        # The entrance prefab contains helper wall/floor meshes used together
        # with the client's stencil pipeline.  Rendering those helpers as
        # ordinary opaque geometry creates a short wall beside the bed (or in
        # the room centre before placement).  The visible door comes from the
        # selected wall-skin bundle below, so these helpers must stay hidden.
        if "mdl_site_entrance_common" in source:
            continue
        if not (
            "mdl_site_floor_" in source
            or "mdl_site_wall_" in source
        ):
            continue
        if "entrance" in name and "mdl_site_entrance_common" not in source:
            continue
        rendered = _scale_scene_root(node)
        if any(f"wall_{side}" in name for side in ("front", "back", "left", "right")):
            side = next(side for side in ("front", "back", "left", "right") if f"wall_{side}" in name)
            rendered["visibility_group"] = f"wall_{side}"
            rendered["wall_surface"] = True
        elif "entrance" in source or "entrance" in name:
            rendered["visibility_group"] = "wall_front"
        nodes.append(rendered)

    # The selected wall skin contains the visible door and a stencil mesh.
    # Match the client preview placement at the front-right wall.  Keeping the
    # stencil is essential: without it the wallpaper is rendered in front of
    # the door and makes the entrance appear to be missing.
    seen_door_parts: set[tuple[str, bool]] = set()
    for source_node in wall_skin.nodes:
        source_name = str(source_node.get("name") or "").lower()
        if "shadow" in source_name:
            continue
        is_stencil = "stencil" in source_name
        identity = (str(source_node.get("mesh_id") or ""), is_stencil)
        if identity in seen_door_parts:
            continue
        seen_door_parts.add(identity)
        rendered = _scale_scene_root(source_node)
        rendered["position"] = [
            float(layout.width) / 2.0 - 2.0,
            float(rendered.get("position", [0.0, 0.0, 0.0])[1]),
            float(layout.depth) / 2.0 - 0.01,
        ]
        rendered["visibility_group"] = "wall_front"
        if is_stencil:
            rendered["name"] = "room-door-stencil"
            rendered["stencil_mask"] = True
        else:
            rendered["name"] = "room-door"
        nodes.append(rendered)

    # Only renderable room-environment nodes are considered here.
    for node in exports[HOME_RENDER_ROOM_FIELD_PATH].nodes:
        name = str(node.get("name") or "").lower()
        # The field bundle's sky is a large one-sided shell.  It is useful to
        # the in-game camera, but occludes the room when rendered as ordinary
        # geometry; the native renderer supplies the clear background.
        if "sky" in name:
            continue

    stack_records: list[_IndoorStackRecord] = []
    position_cache: dict[str, tuple[tuple[float, float, float], ...]] = {}
    for placement in layout.fixtures:
        if not placement.asset_name:
            degraded.add(placement.unique_id)
            continue
        path = f"{HOME_RENDER_FIXTURE_PREFIX}/{placement.asset_name}"
        exported = exports.get(path)
        if exported is None:
            degraded.add(placement.unique_id)
            continue
        meshes.update((item["mesh_id"], dict(item)) for item in exported.meshes)
        materials.update(
            (item["material_id"], _fixture_material(item, placement))
            for item in exported.materials
        )
        degraded.update(exported.degraded_assets)
        transform = build_placement_transform(
            layout,
            placement,
            y_offset=0.0,
        )
        group = placement.layout_type if placement.layout_type.startswith("wall_") else ""
        is_window = (
            str(placement.handle_type or "").lower() == "windowpane"
            or "_window_" in str(placement.asset_name or "").lower()
        )
        placement_nodes: list[dict[str, Any]] = []
        for source_node in exported.nodes:
            source_name = str(source_node.get("name") or "").lower()
            if source_name.startswith("__fence_"):
                continue
            if "stencil" in source_name:
                if not is_window or not group:
                    continue
                placed = _compose_y_placement(source_node, transform)
                placed["name"] = f"{placement.unique_id}:window-stencil"
                placed["visibility_group"] = group
                placed["stencil_mask"] = True
                nodes.append(placed)
                continue
            placed = _compose_y_placement(source_node, transform)
            placed = _apply_texture_variant(
                placed,
                placement.texture_id,
                meshes,
                materials,
            )
            placed = _apply_canvas_texture(
                placed,
                placement,
                canvas_textures.get(placement.unique_id),
                meshes,
                materials,
            )
            placed["name"] = f"{placement.unique_id}:{source_node.get('name', placement.asset_name)}"
            placed["visibility_group"] = group
            nodes.append(placed)
            placement_nodes.append(placed)

        if (
            placement.layout_type == "floor"
            and placement.put_type in {"put_base", "put_target", "put_either"}
            and placement_nodes
        ):
            bounds = _fixture_world_bounds(
                output_dir,
                placement_nodes,
                meshes,
                position_cache,
            )
            if bounds is not None:
                stack_records.append(_IndoorStackRecord(
                    placement=placement,
                    nodes=placement_nodes,
                    bounds=bounds,
                    root_y=float(placement.y),
                    stack_height=exported.stack_height,
                ))

    _apply_indoor_fixture_stacking(stack_records)

    margin = max(1.5, max(float(layout.width), float(layout.depth)) * 0.08)
    return HomeSceneManifest(
        schema_version=1,
        layout_hash=layout.layout_hash,
        asset_version=str(asset_version),
        image_width=2048,
        image_height=2048,
        frame=build_camera_frame(width=layout.width, depth=layout.depth, margin=margin),
        meshes=tuple(meshes.values()),
        materials=tuple(materials.values()),
        nodes=tuple(nodes),
        degraded_assets=tuple(sorted(degraded)),
        background_top=(0.035, 0.050, 0.120),
        background_bottom=(0.005, 0.008, 0.030),
    )
