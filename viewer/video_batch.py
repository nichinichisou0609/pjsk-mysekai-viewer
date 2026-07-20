from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ATLAS_MAX_SIZE = 8192
ATLAS_PADDING = 8


def _array(path: Path, dtype: str, width: int) -> np.ndarray:
    value = np.frombuffer(path.read_bytes(), dtype=dtype)
    if value.size % width:
        raise ValueError(f"invalid render array: {path}")
    return value.reshape((-1, width))


def _node_is_dynamic(node: dict[str, Any]) -> bool:
    scale = node.get("scale") or (1.0, 1.0, 1.0)
    return bool(
        node.get("billboard_mode")
        or node.get("effect_category")
        or node.get("stencil_mask")
        or any(float(value) < 0 for value in scale)
    )


def _material_is_batchable(material: dict[str, Any]) -> bool:
    color = material.get("color") or (1.0, 1.0, 1.0, 1.0)
    return not bool(
        material.get("effect_material")
        or material.get("use_overlay_texture")
        or material.get("use_overlay_texture2")
        or material.get("texture_repeat")
        or material.get("transparent")
        or float(color[3] if len(color) > 3 else 1.0) < 0.999
    )


def _rotation_matrix(rotation: list[float] | tuple[float, ...]) -> np.ndarray:
    x, y, z, w = (float(value) for value in rotation)
    return np.asarray(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        ),
        dtype=np.float32,
    )


def _pack_textures(
    root: Path,
    uris: set[str | None],
) -> tuple[list[dict[str | None, tuple[int, int, int, int]]], list[Image.Image]]:
    entries: list[tuple[str | None, Image.Image]] = []
    for uri in sorted(uris, key=lambda value: str(value or "")):
        if uri is None:
            image = Image.new("RGBA", (1, 1), (255, 255, 255, 255))
        else:
            image = Image.open(root / uri).convert("RGBA")
        entries.append((uri, image))
    entries.sort(key=lambda value: (-value[1].height, -value[1].width, str(value[0] or "")))

    atlases: list[dict[str | None, tuple[int, int, int, int]]] = []
    images: list[Image.Image] = []
    remaining = entries
    while remaining:
        placements: dict[str | None, tuple[int, int, int, int]] = {}
        deferred: list[tuple[str | None, Image.Image]] = []
        x = ATLAS_PADDING
        y = ATLAS_PADDING
        row_height = 0
        used_width = 1
        used_height = 1
        for uri, image in remaining:
            width = image.width + ATLAS_PADDING * 2
            height = image.height + ATLAS_PADDING * 2
            if width > ATLAS_MAX_SIZE or height > ATLAS_MAX_SIZE:
                raise ValueError(f"texture exceeds video atlas limit: {uri}")
            if x + width > ATLAS_MAX_SIZE:
                x = ATLAS_PADDING
                y += row_height
                row_height = 0
            if y + height > ATLAS_MAX_SIZE:
                deferred.append((uri, image))
                continue
            placements[uri] = (
                x + ATLAS_PADDING,
                y + ATLAS_PADDING,
                image.width,
                image.height,
            )
            x += width
            row_height = max(row_height, height)
            used_width = max(used_width, x)
            used_height = max(used_height, y + height)
        if not placements:
            raise ValueError("unable to pack video texture atlas")
        atlas = Image.new("RGBA", (used_width, used_height), (255, 255, 255, 255))
        source_by_uri = dict(remaining)
        for uri, (left, top, width, height) in placements.items():
            source = source_by_uri[uri]
            atlas.paste(source, (left, top))
            atlas.paste(source.crop((0, 0, width, 1)).resize((width, ATLAS_PADDING)), (left, top - ATLAS_PADDING))
            atlas.paste(source.crop((0, height - 1, width, height)).resize((width, ATLAS_PADDING)), (left, top + height))
            atlas.paste(source.crop((0, 0, 1, height)).resize((ATLAS_PADDING, height)), (left - ATLAS_PADDING, top))
            atlas.paste(source.crop((width - 1, 0, width, height)).resize((ATLAS_PADDING, height)), (left + width, top))
            atlas.paste(source.getpixel((0, 0)), (left - ATLAS_PADDING, top - ATLAS_PADDING, left, top))
            atlas.paste(source.getpixel((width - 1, 0)), (left + width, top - ATLAS_PADDING, left + width + ATLAS_PADDING, top))
            atlas.paste(source.getpixel((0, height - 1)), (left - ATLAS_PADDING, top + height, left, top + height + ATLAS_PADDING))
            atlas.paste(source.getpixel((width - 1, height - 1)), (left + width, top + height, left + width + ATLAS_PADDING, top + height + ATLAS_PADDING))
        atlases.append(placements)
        images.append(atlas)
        remaining = deferred
    return atlases, images


def _write_f32(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(np.asarray(values, dtype="<f4").tobytes())


def _write_u32(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(np.asarray(values, dtype="<u4").tobytes())


def build_video_batches(manifest_path: Path) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for node in manifest.get("nodes", ()):
        node.pop("video_batch", None)
    meshes = {value["mesh_id"]: value for value in manifest.get("meshes", ())}
    materials = {value["material_id"]: value for value in manifest.get("materials", ())}

    eligible_nodes: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    texture_uris: set[str | None] = set()
    for index, node in enumerate(manifest.get("nodes", ())):
        mesh = meshes.get(node.get("mesh_id"))
        if mesh is None or _node_is_dynamic(node):
            continue
        parts = mesh.get("submeshes") or ()
        part_materials = [materials.get(part.get("material_id")) for part in parts]
        if not parts or not all(value and _material_is_batchable(value) for value in part_materials):
            continue
        eligible_nodes.append((index, node, mesh))
        texture_uris.update(value.get("texture_uri") for value in part_materials if value)

    if not eligible_nodes:
        manifest["video_batches"] = []
        temporary = manifest_path.with_name(f".{manifest_path.name}.video-{os.getpid()}")
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        os.replace(temporary, manifest_path)
        return manifest

    placements, atlas_images = _pack_textures(root, texture_uris)
    texture_location = {
        uri: (atlas_index, rect)
        for atlas_index, atlas in enumerate(placements)
        for uri, rect in atlas.items()
    }
    video_root = root / "video"
    video_root.mkdir(parents=True, exist_ok=True)
    atlas_uris: list[str] = []
    for index, image in enumerate(atlas_images):
        uri = f"video/atlas-{index}.png"
        image.save(root / uri, format="PNG", optimize=False, compress_level=3)
        atlas_uris.append(uri)

    mesh_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    batches: dict[tuple[int, bool, float, str, bool], dict[str, list[np.ndarray]]] = defaultdict(
        lambda: {"positions": [], "normals": [], "uv": [], "colors": [], "indices": []},
    )
    batch_offsets: defaultdict[tuple[int, bool, float, str, bool], int] = defaultdict(int)
    batched_indices: list[int] = []

    for node_index, node, mesh in eligible_nodes:
        mesh_id = str(mesh["mesh_id"])
        if mesh_id not in mesh_arrays:
            positions = _array(root / mesh["positions"]["uri"], "<f4", 3)
            normals = _array(root / mesh["normals"]["uri"], "<f4", 3)
            uv_value = mesh.get("uv0")
            uv = _array(root / uv_value["uri"], "<f4", 2) if uv_value else np.zeros((len(positions), 2), dtype=np.float32)
            mesh_arrays[mesh_id] = positions, normals, uv
        positions, normals, uv = mesh_arrays[mesh_id]
        scale = np.asarray(node.get("scale") or (1.0, 1.0, 1.0), dtype=np.float32)
        rotation = _rotation_matrix(node.get("rotation") or (0.0, 0.0, 0.0, 1.0))
        translation = np.asarray(node.get("position") or (0.0, 0.0, 0.0), dtype=np.float32)
        transformed = (positions * scale) @ rotation.T + translation
        transformed_normals = (normals / scale) @ rotation.T
        transformed_normals /= np.maximum(
            np.linalg.norm(transformed_normals, axis=1, keepdims=True),
            1e-8,
        )

        for part in mesh.get("submeshes") or ():
            material = materials[part["material_id"]]
            atlas_index, (left, top, width, height) = texture_location[material.get("texture_uri")]
            atlas_width, atlas_height = atlas_images[atlas_index].size
            indices = _array(root / part["indices_uri"], "<u4", 1).reshape(-1)
            unique, inverse = np.unique(indices, return_inverse=True)
            source_uv = uv[unique].copy()
            repeat = material.get("texture_repeat")
            if isinstance(repeat, (list, tuple)) and len(repeat) >= 2 and float(repeat[0]) > 0 and float(repeat[1]) > 0:
                source_uv[:, 0] = np.mod(source_uv[:, 0] * float(repeat[0]), 1.0)
                source_uv[:, 1] = np.mod(source_uv[:, 1] * float(repeat[1]), 1.0)
            else:
                source_uv = np.clip(source_uv, 0.0, 1.0)
            source_uv[:, 0] = (left + source_uv[:, 0] * width) / atlas_width
            source_uv[:, 1] = (atlas_height - top - height + source_uv[:, 1] * height) / atlas_height
            color = np.asarray((material.get("color") or (1.0, 1.0, 1.0, 1.0))[:3], dtype=np.float32)
            colors = np.broadcast_to(color, (len(unique), 3)).copy()
            alpha_cutoff = 0.5 if float(material.get("alpha_cutoff") or 0.0) > 0 else 0.0
            key = (
                atlas_index,
                bool(material.get("double_sided")),
                alpha_cutoff,
                str(node.get("visibility_group") or ""),
                bool(node.get("wall_surface")),
            )
            offset = batch_offsets[key]
            batches[key]["positions"].append(transformed[unique])
            batches[key]["normals"].append(transformed_normals[unique])
            batches[key]["uv"].append(source_uv)
            batches[key]["colors"].append(colors)
            batches[key]["indices"].append(inverse.astype(np.uint32) + offset)
            batch_offsets[key] += len(unique)
        batched_indices.append(node_index)

    result_batches: list[dict[str, Any]] = []
    for batch_index, (key, values) in enumerate(sorted(batches.items())):
        atlas_index, double_sided, alpha_cutoff, visibility_group, wall_surface = key
        prefix = f"video/batch-{batch_index}"
        _write_f32(root / f"{prefix}.positions.f32", np.concatenate(values["positions"]))
        _write_f32(root / f"{prefix}.normals.f32", np.concatenate(values["normals"]))
        _write_f32(root / f"{prefix}.uv.f32", np.concatenate(values["uv"]))
        _write_f32(root / f"{prefix}.colors.f32", np.concatenate(values["colors"]))
        _write_u32(root / f"{prefix}.indices.u32", np.concatenate(values["indices"]))
        result_batches.append({
            "atlas_uri": atlas_uris[atlas_index],
            "positions_uri": f"{prefix}.positions.f32",
            "normals_uri": f"{prefix}.normals.f32",
            "uv_uri": f"{prefix}.uv.f32",
            "colors_uri": f"{prefix}.colors.f32",
            "indices_uri": f"{prefix}.indices.u32",
            "double_sided": double_sided,
            "alpha_cutoff": alpha_cutoff,
            "visibility_group": visibility_group,
            "wall_surface": wall_surface,
        })

    for index in batched_indices:
        manifest["nodes"][index]["video_batch"] = True
    manifest["video_batches"] = result_batches
    temporary = manifest_path.with_name(f".{manifest_path.name}.video-{os.getpid()}")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    os.replace(temporary, manifest_path)
    return manifest
