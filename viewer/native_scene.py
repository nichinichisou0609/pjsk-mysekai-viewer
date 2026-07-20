from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


NATIVE_SCENE_VERSION = 2


def build_native_scene(scene_path: Path) -> Path:
    scene_path = Path(scene_path)
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    meshes = {value["mesh_id"]: value for value in scene.get("meshes", ())}
    materials = {value["material_id"]: value for value in scene.get("materials", ())}
    legacy_nodes = [
        dict(node)
        for node in scene.get("nodes", ())
        if not node.get("video_batch")
    ]
    legacy_mesh_ids = {str(node["mesh_id"]) for node in legacy_nodes}
    legacy_meshes = [meshes[value] for value in sorted(legacy_mesh_ids)]
    legacy_material_ids = {
        str(part["material_id"])
        for mesh in legacy_meshes
        for part in mesh.get("submeshes", ())
    }
    manifest: dict[str, Any] = {
        "schema_version": NATIVE_SCENE_VERSION,
        "layout_hash": scene.get("layout_hash"),
        "asset_version": scene.get("asset_version"),
        "camera": scene.get("camera"),
        "background": scene.get("background"),
        "video_batches": scene.get("video_batches") or [],
        "meshes": legacy_meshes,
        "materials": [materials[value] for value in sorted(legacy_material_ids)],
        "nodes": legacy_nodes,
    }
    output = scene_path.with_name("native_scene.json")
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, output)
    return output
