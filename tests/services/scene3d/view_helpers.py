"""Read a GLB back the way a viewer does, in 32-bit floats, and make scenes to draw."""

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from orss.errors import DocumentNotFoundError
from orss.scene.spec.models import SceneSpec
from orss.services import save_document

SUN = {"type": "angles", "solar_zenith_deg": 40, "solar_azimuth_deg": 150}


def scene_of(
    objects: dict[str, Any], materials: dict[str, Any] | None = None, **more: Any
) -> SceneSpec:
    return SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "sun": SUN,
            "ground": {"material": "asphalt"},
            "objects": objects,
            "materials": {"asphalt": {"reflectance": 0.1}, "paint": {"reflectance": 0.5}}
            | (materials or {}),
            **more,
        }
    )


def box(
    x: float, y: float, z: float, size: list[float], number: int, **more: Any
) -> dict[str, Any]:
    transform = {"translation_m": [x, y, z], **more.pop("transform", {})}
    return {
        "geometry": {"type": "box", "size_m": size},
        "transform": transform,
        "material": "paint",
        "semantic_class": "building",
        "instance_id": number,
        **more,
    }


class Glb:
    def __init__(self, data: bytes) -> None:
        magic, version, total = struct.unpack("<4sII", data[:12])
        assert (magic, version, total) == (b"glTF", 2, len(data))
        length = struct.unpack("<I", data[12:16])[0]
        self.json = json.loads(data[20 : 20 + length])
        self.binary = data[28 + length :]
        self.origin = np.array(self.json["asset"]["extras"]["orss"]["origin_m"])

    def accessor(self, number: int) -> np.ndarray:
        accessor = self.json["accessors"][number]
        view = self.json["bufferViews"][accessor["bufferView"]]
        dtype = {5126: np.float32, 5125: np.uint32}[accessor["componentType"]]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[accessor["type"]]
        out = np.frombuffer(self.binary, dtype, accessor["count"] * width, view["byteOffset"])
        return out.reshape(accessor["count"], width)

    def image(self, number: int) -> bytes:
        view = self.json["bufferViews"][self.json["images"][number]["bufferView"]]
        return self.binary[view["byteOffset"] : view["byteOffset"] + view["byteLength"]]

    def copies(self) -> list[tuple[dict[str, Any], int, np.ndarray]]:
        """``(extras, mesh, 4x4 float32 matrix)`` of every drawn copy."""
        out = []
        for node in self.json["nodes"]:
            instancing = node.get("extensions", {}).get("EXT_mesh_gpu_instancing")
            if instancing is None:
                out.append(
                    (
                        node["extras"],
                        node["mesh"],
                        matrix(node["translation"], node["rotation"], node["scale"]),
                    )
                )
                continue
            values = {k: self.accessor(v) for k, v in instancing["attributes"].items()}
            for i, extras in enumerate(node["extras"]["instances"]):
                made = matrix(values["TRANSLATION"][i], values["ROTATION"][i], values["SCALE"][i])
                out.append((extras, node["mesh"], made))
        return out

    def vertices(self, mesh: int) -> np.ndarray:
        parts = [
            self.accessor(p["attributes"]["POSITION"])
            for p in self.json["meshes"][mesh]["primitives"]
        ]
        return np.concatenate(parts)

    def placed(self, name: str) -> np.ndarray:
        """The vertices of an object as the GPU would place them, then in scene ``(east, north,
        up)`` metres (float64 from the origin only)."""
        for extras, mesh, m in self.copies():
            if extras["id"] == name:
                points = self.vertices(mesh)
                world = points @ m[:3, :3].T + m[:3, 3]
                return np.column_stack([world[:, 0], -world[:, 2], world[:, 1]]) + self.origin
        raise KeyError(name)


def matrix(t: Any, q: Any, s: Any) -> np.ndarray:
    x, y, z, w = np.asarray(q, dtype=np.float32)
    r = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = r * np.asarray(s, dtype=np.float32)
    m[:3, 3] = np.asarray(t, dtype=np.float32)
    return m


def save(root: Path, kind: str, name: str, text: str) -> None:
    result = save_document(
        root, kind, name, text, author="test", base_revision=head(root, kind, name)
    )
    assert result.valid, result.issues


def head(root: Path, kind: str, name: str) -> str | None:
    from orss.services import get_document

    try:
        return get_document(root, kind, name).revision.revision_id
    except DocumentNotFoundError:
        return None


def run_text(scene: str, **acquisition: object) -> str:
    extra = "".join(f"\n  {k}: {v}" for k, v in acquisition.items())
    return (
        "kind: run\nschema_version: 0\n"
        f"scene: {{path: scenes/{scene}.yaml}}\n"
        "sensor: {path: sensors/uav_multispectral.yaml}\n"
        "atmosphere: {path: atmospheres/clear_continental.yaml}\n"
        "seed: 1\noutputs: [radiance]\n" + (f"acquisition:{extra}\n" if extra else "")
    )
