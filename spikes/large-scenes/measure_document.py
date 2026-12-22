"""Time and memory of a scene that lists every object, step by step.

    python measure_document.py write boxes|houses COUNT FILE
    python measure_document.py FILE [--no-view]

The scene is written by one process and measured in another, so that making it does not hide
the memory of reading it. Above today's limits ``PYTHONPATH`` must name a copy made by
``lift_limits.py``.
"""

import hashlib
import json
import sys
from pathlib import Path

import common


def main() -> None:
    if sys.argv[1] == "write":
        from orss.services.specs.serialization import dump_yaml

        made = getattr(common, sys.argv[2])(int(sys.argv[3]))
        Path(sys.argv[4]).write_text(dump_yaml(made), encoding="utf-8")
        return
    from orss.render.scene import compile_scene
    from orss.services.geometry.checks import check_geometry
    from orss.services.scene3d.view import view_of
    from orss.services.specs.documents import check_data, parse_text
    from orss.services.specs.serialization import dump_json, dump_yaml, to_plain

    path = Path(sys.argv[1])
    text = path.read_text(encoding="utf-8")
    watch = common.Watch(scene=path.stem, yaml_mb=round(len(text) / 2**20, 2))
    with watch.step("parse_yaml"):
        parsed = parse_text(text, "yaml", "scene")
    with watch.step("validate"):
        result = check_data(parsed.data, "scene", lines=parsed.lines, _from_text=True)
    if not result.ok:
        raise SystemExit(str(result.issues[:3]))
    spec = result.spec
    as_json = dump_json(parsed.data)
    watch.record["values"] = values(parsed.data)
    del parsed, result
    with watch.step("parse_json"):
        parse_text(as_json, "json", "scene")
    with watch.step("content_hash"):  # what a save does: canonical text, then SHA-256
        hashlib.sha256(dump_yaml(to_plain(spec)).encode()).hexdigest()
    with watch.step("input_hash"):  # what a run does (services/run/plan.py)
        plain = spec.model_dump(mode="json", by_alias=True)
        hashlib.sha256(json.dumps(plain, sort_keys=True).encode()).hexdigest()
        del plain
    with watch.step("geometry_checks"):
        report = check_geometry(spec, mesh_bounds={})
    watch.record["problems"] = [f"{p.code} {p.count}" for p in report.problems]
    with watch.step("compile_for_renderer"):
        compile_scene(spec)
    if "--no-view" in sys.argv:
        watch.show()
        return
    with watch.step("view_3d"):
        view = view_of(
            spec, name="s", run=None, revision="r", mesh_bounds={}, geometry=report, loader=None
        )
    watch.record["view_glb_mb"] = round(len(view.glb) / 2**20, 2)
    watch.record["view_info_mb"] = round(len(view.info.model_dump_json()) / 2**20, 2)
    watch.show()


def values(node: object) -> int:
    if isinstance(node, dict):
        return 1 + sum(values(v) for v in node.values())
    if isinstance(node, list):
        return 1 + sum(values(v) for v in node)
    return 1


if __name__ == "__main__":
    main()
