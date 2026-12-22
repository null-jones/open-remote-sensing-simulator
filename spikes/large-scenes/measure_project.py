"""What an edit and a check cost in a project, how often a run reads its scene, and labels.

    python measure_project.py boxes|houses COUNT SCRATCH_DIRECTORY

Today's code and limits: no lifted copy is needed up to 5,000 objects.
"""

import collections
import sys
from pathlib import Path

import common
import numpy as np


def main() -> None:
    kind, count, folder = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    from orss.factory.labels import vehicle_labels
    from orss.render.camera import Camera
    from orss.scene.spec.models import SceneSpec
    from orss.services.geometry.run import check_project_run
    from orss.services.projects import create_project, get_document, patch_document, save_document
    from orss.services.specs.serialization import dump_yaml

    calls: collections.Counter[str] = collections.Counter()
    original = SceneSpec.model_validate.__func__  # type: ignore[attr-defined]

    def counted(cls: type, *args: object, **kwargs: object) -> object:
        calls["validated"] += 1
        return original(cls, *args, **kwargs)

    SceneSpec.model_validate = classmethod(counted)  # type: ignore[assignment,method-assign]

    data = getattr(common, kind)(count)
    text = dump_yaml(data)
    root = folder / f"project_{kind}_{count}"
    create_project(root, "large")
    watch = common.Watch(scene=kind, count=count)
    times: dict[str, int] = {}

    def note(name: str) -> None:
        times[name] = calls["validated"]
        calls.clear()

    with watch.step("save"):
        saved = save_document(root, "scene", "main", text)
    note("save")
    run = save_document(
        root,
        "run",
        "main",
        {
            "kind": "run",
            "schema_version": 0,
            "scene": {"path": "scenes/main.yaml"},
            "sensor": {"preset": "sentinel2a_msi"},
            "atmosphere": {"preset": "midlatitude_summer_clear"},
            "samples_per_pixel": 16,
            "seed": 1,
            "outputs": ["radiance"],
        },
    )
    if not (saved.valid and run.valid):
        raise SystemExit(str([*saved.issues, *run.issues][:3]))
    note("save_run")
    with watch.step("get_document"):
        get_document(root, "scene", "main")
    note("get_document")
    first = next(iter(data["objects"]))
    with watch.step("patch_one_object"):
        patched = patch_document(
            root,
            "scene",
            "main",
            [{"op": "replace", "path": f"/objects/{first}/material", "value": "leaves"}],
            base_revision=saved.revision.revision_id if saved.revision else None,
        )
    if not patched.valid:
        raise SystemExit(str(patched.issues[:2]))
    note("patch_one_object")
    with watch.step("check_project_run"):
        check = check_project_run(root, "main")
    note("check_project_run")
    with watch.step("plan_png"):
        check.plan_png()
    watch.record["scene_validated"] = times
    if kind == "boxes":
        # 20 vehicles visible in a 2048 x 2048 mask; the cost is per visible vehicle
        side = 2048
        mask = np.zeros((side, side), np.int32)
        for k in range(20):
            mask[100 * k : 100 * k + 9, 50:68] = k + 1
        camera = Camera(rows=side, cols=side, gsd_m=0.3, altitude_m=3000.0)
        with watch.step("labels_of_20_vehicles"):
            vehicle_labels(mask, check.bundle.expanded_scene, root, camera)
    watch.show()


if __name__ == "__main__":
    main()
