"""Time and memory of expanding one scatter entry into objects, and of checking the result.

python measure_scatter.py random|rows COUNT [HOUSES]
"""

import sys

import common


def main() -> None:
    layout, count = sys.argv[1], int(sys.argv[2])
    houses = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    from orss.errors import SpecValidationError
    from orss.scene.scatter import expand_scatter
    from orss.services.geometry.checks import check_geometry
    from orss.services.specs.documents import check_data

    data = common.scattered(count, layout, houses)
    watch = common.Watch(scene=f"scatter {layout}", count=count, houses=houses)
    with watch.step("validate_and_place"):
        result = check_data(data, "scene")
    if not result.ok:
        watch.record["refused"] = [f"{i.path}: {i.message[:200]}" for i in result.issues[:2]]
        watch.show()
        return
    try:
        with watch.step("expand"):
            scene = expand_scatter(result.spec, {})
    except SpecValidationError as exc:
        watch.record["refused"] = str(exc)[:200]
        watch.show()
        return
    with watch.step("geometry_checks"):
        report = check_geometry(scene, mesh_bounds={}, scatter_ids=("entry",))
    watch.record["objects"] = len(scene.objects)
    watch.record["problems"] = [f"{p.code} {p.count}" for p in report.problems]
    watch.show()


if __name__ == "__main__":
    main()
