"""Trees among houses with obstacles found through a grid: same trees, how much faster?

python try_obstacle_index.py TREES HOUSES
"""

import math
import sys

import common


def main() -> None:
    trees, houses = int(sys.argv[1]), int(sys.argv[2])
    from orss.scene import scatter
    from orss.services.specs.documents import check_data

    plain = scatter._Placer

    class Indexed(plain):  # type: ignore[misc,valid-type]
        """Obstacles by 20 m cell; a point looks only at the cells its clearance reaches."""

        def __init__(self, *args: object) -> None:
            super().__init__(*args)
            self.cells: dict[tuple[int, int], list[object]] = {}
            for o in self.obstacles:
                reach = math.hypot(o.half_x, o.half_y) + o.radius
                for key in self._cells(o.x, o.y, reach):
                    self.cells.setdefault(key, []).append(o)
            self.everything = self.obstacles

        @staticmethod
        def _cells(x: float, y: float, reach: float) -> list[tuple[int, int]]:
            a, b = math.floor((x - reach) / 20), math.floor((x + reach) / 20)
            c, d = math.floor((y - reach) / 20), math.floor((y + reach) / 20)
            return [(i, j) for i in range(a, b + 1) for j in range(c, d + 1)]

        def outside(self, x: float, y: float, clearance: float) -> bool:
            near = {
                id(o): o for key in self._cells(x, y, clearance) for o in self.cells.get(key, ())
            }
            self.obstacles = list(near.values())
            return bool(super().outside(x, y, clearance))

    spec = check_data(common.houses(houses), "scene").spec
    entry = common.scattered(trees, "random", houses)["scatter"]
    scene = type(spec).model_validate({**spec.model_dump(by_alias=True), "scatter": entry})
    watch = common.Watch(scene="trees among houses", trees=trees, houses=houses)
    found = []
    # the plain way is not worth waiting for in a large scene
    for name, placer in (("today", plain), ("indexed", Indexed)):
        if name == "today" and trees * houses > 10_000_000:
            continue
        scatter._Placer = placer
        with watch.step(name):
            found.append(scatter.expand_scatter(scene, {}))
    watch.record["same"] = found[0] == found[1] if len(found) == 2 else "not compared"
    watch.show()


if __name__ == "__main__":
    main()
