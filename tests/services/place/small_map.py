"""A small invented place in metres round ``ORIGIN``, as OSM XML. No real map is in it."""

from collections.abc import Sequence
from xml.etree import ElementTree
from xml.sax.saxutils import quoteattr

from tests.osm.test_pbf import data_block, delta, num, pbf, raw, tags, zig

from orss.geo.frames import LocalFrame

ORIGIN = (52.0, 5.0)
FRAME_ORIGINS = ((0.0, 5.0), ORIGIN, (70.0, 5.0))


class Map:
    def __init__(self, origin: tuple[float, float] = ORIGIN) -> None:
        self.frame = LocalFrame(*origin)
        self.nodes: dict[tuple[float, float], int] = {}
        self.node_tags: dict[int, dict[str, str]] = {}
        self.ways: list[str] = []
        self.next_way = 100

    def node(self, x: float, y: float, **tags: str) -> int:
        number = self.nodes.setdefault((x, y), len(self.nodes) + 1)
        if tags:
            self.node_tags[number] = tags
        return number

    def way(self, points: Sequence[tuple[float, float]], closed: bool = False, **tags: str) -> int:
        ids = [self.node(x, y) for x, y in points]
        if closed:
            ids.append(ids[0])
        self.next_way += 1
        inner = "".join(f'<nd ref="{i}"/>' for i in ids) + _tags(tags)
        self.ways.append(f'<way id="{self.next_way}">{inner}</way>')
        return self.next_way

    def box(self, x0: float, y0: float, x1: float, y1: float, **tags: str) -> int:
        return self.way([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], closed=True, **tags)

    def xml(self) -> bytes:
        nodes = []
        for (x, y), number in self.nodes.items():
            lat, lon = self.frame.from_local(x, y)
            inner = _tags(self.node_tags.get(number, {}))
            nodes.append(
                f'<node id="{number}" lat="{float(lat):.7f}" lon="{float(lon):.7f}">{inner}</node>'
            )
        return f'<osm version="0.6">{"".join(nodes)}{"".join(self.ways)}</osm>'.encode()


def _tags(tags: dict[str, str]) -> str:
    return "".join(
        f"<tag k={quoteattr(k.replace('__', ':'))} v={quoteattr(v)}/>" for k, v in tags.items()
    )


def hamlet() -> Map:
    """Six houses (one with a mapped height, one with levels, four with neither), a road, a
    path, a car park, trees, a lamp, a hedge, a wall and a pond: about 150 m across."""
    town = Map()
    town.way([(-90, -5), (90, -5)], highway="residential")
    town.way([(-10, -5), (-10, 70)], highway="footway")
    town.box(-70, 10, -60, 19, building="house", height="7")
    town.box(-52, 10, -42, 19, building="house", building__levels="2")
    town.box(-34, 10, -24, 19, building="house")
    town.box(8, 10, 18, 19, building="house")
    town.box(26, 10, 36, 19, building="house")
    town.box(46, 10, 56, 19, building="house")
    town.box(-50, -60, 10, -20, amenity="parking")
    town.way([(-20, -60), (-20, -20)], highway="service", service="parking_aisle")
    town.box(30, -60, 60, -35, natural="water")
    town.way([(-70, 30), (-24, 30)], barrier="hedge")
    town.way([(8, 30), (56, 30)], barrier="wall")
    for x in (-60.0, -45.0, 20.0, 40.0):
        town.node(x, 45, natural="tree")
    town.node(70, 3, highway="street_lamp")
    return town


def pbf_of(town: Map) -> bytes:
    """The same map in the PBF form, read back from its XML."""
    root = ElementTree.fromstring(town.xml())  # noqa: S314 - our own map
    strings: dict[str, int] = {}

    def refs(element: ElementTree.Element) -> bytes:
        found = [
            tuple(strings.setdefault(text, len(strings) + 1) for text in (t.get("k"), t.get("v")))
            for t in element.findall("tag")
        ]
        return tags(*found)

    nodes = [
        raw(1, num(1, zig(int(n.get("id"))))
            + num(8, zig(round(float(n.get("lat")) * 1e7)))
            + num(9, zig(round(float(n.get("lon")) * 1e7))) + refs(n))
        for n in root.findall("node")
    ]  # fmt: skip
    ways = [
        raw(3, num(1, int(w.get("id"))) + delta(8, [int(d.get("ref")) for d in w.findall("nd")])
            + refs(w))
        for w in root.findall("way")
    ]  # fmt: skip
    return pbf(data_block(list(strings), b"".join(nodes), b"".join(ways)))
