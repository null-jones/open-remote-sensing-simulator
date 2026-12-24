"""WP-1.13p-2: ``open_ground``, the matched sets of spectra and the bounds of the design note.

Ground is computed from a document's layer weights on flat ground and the reflectance of the
spectra it names, which this file holds (checked against the pack by the external test), so the
bounds run without the pack. Distances are in metres. Red is the mean reflectance over 640 to
680 nm, NIR over 830 to 880 nm. The design's bounds: docs/development/design/open-ground.md.
"""

import gzip
import itertools
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import ndimage
from tests.scene.recipes.helpers import seeds, spec_of

from orss.materials.starter import load_starter_definition
from orss.scene.layered import compile_scene
from orss.scene.recipes import car_park, lawn
from orss.scene.recipes._common import Materials, RecipeParams
from orss.scene.recipes._surroundings import surroundings
from orss.scene.recipes.ground import (
    GRAIN_LEAF,
    SET_RULES,
    SETS,
    Kind,
    Season,
    open_ground,
    scales_of,
    shares_of,
)
from orss.scene.scatter import expand_scatter
from orss.scene.surface import Ramp
from orss.services.recipes import recipe_document
from orss.services.specs.documents import check_text
from orss.services.specs.serialization import dump_yaml

FloatArray = np.ndarray[Any, np.dtype[np.float64]]

ROOT = 1132
"""The recorded seed the independent seeds of the statistics come from."""
FIXTURES = Path(__file__).with_name("fixtures")
KINDS: tuple[Kind, ...] = ("lawn", "meadow", "verge")
SEASONS: tuple[Season, ...] = ("spring", "summer", "drought", "autumn")

# (green, red, NIR) of the spectra of the sets and of the leaf, from the starter pack
BANDS: dict[str, tuple[float, float, float]] = {
    "ecosis:5b9931c0a78fc802388fd418": (0.071, 0.034, 0.399),
    "ecosis:5b9931c0a78fc802388fd41a": (0.080, 0.037, 0.454),
    "ecosis:5b9931c0a78fc802388fd41b": (0.083, 0.044, 0.414),
    "ecosis:5b9931c9a78fc802388fd4f2": (0.091, 0.097, 0.354),
    "ecosis:5b9931c9a78fc802388fd4f4": (0.102, 0.096, 0.347),
    "ecosis:5b9931cda78fc802388fd556": (0.076, 0.090, 0.299),
    "ecosis:5b9931cda78fc802388fd558": (0.071, 0.070, 0.299),
    "ecosis:5b9931cda78fc802388fd559": (0.075, 0.076, 0.308),
    "ecosis:5b9931cda78fc802388fd55a": (0.075, 0.075, 0.300),
    "ecosis:5b9931cea78fc802388fd577": (0.092, 0.065, 0.327),
    "ecosis:5b9931cea78fc802388fd578": (0.097, 0.078, 0.382),
    "ecosis:5b9931d5a78fc802388fd614": (0.100, 0.088, 0.373),
    "ecosis:5b9931d6a78fc802388fd617": (0.092, 0.069, 0.388),
    "ecosis:5b9931dba78fc802388fd699": (0.086, 0.057, 0.377),
    "ecosis:5b9931dba78fc802388fd69b": (0.098, 0.065, 0.374),
    "ecosis:5b9931dba78fc802388fd69d": (0.089, 0.057, 0.446),
    "ecosis:5b9931dba78fc802388fd69e": (0.074, 0.051, 0.329),
    "ecosis:651b4b729dbf0368356163e1": (0.144, 0.069, 0.467),
    "ecostress:nonphotosyntheticvegetation.leaves.none.none.vswir.ll-2-89z.ucsb.asd": (
        0.190,
        0.282,
        0.411,
    ),
    "ecostress:soil.alfisol.haplustalf.none.all.87p3468.jhu.becknic": (0.145, 0.212, 0.316),
    "ecostress:soil.inceptisol.xerumbrept.none.all.87p325.jhu.becknic": (0.100, 0.152, 0.225),
    "ecostress:soil.mollisol.argiustoll.none.all.90p128s.jhu.becknic": (0.165, 0.225, 0.329),
    "ecostress:soil.mollisol.haplustall.none.all.85p4569.jhu.becknic": (0.124, 0.184, 0.300),
    "usgs_splib07:splib07a_Grass_AETR70_CA01-AETR-2_NPV_ASDFRa_AREF": (0.122, 0.161, 0.214),
    "usgs_splib07:splib07a_Grass_AETR95_CA01-AETR-1_NPV_ASDFRa_AREF": (0.096, 0.143, 0.206),
    "usgs_splib07:splib07a_Grass_CA01-TACA-1_meadow_NPV_ASDFRa_AREF": (0.162, 0.260, 0.378),
    "usgs_splib07:splib07a_Grass_Golden_Dry_GDS480_ASDFRa_AREF": (0.166, 0.231, 0.313),
}
ALL_SETS = [(key, i, s) for key, sets in SETS.items() for i, s in enumerate(sets)]


def test_wp113p2_every_kind_and_season_has_three_sets_of_the_starter_pack() -> None:
    starter = {i for c in load_starter_definition().classes.values() for i in c.ids}
    assert set(SETS) == set(itertools.product(KINDS, SEASONS))
    for sets in SETS.values():
        assert len(set(sets)) >= 3
    named = {i for _, _, s in ALL_SETS for i in vars(s).values()} | {GRAIN_LEAF}
    assert named <= starter
    assert named == set(BANDS)


@pytest.mark.parametrize(("key", "number"), [(k, i) for k, i, _ in ALL_SETS])
def test_wp113p2_c1_the_spectra_of_a_set_really_differ(key: tuple[str, str], number: int) -> None:
    chosen = SETS[key][number]
    red = {role: BANDS[i][1] for role, i in vars(chosen).items()}
    nir = {role: BANDS[i][2] for role, i in vars(chosen).items()}
    ndvi = {role: (nir[role] - red[role]) / (nir[role] + red[role]) for role in red}
    assert ndvi["lush"] - ndvi["thin"] >= SET_RULES["lush_thin_ndvi"]
    assert red["thin"] >= SET_RULES["thin_red"] * red["lush"]
    for dry in ("dry", "thatch"):
        assert ndvi["thin"] - ndvi[dry] >= SET_RULES["thin_dry_ndvi"]
        assert red[dry] >= SET_RULES["dry_red"] * red["thin"]
        assert nir[dry] <= nir["lush"] + SET_RULES["nir_slack"]
    # two dry spectra of different redness, so that dry places are not of one hue
    pair = sorted((red["dry"], red["thatch"]))
    assert pair[1] >= SET_RULES["dry_pair_red"] * pair[0]


@pytest.mark.external
def test_wp113p2_the_bands_of_this_file_are_those_of_the_pack() -> None:
    from orss.services.pack_cache import cached_starter_pack

    pack = cached_starter_pack()
    wavelength = pack.grid.wavelength_nm
    for spectrum_id, wanted in BANDS.items():
        values = pack.values[[r.spectrum_id for r in pack.records].index(spectrum_id)]
        found = [
            np.nanmean(values[(wavelength >= low) & (wavelength <= high)])
            for low, high in ((540, 570), (640, 680), (830, 880))
        ]
        assert found == pytest.approx(wanted, abs=0.0006), spectrum_id


# --------------------------------------------------------------------------- ground


class Ground:
    """(green, red, NIR) reflectance of the first surface of a document, natural spectra."""

    def __init__(self, document: dict[str, Any]) -> None:
        compiled = compile_scene(expand_scatter(spec_of(document)))
        self.surface = compiled.surface(0)
        rows, self.names = [], []
        for index in self.surface.indices:
            material = compiled.materials[index]
            table = document["materials"][material.material_id]["reflectance"]
            if table["type"] == "library":
                value = BANDS[table["spectrum_ids"][0]]
            else:
                value = tuple(
                    np.interp([555.0, 660.0, 855.0], table["wavelength_nm"], table["values"])
                )
            rows.append(np.asarray(value) * material.factor)
            self.names.append(material.material_id)
        self.values = np.asarray(rows).T

    def weights(self, points: FloatArray) -> FloatArray:
        return np.asarray(self.surface.weights(points))

    def reflectance(self, points: FloatArray) -> FloatArray:
        return np.asarray(self.values @ self.weights(points))

    def image(self, size_m: float, pixels: int, ss: int, centre: tuple[float, float] = (0, 0)
              ) -> FloatArray:  # fmt: skip
        """``(3, pixels, pixels)``: square pixels averaged over ``ss`` by ``ss`` points."""
        n = pixels * ss
        offsets = (np.arange(n) + 0.5) * size_m / n - size_m / 2
        x, y = np.meshgrid(centre[0] + offsets, centre[1] - offsets)
        values = self.reflectance(np.column_stack([x.ravel(), y.ravel()]))
        return np.asarray(values.reshape(3, pixels, ss, pixels, ss).mean((2, 4)))


def _document(kind: Kind, seed: int, condition: float, season: Season = "summer"
              ) -> dict[str, Any]:  # fmt: skip
    """The pattern the recipes write: the ramp, the structure of rough grass and the leaves."""
    use = Materials(RecipeParams(seed=seed))
    ground = open_ground(use, kind, condition, season=season, seed=seed)
    return {
        "kind": "scene",
        "schema_version": 0,
        "seed": seed,
        "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 150.0},
        "ground": {"material": "g", "semantic_class": "vegetation"},
        "materials": {
            **use.table,
            "g": {
                "type": "layered",
                "base": ground.ramp,
                "layers": [*ground.details(), ground.grain("leaves")],
            },
        },
        "objects": {},
    }


def _statistics(kind: Kind) -> dict[str, float]:
    """The median over five seeds of each quantity of the design, at condition 0.5."""
    found: dict[str, list[float]] = {}
    for seed in seeds(ROOT, 5):
        ground = Ground(_document(kind, seed, 0.5))
        # 4 m pixels over 256 m
        _, red, nir = ground.image(256.0, 64, 4).reshape(3, -1)
        ndvi = (nir - red) / (nir + red)
        fine = ground.image(256.0, 256, 4)[1]  # 1 m pixels, as a picture averages them

        def semivariance(lag: int, red_fine: FloatArray = fine) -> float:
            down = np.mean((red_fine[lag:] - red_fine[:-lag]) ** 2)
            across = np.mean((red_fine[:, lag:] - red_fine[:, :-lag]) ** 2)
            return float(down + across) / 4.0

        contrast = []
        for cx in (-30.0, 0.0, 30.0):
            window = ground.image(4.0, 50, 2, (cx, cx / 2))[2]  # 8 cm pixels
            contrast.append(window.std() / window.mean())
        values = {
            "red": red.std() / red.mean(),
            "nir": nir.std() / nir.mean(),
            "ndvi": ndvi.std(),
            "correlation": np.corrcoef(red, nir)[0, 1],
            "semivariance": semivariance(40) / semivariance(5),  # 40 m over 5 m
            "contrast": np.median(contrast),
        }
        for name, value in values.items():
            found.setdefault(name, []).append(float(value))
    return {name: float(np.median(values)) for name, values in found.items()}


# Standard deviation over mean of pixels of 1 m and of 4 m of (red, green, NIR, red over green) in
# the windows of the aerial photographs pitch_1, lawn_1 and lawn_2 (Luchtfoto: Beeldmateriaal
# Nederland / PDOK, CC BY 4.0), as validation/turf_contrast.py reads them. They are display
# images, so these are indicative: a factor of 1.5 about the nearest photograph.
PHOTOGRAPHS = (
    (0.093, 0.070, 0.020, 0.035, 0.055, 0.038, 0.009, 0.023),
    (0.094, 0.054, 0.059, 0.058, 0.065, 0.033, 0.046, 0.036),
    (0.122, 0.092, 0.089, 0.062, 0.093, 0.070, 0.074, 0.044),
)
CENTRES_M = ((-10.0, 1.5), (7.0, 1.5), (-4.0, -5.0))


def _contrasts(condition: float) -> FloatArray:
    """The figures of PHOTOGRAPHS for the lawn's ground, the median over windows of 16 m."""
    found = []
    for seed in seeds(ROOT, 3):
        ground = Ground(_document("lawn", seed, condition))
        for centre in CENTRES_M:
            fine = ground.image(16.0, 192, 2, centre)
            row = []
            for k in (12, 48):  # 1 m and 4 m
                blocks = fine.reshape(3, 192 // k, k, 192 // k, k).mean((2, 4))
                green, red, nir = blocks
                row += [a.std() / a.mean() for a in (red, green, nir, red / green)]
            found.append(row)
    return np.asarray(np.median(found, axis=0))


@pytest.mark.parametrize("condition", [0.3, 0.5])
def test_wp113p2_a_lawn_varies_as_much_as_the_photographed_lawns(condition: float) -> None:
    found = _contrasts(condition)
    photographs = np.asarray(PHOTOGRAPHS)
    near = photographs[np.abs(np.log(found / photographs)).argmin(0), np.arange(len(found))]
    assert np.all(found <= 1.5 * near), found
    assert np.all(found >= near / 1.5), found


@pytest.mark.parametrize("condition", [0.3, 0.5])
def test_wp113p2_dry_places_fade_in_and_the_ground_is_not_two_tones(condition: float) -> None:
    for kind in ("lawn", "meadow", "verge"):
        for seed in seeds(ROOT, 3):
            document = _document(kind, seed, condition)
            document["materials"]["g"]["layers"] = []  # the ramp alone
            ground = Ground(document)
            points = np.random.default_rng(seed).uniform(-128.0, 128.0, (50_000, 2))
            weights = ground.weights(points)
            # between the stops: no one spectrum has a point to itself
            assert np.mean(weights.max(0) < 0.9) > 0.9
            # one broad maximum of red reflectance: no second bulk of dry ground
            red = ground.values[1] @ weights
            counts = np.convolve(np.histogram(red, bins=8)[0], [0.25, 0.5, 0.25], mode="same")
            peaks = np.flatnonzero(
                (counts[1:-1] > counts[:-2]) & (counts[1:-1] >= counts[2:])
                & (counts[1:-1] > 0.3 * counts.max())
            )  # fmt: skip
            assert len(peaks) <= 1, (kind, seed, counts)


@pytest.mark.parametrize("kind", ["meadow", "verge"])
def test_wp113p2_meadow_and_verge_vary_the_same_way(kind: Kind) -> None:
    found = _statistics(kind)
    # rough grass in the photographs varies 1.3 to 1.7 times as much in red as in near infrared
    # over metres (validated by eye on the Dutch aerial cut-outs, not a test input): much of it is
    # light and shade, which moves both. Measured here 1.3 to 1.5
    assert found["red"] >= 1.25 * found["nir"]
    assert 0.04 <= found["ndvi"] <= 0.16
    assert found["correlation"] <= -0.3
    assert found["semivariance"] >= 1.5


def test_wp113p2_c4_structure_at_5_m_grain_at_20_cm_and_no_repetition_at_200_m() -> None:
    ground = Ground(_document("lawn", 7, 0.5))
    # 5 m pixels: red of neighbouring places differs by at least a tenth of its mean
    coarse = ground.image(200.0, 40, 4)[1]
    assert coarse.std() / coarse.mean() > 0.1
    # within one square metre, 20 cm pixels differ
    fine = ground.image(4.0, 20, 2)[0].reshape(4, 5, 4, 5)
    assert np.median(fine.std((1, 3)) / fine.mean((1, 3))) > 0.01
    # no repetition or grid: beyond 60 m no shift of the picture finds it again
    picture = ground.image(400.0, 200, 2)[1]
    picture = picture - picture.mean()
    power = np.fft.ifft2(np.abs(np.fft.fft2(picture, (400, 400))) ** 2).real
    overlap = np.fft.ifft2(np.abs(np.fft.fft2(np.ones_like(picture), (400, 400))) ** 2).real
    lag = np.fft.fftfreq(400, 1 / 400.0) * 2.0  # metres
    distance = np.hypot(*np.meshgrid(lag, lag))
    far = (distance > 60.0) & (distance < 200.0) & (overlap > 1000.0)  # enough pairs of pixels
    autocorrelation = power[far] / overlap[far] / picture.var()
    assert np.abs(autocorrelation).max() < 0.4


def test_wp113p2_c5_the_seed_picks_the_ground() -> None:
    assert lawn(seed=4) == lawn(seed=4)
    rng = np.random.default_rng(11)
    points = rng.uniform(-100.0, 100.0, (4000, 2))
    found = [Ground(_document("lawn", s, 0.5)).reflectance(points)[1] for s in seeds(ROOT, 10)]
    for a, b in itertools.combinations(found, 2):
        assert abs(np.corrcoef(a, b)[0, 1]) < 0.3
        assert np.mean(np.abs(a - b)) > 0.01


@pytest.mark.parametrize("condition", [0.8, 1.0])
def test_wp113p2_c3_bare_soil_shows_in_the_driest_places_of_worn_ground(
    condition: float,
) -> None:
    ground = Ground(_document("lawn", 5, condition))
    points = np.random.default_rng(3).uniform(-100.0, 100.0, (60_000, 2))
    weights = ground.weights(points)
    of = {role: weights[[n == role for n in ground.names]].sum(0)
          for role in ("soil", "grass_dry", "thatch", "grass_lush")}  # fmt: skip
    assert 0.015 <= of["soil"].mean() <= 0.2
    assert (of["soil"] > 0.15).mean() > 0.005  # places where the soil shows
    bare = of["soil"] > of["soil"].mean()
    dry = of["grass_dry"] + of["thatch"]
    assert dry[bare].mean() > 1.1 * dry[~bare].mean()
    assert of["grass_lush"][bare].mean() < 0.8 * of["grass_lush"][~bare].mean()


def test_wp113p2_c3_a_new_lawn_has_no_bare_soil_or_dry_grass() -> None:
    assert shares_of(0.0)["soil"] == shares_of(0.0)["grass_dry"] == 0.0
    base = lawn(condition=0.0)["materials"]["lawn"]["base"]
    assert [stop["material"] for stop in base["stops"]] == ["grass_lush", "grass_thin"]


def test_wp113p2_the_soil_stop_is_labelled_soil() -> None:
    stops = lawn(condition=0.5)["materials"]["lawn"]["base"]["stops"]
    assert {s["material"]: s.get("semantic_class") for s in stops}["soil"] == "soil"


@pytest.mark.parametrize("condition", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("wetness", [0.0, 0.5, 1.0])
def test_wp113p2_shares_add_to_one_and_follow_the_settings(
    condition: float, wetness: float
) -> None:
    for season in SEASONS:
        shares = shares_of(condition, wetness, season)
        assert sum(shares.values()) == pytest.approx(1.0, rel=1e-12, abs=0)
        assert min(shares.values()) >= 0.0
    dry = lambda s: s["grass_dry"] + s["thatch"] + s["soil"]  # noqa: E731
    if condition:
        assert dry(shares_of(condition, 0.0)) > dry(shares_of(condition, 1.0))
        assert dry(shares_of(condition, season="drought")) > dry(shares_of(condition))


@pytest.mark.parametrize("season", SEASONS)
def test_wp113p2_c2_no_stop_is_brighter_than_the_brightest_measured_material(
    season: Season,
) -> None:
    # 0.705, a brick, is the largest reflectance of any spectrum the recipes draw
    # (test_brightness.py); the dry spectra of the sets stay under 0.683, the litter
    for seed in seeds(ROOT, 6):
        ground = Ground(_document("meadow", seed, 1.0, season))
        assert ground.values.max() < 0.683


def test_wp113p2_c1_a_pack_without_a_set_spectrum_says_which(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.services.test_material_classes import custom_pack

    monkeypatch.setenv("ORSS_MATERIAL_PACK", str(custom_pack(tmp_path)))
    built = recipe_document("lawn", {"seed": 1})
    base = built.document["materials"]["lawn"]["base"]  # type: ignore[index]
    missing = {
        built.document["materials"][s["material"]]["reflectance"]["spectrum_ids"][0]  # type: ignore[index]
        for s in base["stops"]
    }
    assert missing <= {i.value for i in built.issues if i.severity == "error"}


def test_wp113p2_both_recipes_write_the_ramp() -> None:
    assert lawn()["materials"]["lawn"]["base"]["type"] == "ramp"
    verge = {x["name"]: x for x in car_park()["materials"]["pavement"]["layers"]}["verge"]
    assert verge["type"] == "ramp"
    assert verge["masks"][0]["type"] == "inside_polygon"


@pytest.mark.slow
def test_wp113p2b_the_lawn_takes_half_the_time_it_did() -> None:
    """Against the surface of ``lawn(seed=1)`` as the recipe wrote it before WP-1.13p-2 (the
    fixture), in the same run and interleaved, so that the load of the computer falls on both.
    """
    before = gzip.decompress((FIXTURES / "lawn_before_open_ground.yaml.gz").read_bytes())
    old = compile_scene(expand_scatter(_checked(before.decode()))).surface(0)
    new = compile_scene(expand_scatter(spec_of(lawn(seed=1)))).surface(0)
    points = np.random.default_rng(0).uniform((-20.0, -15.0), (20.0, 15.0), (400_000, 2))
    old.weights(points[:1000])
    new.weights(points[:1000])
    taken: dict[int, list[float]] = {0: [], 1: []}
    for _ in range(3):
        for number, surface in enumerate((old, new)):
            start = time.process_time()
            surface.weights(points)
            taken[number].append(time.process_time() - start)
    assert min(taken[1]) <= min(taken[0]) / 2.0


def _checked(text: str) -> Any:
    result = check_text(text, kind="scene")
    assert not result.errors
    return result.spec


@pytest.mark.parametrize("size_m", [20.0, 50.0, 200.0])
def test_condition_means_its_shares_on_a_place_of_any_size(size_m: float) -> None:
    """WP-1.13p-1 review M3: the largest spacing follows the place, so a garden lawn has about
    the share of lush that was asked for (with 48 m, a 20 m lawn had a standard deviation of
    0.12 between seeds)."""
    shares = (0.55, 0.33, 0.11, 0.01)
    scales = tuple(scales_of("lawn", size_m))
    cell = (np.arange(48) + 0.5) / 48 * size_m
    x, y = np.meshgrid(cell, cell)
    at = np.column_stack([x.ravel(), y.ravel()])
    found = [
        Ramp(int(seed), shares, scales, 0.45).weights(at)[:, 0].mean()
        for seed in np.random.SeedSequence(9001).generate_state(30)
    ]
    assert np.std(found) < 0.02


def test_large_ground_gets_patches_of_100_m_and_more() -> None:
    assert scales_of("lawn", 1000.0)[0] >= 100.0
    assert scales_of("lawn")[0] == 48.0


def test_wp113p2_the_grain_of_leaves_has_no_regular_dots() -> None:
    """The spectrum of the grain, averaged over directions, has no narrow peak: no bin stands
    far above the bins two bins (0.5 cycles a metre) to either side. A smooth spectrum gives up to
    1.2; a lattice of dots gives many times that."""
    for seed in (1, 2, 3):
        document = _document("lawn", seed, 0.5)
        document["materials"]["g"]["base"] = {"material": next(iter(document["materials"]))}
        ground = Ground(document)
        x, y = np.meshgrid(np.arange(512) * 0.05, np.arange(512) * 0.05)
        cover = ground.weights(np.column_stack([x.ravel(), y.ravel()]))
        grain = cover[ground.names.index("grass_leaf")].reshape(512, 512)
        window = np.outer(np.hanning(512), np.hanning(512))
        power = np.abs(np.fft.fft2((grain - grain.mean()) * window)) ** 2
        cycles = np.hypot(*np.meshgrid(np.fft.fftfreq(512, 0.05), np.fft.fftfreq(512, 0.05)))
        profile = np.array(
            [power[(cycles >= low) & (cycles < low + 0.25)].mean()
             for low in np.arange(0.5, 10.0, 0.25)]
        )  # fmt: skip
        sides = np.maximum(profile[:-4], profile[4:])
        assert np.max(profile[2:-2] / sides) < 1.6, seed


def test_wp113p2_a_mown_lawn_has_fine_lines_along_the_mowing_and_pale_blades() -> None:
    document = lawn(seed=2, mowing_direction_deg=30.0)
    layers = {layer["name"]: layer for layer in document["materials"]["lawn"]["layers"]}
    lines = layers["mowing"]["masks"][0]["lines"]
    assert len(lines) > 30  # one about every 0.6 m across 30 m
    assert max(line["width_m"] for line in lines) < 0.8
    assert np.median([line["width_m"] for line in lines]) < 0.4
    ends = [np.subtract(line["points_m"][-1], line["points_m"][0]) for line in lines]
    directions = np.asarray([np.degrees(np.arctan2(north, east)) for east, north in ends])
    # along the mowing on the whole; a short piece of a wandering line may be a little off
    assert np.median(directions) == pytest.approx(30.0, abs=2.0, rel=0)
    assert np.abs(directions - 30.0).max() < 12.0
    assert layers["speckle"]["coverage"] < 0.1
    assert "speckle" not in {
        layer["name"] for layer in lawn(condition=0.0)["materials"]["lawn"]["layers"]
    }


def test_wp113p2_nir_contrast_at_8_cm() -> None:
    for condition, most in ((0.5, 0.12), (0.1, 0.08)):
        found = []
        for seed in seeds(ROOT, 5):
            window = Ground(_document("lawn", seed, condition)).image(4.0, 50, 2)[2]
            found.append(window.std() / window.mean())
        assert np.median(found) <= most, (condition, found)


# --------------------------------------------------------------------------- WP-1.13p-2b


@pytest.mark.parametrize("kind", ["meadow", "verge"])
def test_wp113p2b_rough_grass_has_structure_at_three_scales(kind: Kind) -> None:
    """The ramp's light and shade and the layers of drifts, tussocks, streaks, stems and other
    mixes add to what the ramp's patches and the leaves give, within 1 m, 4 m and 16 m (spread
    within squares of an eighth of the window over the mean): at least 1.5 times as much at the
    two fine scales (measured 2.1 to 6) and 1.2 at 16 m (measured 1.25 to 1.55)."""
    for seed in seeds(ROOT, 3):
        document = _document(kind, seed, 0.5)
        layers = document["materials"]["g"]["layers"]
        assert len(layers) >= 4
        rough = Ground(document)
        document["materials"]["g"]["layers"] = layers[-1:]
        document["materials"]["g"]["base"].pop("brightness")
        smooth = Ground(document)
        for size_m, more in ((8.0, 1.5), (32.0, 1.5), (128.0, 1.2)):
            spread = []
            for ground in (rough, smooth):
                image = ground.image(size_m, 128, 2)[1]
                blocks = image.reshape(8, 16, 8, 16)
                within = blocks - blocks.mean((1, 3), keepdims=True)
                spread.append(within.std() / image.mean())
            assert spread[0] > more * spread[1], (size_m, spread)


def test_wp113p2b_a_tussock_has_its_shade_away_from_the_sun() -> None:
    layers = {x["name"]: x for x in _document("meadow", 3, 0.5)["materials"]["g"]["layers"]}
    shade, top = layers["tussock_shade"], layers["tussocks"]
    assert shade["seed"] == top["seed"]
    assert shade["scales_m"] == top["scales_m"]
    assert max(top["scales_m"]) <= 2.0
    east, north = shade["offset_m"]
    assert north > 0.0 > east  # the sun of the recipes stands in the south-east
    assert shade["factor"] < 0.8


def _surroundings_document(seed: int) -> dict[str, Any]:
    """The grass round a car park, without the outlines of the lot."""
    use = Materials(RecipeParams(seed=seed))
    layers = surroundings([], [[[-1.0, -500.0], [1.0, -500.0]]], 0.5, use, seed)
    document = _document("verge", seed, 0.5)
    document["materials"] = {
        **use.table,
        "g": {"type": "layered", "base": {"material": "grass_lush"}, "layers": layers},
    }
    return document


@pytest.mark.parametrize("kind", ["meadow", "verge", "surroundings"])
def test_wp113p2b_no_repetition_and_no_common_direction_over_300_m(kind: str) -> None:
    """Red at 1 m over 320 m. No secondary peak of the autocorrelation at 40 to 200 m above 0.15
    (measured at most 0.13; a repeat of period p would give a peak of nearly 1 at p; the soft
    broad bands, tens of metres apart, give the small peaks, and negative values at long range
    are those of the few broadest patches in the window).
    Spectral power of 4 to 60 m in twelve directions: the strongest at most 1.7 times the mean
    (measured at most 1.45; ground of one stretch of 4 gives 3)."""
    for seed in seeds(ROOT, 3):
        document = (
            _surroundings_document(seed) if kind == "surroundings" else _document(kind, seed, 0.5)  # type: ignore[arg-type]
        )
        picture = Ground(document).image(320.0, 320, 1)[1]
        picture = picture - picture.mean()
        double = (640, 640)
        power = np.fft.ifft2(np.abs(np.fft.fft2(picture, double)) ** 2).real
        pairs = np.fft.ifft2(np.abs(np.fft.fft2(np.ones_like(picture), double)) ** 2).real
        lag = np.fft.fftfreq(640, 1 / 640.0)
        distance = np.hypot(*np.meshgrid(lag, lag))
        far = (distance > 40.0) & (distance < 200.0) & (pairs > 8000.0)
        assert (power[far] / pairs[far] / picture.var()).max() < 0.15

        window = np.outer(np.hanning(320), np.hanning(320))
        spectrum = np.abs(np.fft.fft2(picture * window)) ** 2
        east, north = np.meshgrid(np.fft.fftfreq(320), np.fft.fftfreq(320))
        frequency = np.hypot(east, north)
        band = (frequency > 1 / 60) & (frequency < 1 / 4)
        angle = (np.arctan2(north, east) % np.pi)[band]
        weight = (spectrum * frequency**2)[band]
        total, _ = np.histogram(angle, bins=12, range=(0, np.pi), weights=weight)
        count, _ = np.histogram(angle, bins=12, range=(0, np.pi))
        by_direction = total / count
        assert by_direction.max() < 1.7 * by_direction.mean()


@pytest.mark.parametrize("kind", ["lawn", "meadow"])
def test_wp113p2b_mottle_at_1_m_has_patches_of_many_sizes(kind: Kind) -> None:
    """The lightest third of 1 m pixels, smoothed by one pixel: of its patches of at least
    4 m², the area at the 90th percentile is at least 8 times that at the 10th."""
    for seed in seeds(ROOT, 3):
        image = ndimage.gaussian_filter(
            Ground(_document(kind, seed, 0.5)).image(256.0, 256, 2)[1], 1.0
        )
        labels, _ = ndimage.label(image > np.quantile(image, 0.7))
        areas = np.bincount(labels.ravel())[1:]
        areas = areas[areas >= 4]
        low, high = np.quantile(areas, [0.1, 0.9])
        assert high >= 8.0 * low, (low, high)


def test_wp113p2b_a_used_lawn_has_one_broad_worn_area_and_a_new_one_none() -> None:
    assert not [x for x in lawn(condition=0.0)["materials"]["lawn"]["layers"]
                if x["name"].startswith("wear")]  # fmt: skip
    document = lawn(seed=3, trees=0, desire_cover=0.0, width_m=80.0, depth_m=80.0)
    layers = document["materials"]["lawn"]["layers"]
    wear = {x["name"]: x for x in layers if x["name"].startswith("wear")}
    assert set(wear) == {"wear", "wear_soil"}
    (mask,) = wear["wear"]["masks"]
    assert mask["fade_m"] == mask["distance_m"] >= 0.3 * 40.0  # broad, and fading all the way
    ground = Ground(document)
    thatch_and_soil = [n in ("thatch", "soil") for n in ground.names]
    offsets = np.arange(-39.5, 40.0)
    x, y = np.meshgrid(offsets, offsets)
    share = ground.weights(np.column_stack([x.ravel(), y.ravel()]))[thatch_and_soil].sum(0)
    # one patch of pale ground of at least a fiftieth of the lawn, far larger than any other
    labels, _ = ndimage.label(ndimage.gaussian_filter(share.reshape(80, 80), 1.5) > 0.35)
    areas = np.sort(np.bincount(labels.ravel())[1:])[::-1]
    assert areas[0] >= 0.02 * 80 * 80, areas
    assert len(areas) == 1 or areas[0] > 4 * areas[1], areas


def test_wp113p2b_mowing_lines_wander_differ_and_stop() -> None:
    document = lawn(seed=3, mowing_direction_deg=0.0, width_m=60.0, depth_m=60.0)
    (layer,) = [x for x in document["materials"]["lawn"]["layers"] if x["name"] == "mowing"]
    lines = layer["masks"][0]["lines"]
    points = [np.asarray(line["points_m"]) for line in lines]
    middles = sorted(round(float(p[:, 1].mean())) for p in points)
    assert len(lines) > 1.5 * len(set(middles))  # several pieces in a row
    lengths = [float(np.ptp(p[:, 0])) for p in points]
    assert np.median(lengths) < 30.0
    assert max(lengths) <= 40.0
    widths = np.asarray([line["width_m"] for line in lines])
    assert widths.std() > 0.25 * widths.mean()
    # off the straight line between its ends
    off = []
    for p in points:
        along = (p[:, 0] - p[0, 0]) / (p[-1, 0] - p[0, 0])
        off.append(np.abs(p[:, 1] - (p[0, 1] + along * (p[-1, 1] - p[0, 1]))).max())
    assert np.quantile(off, 0.75) > 0.03


@pytest.mark.parametrize("kind", ["meadow", "verge"])
def test_wp113p2b_fine_texture_is_light_and_shade_of_one_hue(kind: Kind) -> None:
    """Red and near infrared between 0.2 and 0.8 m rise and fall together, as in the rough
    grass of the photographs (correlation 0.87 there, compared by eye and by a script outside
    the repository); at least 0.6 here (measured 0.8 to 0.9). Without the ramp's brightness
    the two go against each other."""
    for seed in seeds(ROOT, 3):
        _, red, nir = Ground(_document(kind, seed, 0.5)).image(32.0, 320, 1)
        found = []
        for picture in (red, nir):
            sigma = [size / 2.355 / 0.1 for size in (0.2, 0.8)]
            found.append(
                ndimage.gaussian_filter(picture, sigma[0])
                - ndimage.gaussian_filter(picture, sigma[1])
            )
        assert np.corrcoef(found[0].ravel(), found[1].ravel())[0, 1] >= 0.6


def test_wp113p2b_a_ramp_s_brightness_is_one_shade_for_all_its_stops() -> None:
    document = _document("meadow", 3, 0.5)
    surface = document["materials"]["g"]
    surface["layers"] = []
    shaded = Ground(document)
    brightness = surface["base"].pop("brightness")
    plain = Ground(document)
    points = np.random.default_rng(1).uniform(-20.0, 20.0, (20_000, 2))
    # one factor at each point, on every stop: the ratio of red to near infrared is unchanged
    lit = shaded.values[1:] @ shaded.weights(points)
    flat = plain.values[1:] @ plain.weights(points)
    np.testing.assert_allclose(lit[0] / lit[1], flat[0] / flat[1], rtol=1e-9)
    factor = lit[0] / flat[0]
    spread = np.sqrt(3.0) * brightness["cv"]
    assert factor.min() >= 1.0 - spread - 1e-9
    assert factor.max() <= 1.0 + spread + 1e-9
    assert factor.std() == pytest.approx(brightness["cv"], rel=0.05, abs=0)  # uniform noise
    assert factor.mean() == pytest.approx(1.0, abs=0.01)  # the mean reflectance stays

    surface["base"]["brightness"] = brightness
    surface["base"]["stops"][0]["brightness"] = brightness
    result = check_text(dump_yaml(document), kind="scene")
    assert any("not both" in issue.message for issue in result.issues)
