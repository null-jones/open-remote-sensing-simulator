"""WP-1.10b: ``python -m validation.report``, acceptance criteria A to F."""

import ast
import getpass
import json
import math
import re
import tempfile
from pathlib import Path

import numpy as np
import pytest
from tests.validation.test_checks import FAULTS, truthful
from validation.l1 import cases
from validation.l1.reference import TracerRenderer
from validation.report import __main__ as command
from validation.report import run
from validation.report.entries import ALL, CASES, CHECKS, QUICK
from validation.report.model import Report, Row, Seed
from validation.report.notes import BLIND_SPOTS, OTHER_MEANS
from validation.report.render import cells
from validation.report.run import _check_sides, scrub

REPO = Path(__file__).resolve().parents[2]
PLATE = "horizontal_plate_30"
EDGE = "diagonal_mixture_45"


def _run(directory, *options, renderer=None):
    code = command.main(["--out", str(directory), *options], renderer)
    report = Report.model_validate_json((directory / "report.json").read_text(encoding="utf-8"))
    return code, report


def _table(markdown):
    """The result table of ``report.md``: one list of cells per row."""
    rows = [line for line in markdown.splitlines() if line.startswith("| ")]
    cells_of = [[c.strip().strip("*") for c in re.split(r"(?<!\\)\|", line)[1:-1]] for line in rows]
    return cells_of[2:]  # after the headings and the rule under them


def _assert_nothing_private(directory):
    """No path, user name or address of this machine in any file under ``directory``."""
    banned = [str(REPO), str(Path.home()), tempfile.gettempdir(), "/Users/", "/home/", "@"]
    user = re.compile(rf"(?<![A-Za-z0-9]){re.escape(getpass.getuser())}(?![A-Za-z0-9])")
    for path in directory.rglob("*"):
        if path.is_dir():
            continue
        raw = path.read_bytes()
        picture = path.suffix == ".png"
        if not picture:
            text = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "", raw.decode("utf-8"))
            assert not user.search(text), path.name
            raw = text.encode()
        for word in banned:
            if not (picture and word == "@"):
                assert word.encode() not in raw, (path.name, word)


def test_a_quick_run_with_the_real_renderer_passes_and_agrees_with_itself(tmp_path):
    """A and F: it passes, writes three files, the JSON validates, the table is the JSON.

    One test, so that the real renderer runs once however the tests are shared out.
    """
    pytest.importorskip("embreex", reason="the 'render' extra is not installed")
    code, report = _run(tmp_path, "--quick")
    assert code == 0, report.verdict
    for name in ("report.md", "report.html", "report.json"):
        assert (tmp_path / name).stat().st_size > 1000, name
    assert [r.id for r in report.rows()] == [e.id for e in ALL if e.id in QUICK]
    assert (report.passed, report.failed) == (len(QUICK), 0)
    assert report.settings["ray caster"] == "embree"
    lines = [(row, line) for row in report.rows() for line in row.lines]
    for row, line in lines:
        assert (tmp_path / line.figure).read_bytes().startswith(b"\x89PNG"), row.id

    table = _table((tmp_path / "report.md").read_text(encoding="utf-8"))
    for shown, (row, line) in zip(table, lines, strict=True):
        h = line.headline
        assert shown[0] == row.id
        # a coarse test says why after its figure
        assert [*shown[3:8], shown[8].split(" (")[0]] == [
            f"{h.expected:.5g}",
            f"{h.simulated:.5g}",
            f"{h.difference_pct:+.3f}",
            f"{h.uncertainty_pct:.3f}",
            f"{line.max_abs_z:.2f}",
            f"{line.resolution_pct:.2f}",
        ]
        assert shown[9] == "pass"
        # and the numbers agree with each other
        relative = 100 * (h.simulated - h.expected) / abs(h.expected)
        assert h.difference_pct == pytest.approx(relative, rel=1e-9, abs=1e-12)

    # self-contained: the figures inside, no script, nothing fetched
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "<script" not in page
    assert "url(" not in page
    assert not re.search(r"""(src|href)=["'](?!data:)""", page)
    assert page.count("data:image/png;base64,") == len(lines)
    assert report.verdict in page
    _assert_nothing_private(tmp_path)


@pytest.mark.parametrize("fault", ["0.5% too bright", "K_sky per unit irradiance"])
def test_a_wrong_renderer_fails_the_report_and_is_named(tmp_path, fault):
    """B: a failing verdict, a non-zero exit code and the case's name, first in the report."""
    code, report = _run(tmp_path, "--case", PLATE, renderer=FAULTS[fault])
    assert code == 1
    assert report.failed == 1
    assert "FAILED" in report.verdict
    assert PLATE in report.verdict
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert text.index("## Failed tests") < text.index("## This run")
    assert f"`{PLATE}` (FAIL)" in text
    assert _table(text)[0][0] == PLATE
    assert _table(text)[0][-1] == "FAIL"
    assert 'class="verdict bad"' in (tmp_path / "report.html").read_text(encoding="utf-8")


def test_a_failed_case_stands_first(tmp_path):
    """B: a failure comes before the tests that ran before it."""

    def wrong_on_mixtures(case, seed):
        render = FAULTS["0.5% too bright"] if case.name == "diagonal_mixture" else truthful
        return render(case, seed)

    code, report = _run(tmp_path, "--case", PLATE, "--case", EDGE, renderer=wrong_on_mixtures)
    assert code == 1
    assert [r.status for r in report.rows()] == ["pass", "fail"]
    table = _table((tmp_path / "report.md").read_text(encoding="utf-8"))
    assert [row[0] for row in table] == [EDGE, PLATE, PLATE]  # a plate has two lines


def test_a_case_that_raises_is_reported_and_the_others_run(tmp_path):
    """C: the exception's message is in the report, and it counts as a failure."""

    def breaks(case, seed):
        if case.name == "horizontal_plate":
            raise RuntimeError(f"no memory at {tmp_path / 'x' / 'y.bin'} for <boom|boom>")
        return truthful(case, seed)

    code, report = _run(tmp_path, "--case", PLATE, "--case", EDGE, renderer=breaks)
    assert code == 1
    by_id = {r.id: r for r in report.rows()}
    assert by_id[PLATE].status == "error"
    assert by_id[PLATE].message.startswith("RuntimeError: no memory at <")
    assert by_id[PLATE].lines == []
    assert by_id[EDGE].status == "pass"
    assert (report.passed, report.failed) == (1, 1)
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "DID NOT RUN" in text
    assert "RuntimeError: no memory" in text
    assert "&lt;boom" in text
    assert "<boom" not in (tmp_path / "report.html").read_text(encoding="utf-8")


def test_a_renderer_that_returns_nan_is_an_error_and_not_a_pass(tmp_path):
    """C: a result that cannot be judged counts as a failure."""

    def nan(case, seed):
        t = truthful(case, seed)
        return type(t)(t.k_dir_per_sr * np.nan, t.k_sky, t.samples)

    code, report = _run(tmp_path, "--case", PLATE, renderer=nan)
    assert code == 1
    assert report.rows()[0].status == "error"
    assert "finite" in report.rows()[0].message


def _without_times(directory):
    data = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    del data["date"], data["seconds"]
    for level in data["levels"]:
        for row in level["rows"]:
            del row["seconds"]
    return data


def test_the_same_seed_gives_the_same_json(tmp_path):
    """D: byte for byte the same apart from the date and timings; seeds are recorded."""
    pytest.importorskip("embreex", reason="the 'render' extra is not installed")
    options = ("--case", PLATE, "--case", "shadow_edge", "--seed", "7")
    for name in ("a", "b"):
        _run(tmp_path / name, *options)
    first, second = _without_times(tmp_path / "a"), _without_times(tmp_path / "b")
    assert first == second
    assert first["root_seed"] == 7
    for row in first["levels"][0]["rows"]:
        index = [e.id for e in ALL].index(row["id"])
        assert row["seed"] == {"entropy": 7, "spawn_key": [index]}
    _run(tmp_path / "c", "--case", PLATE, "--seed", "8")
    other = _without_times(tmp_path / "c")["levels"][0]["rows"][0]
    assert (
        other["lines"][1]["headline"]["simulated"]
        != (first["levels"][0]["rows"][0]["lines"][1]["headline"]["simulated"])
    )


def test_a_case_does_not_depend_on_which_others_run(tmp_path):
    """D: --case reproduces the numbers of the full run."""
    _run(tmp_path / "both", "--case", PLATE, "--case", EDGE, renderer=truthful)
    _run(tmp_path / "one", "--case", EDGE, renderer=truthful)
    both = _without_times(tmp_path / "both")["levels"][0]["rows"][1]
    assert _without_times(tmp_path / "one")["levels"][0]["rows"] == [both]


@pytest.mark.parametrize("options", [("--case", PLATE), ("--quick",)])
def test_a_partial_run_says_so_at_the_top(tmp_path, options):
    """E: --case and --quick never read like a full run."""

    def broken(case, seed):
        raise RuntimeError("not rendered")

    _, report = _run(tmp_path, *options, renderer=broken)
    assert report.partial
    assert report.tests_run < report.tests_total == len(ALL)
    assert len(report.not_run) == report.tests_total - report.tests_run
    assert report.verdict.startswith("Partial run")
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert text.index("PARTIAL RUN") < text.index("FAILED")
    assert "PARTIAL RUN" in (tmp_path / "report.html").read_text(encoding="utf-8")
    assert options[0] in report.command


def test_the_report_says_up_front_what_a_pass_does_not_show(tmp_path):
    """E: never more than was tested: no measurements, synthetic sun, gases need a table."""
    _run(tmp_path, "--case", PLATE, renderer=truthful)
    for name in ("report.md", "report.html"):
        text = (tmp_path / name).read_text(encoding="utf-8")
        start = text.index("What a pass does not show")
        section = text[start : text.index("This run")]
        for words in ("measurements", "synthetic", "gas table"):
            assert words in section, (name, words)


def test_only_a_run_of_everything_is_complete(tmp_path):
    """E: a run without options lists every test; one that cannot run is a failure."""

    def broken(case, seed):
        raise RuntimeError("no renderer")

    code, report = _run(tmp_path, renderer=broken)
    assert code == 1
    assert not report.partial
    assert report.not_run == []
    assert report.failed == len(ALL)
    assert all(r.status == "error" for r in report.rows())
    assert "PARTIAL" not in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_the_report_holds_every_case_of_the_suite():
    """E: a case added to validation/l1 must be added to the report."""
    built = [e.build() for e in CASES]
    assert [c.name for c in built] == [c.name for c in cases.all_cases()]
    for mine, theirs in zip(built, cases.all_cases(), strict=True):
        assert mine.scene == theirs.scene
        assert mine.view == theirs.view
        assert mine.renders == theirs.renders
    assert len({e.id for e in ALL}) == len(ALL)


def test_no_path_user_name_or_address_of_this_machine_is_written(tmp_path):
    """F: also when a renderer's message holds them."""

    def leaks(case, seed):
        raise OSError(
            f"{REPO}/secret {Path.home()}/x {tempfile.gettempdir()}/y /Users/someone/z "
            f"C:\\Users\\someone\\z {getpass.getuser()} someone@example.org"
        )

    _run(tmp_path, "--case", PLATE, renderer=leaks)
    _assert_nothing_private(tmp_path)


def test_scrubbing_keeps_the_sense_of_a_message():
    """F: units and names survive; only paths, names and addresses go."""
    text = "K_dir in W/m2/sr/nm: 3 of 4 values; see docs/guides/specs.md at 0x7f00deadbeef"
    assert scrub(text) == "K_dir in W/m2/sr/nm: 3 of 4 values; see docs/guides/specs.md at 0x..."
    assert scrub(f"{REPO}/validation/l1/cases.py") == "<repository>/validation/l1/cases.py"


def test_the_plates_show_direct_sunlight_and_sky_on_lines_of_their_own(tmp_path):
    """WP-1.10e: rho cos(theta) / pi is in the table, beside the sky."""
    _, report = _run(tmp_path, "--case", PLATE, renderer=truthful)
    direct, sky = report.rows()[0].lines
    assert "direct sunlight" in direct.headline.quantity
    assert "sky" in sky.headline.quantity
    rho = {450.0: 0.2, 550.0: 0.5, 850.0: 0.8}[direct.headline.wavelength_nm]
    expected = rho * math.cos(math.radians(30)) / math.pi
    assert direct.headline.expected == pytest.approx(expected, rel=1e-9, abs=0)
    table = _table((tmp_path / "report.md").read_text(encoding="utf-8"))
    assert [row[0] for row in table] == [PLATE, PLATE]
    for line in (direct, sky):
        assert (tmp_path / line.figure).is_file()


@pytest.mark.parametrize("entry", CHECKS, ids=[e.id for e in CHECKS])
def test_the_two_sides_shown_for_a_check_are_those_it_compared(entry, monkeypatch):
    """A: a check's row shows numbers whose difference is the one the check judged."""
    monkeypatch.setattr(run, "SUNS", 64)
    case = entry.build().with_vertices(3)
    comparisons, sides = _check_sides(
        entry, case, np.random.SeedSequence(3), TracerRenderer(samples=10, vertices=3)
    )
    assert [s.comparison for s in sides] == comparisons
    for side in sides:
        difference = np.abs(side.simulated - side.expected).max()
        assert difference == pytest.approx(side.comparison.max_abs_error, rel=1e-6, abs=1e-12)


@pytest.mark.parametrize(
    "name", sorted({t for note in (*BLIND_SPOTS, *OTHER_MEANS) for t in note.tests})
)
def test_every_test_the_report_cites_exists(name):
    """E: the report may only point at tests that are there."""
    path, function = name.split("::")
    tree = ast.parse((REPO / path).read_text(encoding="utf-8"))
    assert function in {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}


def test_an_unknown_case_is_refused_with_the_names(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        command.main(["--out", str(tmp_path), "--case", "nonsense"])
    assert stop.value.code == 2
    assert "horizontal_plate_30" in capsys.readouterr().err


def test_a_case_name_selects_all_its_variants():
    assert [e.id for e in command.select(["horizontal_plate"], False)] == [
        f"horizontal_plate_{z}" for z in (0, 30, 60, 80)
    ]


def test_an_earlier_report_does_not_survive_a_crash(tmp_path, monkeypatch):
    (tmp_path / "report.json").write_text("old pass", encoding="utf-8")

    def crash(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(command, "run_entries", crash)
    with pytest.raises(KeyboardInterrupt):
        command.main(["--out", str(tmp_path)])
    assert not (tmp_path / "report.json").exists()


def test_a_row_without_a_result_shows_dashes():
    row = Row(
        id="x",
        name="x",
        kind="scene case",
        tests="t",
        status="error",
        message="m",
        lines=[],
        max_abs_z=None,
        resolution_pct=None,
        limit="",
        comparisons=[],
        seed=Seed(entropy=1, spawn_key=[0]),
        seconds=0.0,
    )
    assert cells(row)[0][2:9] == ["—"] * 7
