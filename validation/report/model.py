"""The schema of ``report.json``."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class _Model(BaseModel):
    # an infinite |z| (an error where no noise at all was seen) stays valid JSON as a string
    model_config = ConfigDict(extra="forbid", ser_json_inf_nan="strings")


class Headline(_Model):
    """The one quantity of a test that the table shows: an image average at one wavelength."""

    quantity: str
    wavelength_nm: float
    unit: str
    expected_label: str
    simulated_label: str
    expected: float
    simulated: float
    standard_error: float
    difference_pct: float | None
    uncertainty_pct: float | None


class Line(_Model):
    """One line of the table: a headline with the |z| and resolution of its quantity."""

    headline: Headline
    max_abs_z: float
    resolution_pct: float | None
    figure: str | None


class ComparisonRecord(_Model):
    """One statistical comparison (``validation.l1.compare.Comparison``)."""

    name: str
    passed: bool
    max_abs_z: float
    max_abs_error: float
    tolerance: float
    failures: int
    reason: str


class Seed(_Model):
    """``numpy.random.SeedSequence(entropy, spawn_key=spawn_key)``."""

    entropy: int
    spawn_key: list[int]


class Row(_Model):
    """One test: a scene case or a consistency check."""

    id: str
    name: str
    kind: Literal["scene case", "consistency check"]
    tests: str
    status: Literal["pass", "fail", "error"]
    message: str
    #: one, or two for a plate (direct sun, then sky); none if the test did not run
    lines: list[Line]
    max_abs_z: float | None
    resolution_pct: float | None
    #: why the test cannot see a 1% error, where it cannot
    limit: str
    comparisons: list[ComparisonRecord]
    seed: Seed
    seconds: float


class Level(_Model):
    """The rows of one validation level. L2 and L3 would be further entries."""

    level: str
    title: str
    rows: list[Row]


class Report(_Model):
    schema_version: Literal[2] = 2
    date: str
    orss_version: str
    git_commit: str
    git_dirty: bool | None
    platform: dict[str, str]
    settings: dict[str, str]
    root_seed: int
    command: str
    partial: bool
    tests_total: int
    tests_run: int
    passed: int
    failed: int
    not_run: list[str]
    verdict: str
    levels: list[Level]
    seconds: float

    def rows(self) -> list[Row]:
        return [row for level in self.levels for row in level.rows]
