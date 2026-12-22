"""What the same objects cost as a table: one row an object, kinds listed once elsewhere.

    python measure_table.py COUNT SCRATCH_DIRECTORY [SPACING_M]

Compares Parquet with CSV, checks the columns, hashes the file, and runs today's overlap search
(``near_pairs`` and ``depths``) on arrays made from the table without any object models.
"""

import hashlib
import sys
from pathlib import Path

import common
import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

SCHEMA = pa.schema(
    [
        ("kind", pa.int16()),
        ("x_m", pa.float64()),
        ("y_m", pa.float64()),
        ("z_m", pa.float64()),
        ("heading_deg", pa.float64()),
        ("scale", pa.float64()),
        ("instance_id", pa.int32()),
    ]
)


def table(count: int, spacing_m: float) -> pa.Table:
    rng = np.random.default_rng(np.random.SeedSequence([common.SEED, count, 2]))
    xy = common.places(count, spacing_m)
    columns = [
        rng.integers(0, 20, count).astype(np.int16),
        xy[:, 0],
        xy[:, 1],
        np.full(count, 0.75),
        np.round(rng.uniform(0, 360, count), 2),
        np.round(rng.uniform(0.9, 1.1, count), 3),
        np.arange(1, count + 1, dtype=np.int32),
    ]
    return pa.table(columns, schema=SCHEMA)


def check(found: pa.Table) -> dict[str, np.ndarray]:
    """The checks a reader needs: schema, finite numbers, ranges, unique ids."""
    if not found.schema.equals(SCHEMA):
        raise SystemExit(f"wrong columns: {found.schema}")
    out = {name: found[name].to_numpy() for name in SCHEMA.names}
    for name in ("x_m", "y_m", "z_m", "heading_deg", "scale"):
        if not np.isfinite(out[name]).all() or np.abs(out[name]).max() > 1e6:
            raise SystemExit(f"{name} out of range")
    if out["scale"].min() <= 0 or out["kind"].min() < 0 or out["kind"].max() >= 20:
        raise SystemExit("scale or kind out of range")
    if len(np.unique(out["instance_id"])) != len(found):
        raise SystemExit("instance ids repeat")
    return out


def main() -> None:
    count, folder = int(sys.argv[1]), Path(sys.argv[2])
    from orss.services.geometry.instances import BOX, Instances
    from orss.services.geometry.pairs import depths, near_pairs

    spacing_m = float(sys.argv[3]) if len(sys.argv) > 3 else 9.0
    made = table(count, spacing_m)
    parquet, text = folder / f"t{count}.parquet", folder / f"t{count}.csv"
    pq.write_table(made, parquet, compression="zstd")
    pacsv.write_csv(made, text)
    del made
    watch = common.Watch(scene="table", count=count, spacing_m=spacing_m)
    watch.record["parquet_mb"] = round(parquet.stat().st_size / 2**20, 2)
    watch.record["csv_mb"] = round(text.stat().st_size / 2**20, 2)
    with watch.step("hash_csv"):
        hashlib.sha256(text.read_bytes()).hexdigest()
    with watch.step("read_parquet"):
        pq.read_table(parquet)
    with watch.step("read_csv"):
        found = pacsv.read_csv(
            text,
            convert_options=pacsv.ConvertOptions(
                column_types=SCHEMA, strings_can_be_null=False, null_values=[]
            ),
        )
    with watch.step("check_columns"):
        columns = check(found)
    with watch.step("to_instances"):
        turn = np.radians(columns["heading_deg"])
        rotation = np.zeros((count, 3, 3))
        rotation[:, 0, 0] = rotation[:, 1, 1] = np.cos(turn)
        rotation[:, 1, 0] = np.sin(turn)
        rotation[:, 0, 1] = -rotation[:, 1, 0]
        rotation[:, 2, 2] = 1.0
        half = np.array([2.25, 0.9, 0.75]) * columns["scale"][:, None]
        centre = np.stack([columns["x_m"], columns["y_m"], columns["z_m"]], axis=1)
        items = Instances(
            names=(),
            classes=(),
            kind=np.full(count, BOX, np.int8),
            center=centre,
            rotation=rotation,
            half=half,
            extent=np.einsum("nij,nj->ni", np.abs(rotation), half),
            round_radius=np.full(count, np.nan),
            things=(),
            translation=centre,
        )
    # Instances counts its names; near_pairs needs only the length
    items = Instances(**{**vars(items), "names": ("",) * count})
    with watch.step("overlap_search"):
        i, j, looked = near_pairs(items, 0.02)
        reach = depths(items, i, j, 0.02)
    watch.record["pairs"], watch.record["looked"] = len(i), looked
    watch.record["overlapping"] = int((reach > 0.18).sum())
    watch.show()


if __name__ == "__main__":
    main()
