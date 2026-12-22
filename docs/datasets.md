# Datasets: the dataset document and its draws

A dataset is `count` scenes numbered from 0, one chip each. The document says what varies and
by how much; every value of scene *i* follows from the document's `seed` and *i*. Building the
chips is not written yet (docs/design/mini-dataset.md); so far a document can be read and its
scenes drawn and turned into ordinary scene, sensor, atmosphere and run documents.

```yaml
kind: dataset
schema_version: 0
seed: 2027
count: 100
```

Everything else has a default; `orss.factory.spec.DatasetSpec` describes each field. An unknown
or wrong field is refused with its path and what would be valid.

| Varies | Default |
|---|---|
| Recipe | car park; 20 % of the train, val and test scenes are lawns |
| Car park | 16 to 48 bays, UK or US (test_assets: US), occupancy 0.1 to 0.95, condition 0 to 1 |
| Lawn | 20 to 45 m each way, 0 to 6 trees, condition 0 to 1 |
| Sun | a day of 2024, 8 to 16 h at longitude 0, 35 to 58° N, redrawn above 70° zenith |
| Air | mid-latitude summer (April to September) or winter; AOD550 log-normal (median 0.12, 0.03 to 0.6); water vapour 1.5 to 4 cm or 0.4 to 1.4 cm; continental, urban, maritime |
| View | ground pixel 0.10 to 0.15 m, up to 20° off nadir from any azimuth, any image heading, centre moved by up to a quarter of the paved area |
| Camera | fixed: five bands, 256 x 256 pixels, 120 m up, f/2.2 |

None of these distributions is a measurement of real car parks or weather, and the look of a
car park near condition 0.9 is not checked against photographs.

## Splits

`train`, `val`, `test` and `test_assets`, 14 : 2 : 2 : 2 in every block of 20 scene numbers, so
100 scenes are 70, 10, 10 and 10, and adding scenes moves none.

* A car park's layout follows from its bays and standard, not from its seed, so the bay counts
  are divided between the splits, interleaved: every split has small and large car parks.
* `held_out_assets` lists eight vehicle models, one of each kind that has two or more. Only
  `test_assets` scenes park them, and they park nothing else.
* `test_assets` holds car parks only, and all with US bays (whatever `uk_share`): UK bays take no
  full-size van, dual-rear-wheel pickup or truck, so on them some held-out models could never
  appear. Compare its scores with those of the US car parks in `test`, not with all of `test`.
  Trucks are never on UK bays in any split.
* Spectra, building and tree models are shared between splits.

## Reproducibility

Each purpose (layout, recipe numbers, sun, air, view, the two seeds) has its own generator from
`SeedSequence(seed, spawn_key=(0, i, purpose))`; the split comes from
`spawn_key=(1, block)`. So scene 57 is the same drawn alone, in any order and with any `count`.
`condition` is drawn to two decimals: with more, the car park recipe can write turf shares that
add to 1.0001, which the scene document refuses.

```python
from orss.factory.draws import describe, draw_scene
from orss.services.datasets import load_dataset

spec = load_dataset("{kind: dataset, schema_version: 0, seed: 2027}")
print(describe(draw_scene(spec, 57)))
```
