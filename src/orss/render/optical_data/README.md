# Optical constants of glass, metals and water

Unchanged copies of files of the [refractiveindex.info database](https://github.com/polyanskiy/refractiveindex.info-database)
(M. N. Polyanskiy, Sci. Data 11, 94, 2024), commit `e6d15e364f70de1cad8a96a20f75689f2fba8b21`
(2026-11-07), fetched 2026-12-22. Licence: CC0 1.0 (`LICENSE`; each file says so). Only the
file names differ. Including them was approved by the owner on 2026-12-22.

`water/Segelstein.yml` (liquid water, D. J. Segelstein, 1981; CC0 1.0, its header says so) is an
unchanged copy of the database's `database/data/main/H2O/nk/Segelstein.yml` at commit
`e6d15e364f70de1cad8a96a20f75689f2fba8b21`, fetched 2026-12-23 and approved by the owner the same
day (the commit was checked afterwards: its blob there, `14d42f35228eddd2923bdb410d21275baf45f67f`,
is that of this copy). ORSS takes its `n` everywhere and
its `k` from 700 nm up only: below, its absorption is many times that of pure water.

| File here | At the source (`database/data/`) | SHA-256 |
|---|---|---|
| `LICENSE` | `LICENSE` | `36ffd9dc085d529a7e60e1276d73ae5a030b020313e6c5408593a6ae2af39673` |
| `glass/soda-lime-Rubin-clear.yml` | `glass/misc/soda-lime/nk/Rubin-clear.yml` | `73139b7cc4ed0af9d347d1ccaec2cc4719584f9e10dd7232d2f2bd8d97f62d73` |
| `glass/soda-lime-Rubin-lowiron.yml` | `glass/misc/soda-lime/nk/Rubin-lowiron.yml` | `75afc98a417f0c33362dec0be9cc370af0567fef295e125b9c8744489cbf428a` |
| `glass/soda-lime-Rubin-green.yml` | `glass/misc/soda-lime/nk/Rubin-green.yml` | `55c76127666d42d4869c0d843b857785b56cf2dcc1979d597068006921bbf0a8` |
| `glass/soda-lime-Rubin-grey.yml` | `glass/misc/soda-lime/nk/Rubin-grey.yml` | `95c0685d26970f02a3f82b60e67b27f187b28e6a45db61a6a51429ca4c71cff9` |
| `metal/Al-Rakic.yml` | `main/Al/nk/Rakic.yml` | `e93b31fe821551836e5b000949c67c633b8a1ca1f2c5549f4db0f1c03b24844d` |
| `metal/Cr-Rakic-BB.yml` | `main/Cr/nk/Rakic-BB.yml` | `92f53df1385bd35ad83a3d10f222c6fd2360bc5f3dc12e09087e87fb29091559` |
| `metal/Fe-Querry.yml` | `main/Fe/nk/Querry.yml` | `b76542370867db5a77fed45342e511c2fd8c545915d3b7854578fa7b4ed7086d` |
| `water/Segelstein.yml` | `main/H2O/nk/Segelstein.yml` | `27005e9b485366a02dde84e467a972595e0a4a98db36951ddcfeaf38dd9011b2` |
| `metal/stainless-steel-Karlsson-austenitic.yml` | `other/alloys/stainless steel/nk/Karlsson-austenitic.yml` | `34eac3be29bae7cf517c1138312db2379f1c0762836e249d9aae047853e163b5` |

The citation of each set of constants is in its file (`REFERENCES`).

## Limits

Clean, smooth metal only. Stainless steel was read from a figure and ends at 2500 nm. Iron is a
stand-in for bare steel. Weathered metal and rusted steel are not covered (use a measured
spectrum). Zinc is not included (ADR-0004 section 5). The green and grey glass start at 320 nm. Outside a table
the value is NaN; nothing is extrapolated.
