# How green a place is where the map does not say

The rule the scene builder follows for woods, gardens and streets (WP-2.10p). It was written
before its effect on any picture was looked at, and it is a rule for any place: nothing in it was
fitted to an image. All shares are **cover seen from above**.

## Woods in leaf season

| Mapped as | Cover | Basis |
|---|---|---|
| `natural=wood`, `landuse=forest` | 0.90 (at least 0.80) | closed forest; a project choice, above the 0.40 that FAO's older forest assessments call closed [1] |
| the same with `wood:density` or `density` = `sparse` or `open` | 0.30 | FAO open forest, 0.10 to 0.40 [1]; the tag values are read by ORSS, not an OSM standard |
| `natural=scrub` | 0.60 of shrubs | chosen: above FAO's 0.10 for other wooded land [1] |
| `natural=heath` | 0.20 of shrubs, no trees | chosen |
| `landuse=orchard` | 0.40 in rows | chosen: an open canopy [1] |

Deciduous woods are bare in winter: November to March north of 35° N, May to September south of
35° S, when a month is given (assumed; nearer the equator they keep their leaves).

## Built-up land

The pervious share of each Local Climate Zone of Stewart and Oke [2], read from the reproduction
of their table in [3] (the ranges are the same), with cover by crowns over paving added on top.
Pervious ground includes bare soil, so these are upper readings for the low plants. The zone is
told from the map: the share of the zone's ground under buildings (compact from 0.40, sparse
below 0.15) and the mean building height (mid-rise from 10 m). Industrial, commercial and retail
land that is not compact is large low-rise.

| Zone | Pervious [2] | Vegetation from above (range) | Built to |
|---|---|---|---|
| Sparsely built | 0.60 to 0.80 | 0.60 to 0.80 | 0.65 |
| Open low-rise | 0.30 to 0.60 | 0.30 to 0.60 | 0.45 |
| Open mid-rise | 0.20 to 0.40 | 0.20 to 0.45 | 0.32 |
| Compact low-rise | under 0.30 | 0.15 to 0.35 | 0.25 |
| Compact mid-rise | under 0.20 | 0.05 to 0.25 | 0.15 |
| Large low-rise (industry, sheds, retail parks) | under 0.20 | 0.02 to 0.20 | 0.10 |

A check on the residential rows: gardens in London are 57 % vegetated [4], and lawns are about
60 % of domestic garden area in Sheffield [5].

**Climate.** Tree cover of cities is about 31 % where forest is the natural cover, 19 % in
grassland and 10 % in desert [6]. The builder takes the map to be in forest country unless told
otherwise (`climate`), and scales the targets by 1.0, 0.8 and 0.5 (chosen: trees fall faster than
all vegetation).

**Make-up.** About four tenths of the vegetation target is woody (street and garden trees,
shrubs, hedges); the rest is lawn in gardens (chosen, after the 60 % lawn of [5]). What is mapped
counts first: the builder only adds what is missing and never takes mapped greenery away.

## How the builder counts it

Settled while the builder was written, after the shares above:

- **Gardens** are the ground near houses, and residential land that nothing else claims.
- **The rough ground** under everything else counts as 0.7 grass (chosen).
- **Woods**: the stated cover counts the shrubs under the trees (0.15 of the floor, chosen).
- **Crown areas** of the library's plants are measured on 0.25 m cells, so small gaps between
  leaves count as crown, as in a forester's crown cover.

## Options

Of the builder (`BuilderOptions`):

- `greenery`: `typical` (the shares above), a share from 0 to 0.8, or `off`. Off invents no
  garden or street plant; mapped woods are still closed.
- `climate`: `forest`, `grassland` or `desert`; it also makes [grass](../physics/grass-by-season.md)
  drier.
- `month`: 1 to 12. In a winter month deciduous trees are bare trunks; branches are not modelled.

The invented plants are objects of the scene, and the build report gives the shares per kind of
area. A scene holds 5,000 objects: in a large box, woods and orchards become scatter entries, and
street, garden and hedge plants are thinned evenly (the report says how many). A scene still
too large for a document gets half, then a quarter, of them before they are dropped.

At 800 m of the local test extract (10,992 objects would be needed) about 6,000 of 6,910 assumed
garden shrubs, trees and hedge pieces are left out. The 5,000 limit is not what binds: an object
takes about 24 values and its provenance 7, so 5,000 of them already fill the 200,000 values (and
about half of the 4 MiB) a document may have, which are safety limits for untrusted text
([large scenes](../../development/design/large-scenes.md)). Checking is cheap (2.5 s and 0.2 GB
at 5,000 objects, 5 s and 0.5 GB at 50,000), and the 3D view draws what is beyond its budget as
boxes (16 s, 30 s and 72 s for 5,000, 20,000 and 50,000). Placing assumed plants from a table
beside the document would lift the limit without loosening it. On an invented town of 800 m that is wholly residential, under 3 % of the assumed plants fit.

## References

1. FAO, Forest Resources Assessment terms and definitions: forest above 10 % crown cover, open
   forest 10 to 40 %, closed forest above 40 %; other wooded land.
   https://www.fao.org/4/ad665e/ad665e03.htm and
   https://fra-data.fao.org/definitions/fra/2020/en/tad
2. Stewart, I. D. and Oke, T. R. (2012). Local Climate Zones for urban temperature studies.
   Bull. Amer. Meteor. Soc. 93, 1879–1900. https://doi.org/10.1175/BAMS-D-11-00019.1
3. Geletič, J., Lehnert, M. and Dobrovolný, P. (2016). Land surface temperature differences within
   local climate zones. Remote Sens. 8, 788. https://www.mdpi.com/2072-4292/8/10/788
4. Greenspace Information for Greater London, "London: Garden City?", a survey of gardens from
   aerial photography of 2006 to 2008 (figures read from search summaries of the report and
   https://www.gigl.org.uk/keyfigures/).
5. Gaston, K. J. et al. (2005), the Sheffield garden study, as quoted by later reviews; the
   original was not read.
6. Nowak, D. J. et al. (1996). Measuring and analyzing urban tree cover. Landscape and Urban
   Planning 36, 49–57. https://research.fs.usda.gov/treesearch/18804
