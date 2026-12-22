# Geodesy: map projection and local frame

Code: `orss.geo`. Design: [ADR-0003](../adr/0003-georeferencing-and-terrain.md).

## Transverse Mercator

Krüger's series to sixth order in the third flattening `n = f / (2 - f)`, as given by
C. F. F. Karney, *Transverse Mercator with an accuracy of a few nanometers*, J. Geodesy 85,
475-485 (2011), [arXiv:1002.1417](https://arxiv.org/abs/1002.1417).

With latitude `phi`, longitude `lambda` from the central meridian and eccentricity `e`:

    tau    = tan(phi)
    sigma  = sinh(e atanh(e tau / sqrt(1 + tau^2)))
    tau'   = tau sqrt(1 + sigma^2) - sigma sqrt(1 + tau^2)          conformal latitude
    xi'    = atan2(tau', cos(lambda))
    eta'   = asinh(sin(lambda) / sqrt(tau'^2 + cos^2(lambda)))
    xi     = xi'  + sum_j alpha_j sin(2j xi') cosh(2j eta')          j = 1..6
    eta    = eta' + sum_j alpha_j cos(2j xi') sinh(2j eta')
    A      = a / (1 + n) * (1 + n^2/4 + n^4/64 + n^6/256)
    E      = FE + k0 A eta
    N      = FN + k0 A (xi - xi_0)                                   xi_0: xi at (phi_0, 0)

The inverse subtracts the same form with coefficients `beta_j` and recovers `tau` from `tau'`
by Newton's method. Grid convergence (bearing of grid north, clockwise from true north) and
point scale follow from the derivatives of the series (equations 23-26 of the paper).

**Validity.** Errors below 5 nm within 3900 km of the central meridian (Karney); points
further off are refused. The coefficients are for ellipsoids like the Earth's.

## Frames

| Frame | Central meridian | Latitude of origin | k0 | False easting, northing (m) |
|---|---|---|---|---|
| `LocalFrame` | the origin's | the origin's | 1 | 0, 0 |
| UTM zone z | 6z - 183 | 0 | 0.9996 | 500 000, 0 (north) or 10 000 000 (south) |

The local frame refuses origins beyond 85 degrees of latitude. UTM is defined from 80 S to
84 N; the Norway and Svalbard zone exceptions of the military grid are not applied.

In the local frame the grid exceeds true distance by at most `d^2 / (2 R^2)` of itself at
`d` from the origin: 1.2 parts in a million at 10 km. Grid north differs from true north by
about `x tan(phi) / R` at `x` east of the origin.

NAD83 and ETRS89 coordinates are used as WGS 84; the difference, of the order of a metre,
is not corrected.

## Checks

| Oracle | Test |
|---|---|
| EPSG 9807 worked example ([epsg.io/9807-method](https://epsg.io/9807-method)) | British National Grid point to 5 mm |
| PROJ's printed output ([utm](https://proj.org/en/stable/operations/projections/utm.html)) | two UTM points, north and south, to 5 mm |
| Closed forms on a sphere | position, scale, convergence |
| Meridian arc by numerical integration | northing on the central meridian, pole included |
| Finite differences of the projection with the meridian radius | scale, convergence |
| Vincenty's inverse geodesic (1975), written in the test | local-frame distance and bearing |
