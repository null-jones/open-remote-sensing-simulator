# Gas absorption at run time (`orss.atmosphere.gas`)

This is the run-time half of gas absorption. The real table is built locally from HITRAN lines ([how, and its measured accuracy](gas-table-build.md)); the numbers in this note are for synthetic lines. The decision and its limits are in [the research note](../research/gas-absorption-and-solar.md).

## Method

The spectrum is divided into cells (in nm). Each cell has a few representative wavenumbers `k` with weights `w_k >= 0`, `sum w_k = 1`, such that the mean over the cell of any monochromatic quantity `f` is `sum_k w_k f(k)`. A solver adds the gas optical depth of each layer at each point to its own extinction, solves every point, and averages the **results**.

```
u(gas, layer) = N_air x_mean,  N_air = dp N_A / (g M)          column, molecules cm-2
p_eff, T_eff  = sum over the absorber of p and T               Curtis-Godson
tau(layer, k) = sum over thin layers and gases of u sigma(k, p_eff, T_eff, x_water)
```

`layer_optical_depth(table, profile, level_altitude_m)` is the whole interface to the solver: `optical_depth` has shape `(n_layers, n_points)`, top layer first, and the requested levels may be as few as the solver wants because each layer sums the profile's thinner ones. `cell_solar_irradiance`, `cell_mean` and `cells_to_grid` bring results to the run grid; `direct_beam` does it for the direct sun and view paths.

### Why transmittances are never averaged first

Regular strong Lorentz lines, two-way path, product of the two mean transmittances against the mean of the product:

| Mean one-way transmittance | 0.95 | 0.8 | 0.5 | 0.2 |
|---|---|---|---|---|
| Error of the product of means | -1.6 % | -11 % | -26 % | -43 % |

The size depends on the line structure (ADR-0001 quotes 0.6, 7 and 29 % for its case). The averaged transmittance `T_dir` must therefore never be multiplied by an averaged irradiance; use the two-way terms.

### All the products assembly needs

`assembly_products` takes the solver's per-point `T_dir`, `t_d`, `s` and the irradiances `E_k` (direct sun and each sky basis) and returns cell means of `T_dir E_k`, `t_d E_k` and, for the coupling term, of `T_dir E_k (s/(1-s r0))^n` and `t_d E_k (s/(1-s r0))^n`, `n = 1..N`. With `A_k` the scene-mean transfer of source `k` and `r = <K_sky,iso>` (both smooth in wavelength):

```
dL_sky = s <L_surf> / (1 - s r),   <L_surf> = sum_k E_k A_k
s / (1 - s r) = sum_{n>=1} (r - r0)^(n-1) (s / (1 - s r0))^n
```

So every stored array depends on the atmosphere alone and the scene enters as polynomial coefficients. The truncation error relative to the coupling term is `q^N`, `q = s |r - r0| / (1 - s r0)`; with `s <= 0.3`, `r0 = 0.5` it is at most 3 % (`N = 2`) and 0.6 % (`N = 3`, default), below 1.5 % and 0.3 % of the surface signal. A hazy blue band with `s` near 0.4 gives 1.6 % of the coupling term at `N = 3`. This assumes `K` and `r` are constant across a cell. The denominator uses `<K_sky,iso>`, the scene's response to the isotropic sky, where ADR-0001 writes `pi <L_surf>/E_g`; the two agree for a uniform Lambertian surface, and the ADR should be updated if this form is adopted. `AtmosphereTables` has no fields for the diffuse or coupling moments yet. The representative points are fitted to transmittance only, so their accuracy for `t_d`- and `s`-weighted means is unverified until WP-1.9b compares with line-by-line solver runs.

## Table format (`orss.gas-table`, version 1)

A `.npz` read with `allow_pickle=False`: `cell_edges_nm`, `point_cell`, `wavelength_nm`, `weight`, `pressure_hpa`, `temperature_k`, `water_mole_fraction`, `cross_section_cm2_<GAS>` (float32; `(n_p, n_T, n_points)`, with a leading water axis for H2O), and a JSON `metadata` string with format, version, `wavelength_medium` (`vacuum` or `air`), `provenance`, `source_terms`, `absent`, `water_line_wings` and a SHA-256 of the content. No unit or wavelength conversion is done on loading.

Recommended grid: 30 pressures log-spaced from 0.01 to 1100 hPa, temperatures 150 to 350 K every 20 K, water mole fractions 0, 0.02, 0.04, 0.06. With seven gases this is 13 kB per point, about 130 MB for 10 000 points (the point count for real gases is a guess until the fit has been run on real lines).

## Interpolation

`ln sigma` is cubic (four-point) in `ln p` and in `T`; `sigma` is linear in water mole fraction. Where a stencil holds an absent (zero) value, it falls back to bilinear in `ln sigma`. Below the lowest pressure node the lowest value is used; anything else outside the grid raises.

Measured on single Voigt lines (lower-state energy 100 to 3000 cm-1, 0 to 9 cm-1 from centre, 1 to 1100 hPa, 190 to 320 K), worst relative error:

| Scheme | Worst error |
|---|---|
| Linear in ln p, linear in T | 4 to 7 % |
| Linear in ln p, cubic in T | 1.4 to 1.7 % |
| **Cubic in ln p, cubic in T** (used) | 0.1 to 0.24 % |

## Choosing points

`fit_cell` takes high-resolution transmittances of training paths and solar weights. It finds the non-negative weights over up to 150 candidate samples that minimise the worst error (a linear programme, SciPy HiGHS), then removes the smallest weights while the error stays within tolerance. The first version picked points greedily; it could flip between 2 and 5 points under 1e-15 noise, against the rule that no result may turn on rounding. The training set must contain what the table will serve: columns above several heights, several air masses, the gases' amounts varied independently. On one synthetic 10 cm-1 cell (27 lines of H2O and CO2, 96 training paths, 2000 samples), measured with the first, greedy, selection:

| Tolerance | Points | Worst error on unseen atmospheres | Worst two-way error, whole chain |
|---|---|---|---|
| 0.01 | 8 | 0.0069 | 0.0045 |
| 0.003 | 10 | 0.0020 | 0.0017 |
| 0.001 | 16 | 0.0005 | 0.0005 |

Errors are absolute transmittance. The fit controls transmittance only; scattering couples it to path radiance, so WP-1.9b must check path radiance against line-by-line solver runs. It assumes a solar weight constant in the choice of atmosphere and one set of points per cell for all gases.

## Profiles

`standard_profile` uses the pressure and temperature formula of the U.S. Standard Atmosphere, 1976. **The gas profiles are not the AFGL profiles** (Anderson et al. 1986, AFGL-TR-86-0110): only a PDF of that report was found, and none was saved or transcribed. They are ORSS approximations: water vapour exponential (2 km) plus 4 ppm; ozone in Green's form (peak 22 km, width 4.5 km) plus 30 ppb; constant CO2 420, CH4 1.9, N2O 0.335, CO 0.1 ppm and O2 20.946 %. Default columns (1.42 cm water, 344 DU ozone) are the nominal U.S. Standard values, from memory. CH4, N2O and CO in reality fall with height in the stratosphere, so their columns are a few percent high. Surface temperature follows the standard atmosphere and cannot yet be set separately. The other five standard profiles of the atmosphere spec are not provided.

## Not included

Water-vapour and other continua, collision-induced absorption, ozone (cross-section data, not lines; the table build adds it from its own file, see gas-table-build.md), line mixing, Raman scattering. A table records what it omits in `absent`, and in `water_line_wings` whether the H2O lines hold the whole profile inside the 25 cm-1 cut (`cut_25cm`) or have the value at 25 cm-1 subtracted (`cut_25cm_minus_pedestal`, the only form an MT_CKD continuum may be added to).

## What the table builder must supply

Cells; per point a wavenumber (as `wavelength_nm`, in the stated medium) and weight from `fit_cell`, with `sample_weight` = wavenumber interval times solar irradiance; cross-sections at those points on the grid above, with H2O self-broadening; ozone Chappuis cross-sections; provenance, source terms and the list of absent physics; a measured interpolation error on real lines (line cut-offs and line mixing are not covered above) and a check of band path radiance.
