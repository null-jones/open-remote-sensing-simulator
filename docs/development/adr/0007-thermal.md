# ADR-0007: Thermal imagery, 3 to 14 µm

| | |
|---|---|
| Status | Proposed, 2026-12-22 (WP-6.0). Design only: optical work comes first |
| Affects | path histories, assembly, atmosphere, gas table, materials, scene documents, instrument, labels |
| Read against | `647de4a`; file and line numbers refer to it |
| Marks | **Measured**: a scratch calculation or a small run for this record. **Guess**: not measured. **Memory**: stated without a source read. **Summary**: seen only in a search summary, not in the paper |

## Decision in short

1. One trace still serves every wavelength. Emission is a second, one-channel store of path histories beside
   today's. Temperature enters it as **temperature nodes**: Planck spectra at fixed temperatures, used like any
   other spectrum of the table.
2. Emission is written as **differences** of Planck radiance along the path. An isothermal scene is then black
   in every sample, whatever its materials, and no emissivity spectrum is needed in the trace.
3. Temperature is a property of the **point that is hit**, not of the object or the pixel.
4. First level of temperature: given by the user, one value or a sunlit and a shaded one. A one-dimensional heat
   balance follows. A coupled three-dimensional balance is out of scope.
5. Emissivity is one minus directional-hemispherical reflectance, mostly from ECOSTRESS.
6. A second gas table, in today's format, covers 3 to 14 µm. The water-vapour continuum is never shipped.
7. The first atmosphere solver has absorption and emission only; scattering is added afterwards.
8. **One thing was wrong and is fixed (WP-6.0b):** a thermal sensor with `atmosphere: none` gave a plausible
   file of reflected sunlight without emission, about 2000 times too dark (section 8).

## 1. Radiance

### 1.1 The terms

At the sensor, per wavelength, `L = L_path + T_up · L_surface + adjacency`.
`L_path` is emission of the air (and, by day in the MWIR, scattered sunlight). `L_surface` holds the surface's
own emission, reflected sky emission, reflected sun, and light from neighbours after any number of bounces. The
sun matters in the MWIR only. **Measured** (black-body sun, no air, surface at 300 K, reflectance 0.1, sun 45°
from the zenith):

| Wavelength, µm | 3 | 3.7 | 4 | 4.6 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|---|
| Reflected sun / own emission | 11 | 0.75 | 0.31 | 0.08 | 0.04 | 0.002 | 0.0007 |

Decision: solar terms are computed below 5.5 µm only. Today's range is not quite free of emission: for a 330 K
surface of reflectance 0.1 it is 0.7 % of the reflected sun at 2300 nm and 2.7 % at 2500 nm. Optical runs keep
ignoring it; the limit is documented.

### 1.2 Emission along a path

Let a path hit points 1, 2, … with temperatures `T_k` and spectra `ρ_k` (reflectance, or transmittance for a
leaf), with sampling weight `W_k`. By Kirchhoff's law the emissivity towards the viewer is one minus all that
the surface scatters. Subtracting `B(T_k)` from the incoming radiance at each point gives, without
approximation,

`L = B(T_1) + Σ_{k≥2} W_k ρ_1…ρ_{k−1} [B(T_k) − B(T_{k−1})] + W_end ρ_1…ρ_n [L_sky − B(T_n)]`

- Every bracket is zero in an isothermal enclosure, so `L = B(T)` in every sample: no noise, any BSDF.
- Only today's reflectance symbols occur, so emissivity cannot disagree with reflectance. Bounces, neighbours'
  emission and reflected sky are all in the one sum.
- A path cut at the depth limit counts as closed at its last temperature, a mild error.
- With temperature contrast there is no gain over adding up emissions one by one: the two noises were equal.
  **Measured** in a street canyon, 64 samples: 0.11 K at 4 µm, 0.17 K at 10 µm.

Conditions on the implementation:

- The sky and `−B(T_n)` must use the **same escaping ray**. The separate sky sampling for glossy surfaces
  (`tracer.py:627`) is not used for the thermal sky.
- A ray that leaves below the horizon at the edge of a terrain is closed at its last temperature. Today
  `sky_values` returns 0 there, which would be a hole at 0 K.
- Any energy a BSDF model loses appears as emission. The truth layer therefore reports one minus the model's own
  albedo, and the packages test it for metal and rough glass.
- Air between surfaces is ignored, as today. That is poor inside the strong bands (4.2–4.4 and 5.5–7.5 µm),
  where the ground is hardly visible from above anyway.

### 1.3 What a history carries: temperature nodes

The temperature varies inside an object, so a class index is not enough, and storing an exact temperature per
record would stop records from merging. Decision, on the pattern of ADR-0004's angle nodes: a fixed geometric
ladder of temperatures; each vertex temperature is split over its two neighbours with linear weights; each node
is one row `B(λ, T_node)` in the table of spectra.

**Measured** worst error, 200–400 K, at 3 / 4 / 5 / 8 / 10 / 14 µm: 14 / 10 / 8 / 4 / 3 / 2 mK for a ratio of
1.005 between nodes (427 nodes from 180 to 1500 K), and 54 / 40 / 31 / 17 / 13 / 8 mK for 1.01 (215 nodes).
1.005 is chosen for the first hit, and every second node (1.01) for later points, whose error is multiplied by a
reflectance. Symbols are `uint16`, so 427 more are no problem.

The records go to a **separate `Histories` object with one channel**, signed weights and the same keys. It
expands into an emission cube. It is not an extra sky channel, because `TransferBlock` rightly refuses negative
values. Reflected sky emission needs four more ordinary channels (section 4.3).

**Memory and cost.** Record counts **measured** in a toy canyon (three materials, temperature varying
everywhere, 64 samples per pixel, eight bounces). Reflectance as today: 27 records per pixel of 104 bytes, 2.8
kB. Emission: 150 records of 32 bytes, 4.8 kB (188 without the coarser second ladder). About 80 MB for a tile of
128 × 128 pixels. Expansion costs one multiplication per record, channel and wavelength: about 150 per pixel and
wavelength against 270 today, so roughly half as much again (**guess**). With given temperatures (level A) there
are only a few distinct values and far fewer records. Tracing itself is unchanged.

**Consequences.** A changed temperature needs a new trace. A dataset that randomises temperatures without
retracing can instead use one symbol per *object and exposure* (level A only); the same store holds both. A
single mean temperature per pixel is not accepted: for a pixel half at 300 K and half 20 K warmer it is wrong by
1.6 K at 4 µm and 0.5 K at 10 µm (**measured**).

### 1.4 Assembly

`L = L_path,th + T̄_up · L_em + Σ_j ⟨T_up D_j⟩ K_th,j + today's solar terms`, with

- `L_em` the emission cube (all terms in `B` above), `K_th,j` the transfer for thermal sky shape `j`;
- `T̄_up` the plain mean over a cell: emission is smooth inside a cell, so no two-way product is needed;
- `⟨T_up D_j⟩` a two-way product, formed per gas point and then averaged, as ADR-0001 requires, because
  downwelling is strong exactly where transmittance is low.

Adjacency uses today's formula with the emission included in the mean surface radiance, so the frozen first pass
of WP-1.17 must also return the mean of `L_em`. The thermal tables are a new object beside `AtmosphereTables`;
that class stays solar.

## 2. Surface temperature

| Level | What the user gives | What it can do | When |
|---|---|---|---|
| **A** Given | Per object, ground or layer: `temperature_k`, or `sunlit_k` and `shaded_k`. Default: air temperature | Any scene, day or night; engines, roofs, water; exact truth. No thermal memory of past shadows | First |
| **B** Heat balance | Weather for 24–48 h and a thermal class per material | Physically consistent contrast through the day, thermal shadows that lag the sun | Later |
| **C** Coupled 3-D | – | Lateral conduction, exchange between facets, air flow | Out of scope; use level A with outside results |

A is first: no new physics, exact radiance tests, what a dataset randomises, and the override for level B.

**Level A.** The tracer already casts a shadow ray at every vertex and knows whether it is lit
(`tracer.py:604`), so choosing `sunlit_k` or `shaded_k` is free, and penumbras come out as mixtures. A sharp
switch is right for thin metal: a 1 mm steel sheet has a time constant of about 3 minutes. It is wrong for
concrete. After a step in sunlight a thick concrete slab has made 32 % of its change after 10 minutes, 56 %
after 1 h and 86 % after 16 h (**measured**, half-space, effusivity 1255, heat transfer 20 W m⁻² K⁻¹; material
values from **memory**).

**Level B.** One-dimensional conduction per *thermal class* (material, thickness, back condition) with absorbed
sun, sky emission, convection and radiation. Linearised around a base run:

`T(x) = T_base + Σ_h G_h · α · S_h(x) + G_sky · (V(x) − 1)`

`S_h(x)` is the direct sun received at past time `h`, `V(x)` the sky view, `G` the response of the class,
computed once per class. The renderer supplies both: at each vertex about 8 shadow rays to past sun positions,
spaced logarithmically, and 8 cosine-weighted rays for the sky view. Nothing is stored per facet, so it works
for terrain and copies. Eight sky rays give about 1.1 K noise per sample, 0.14 K at 64 samples, and a bias of
about 6 mK (**estimates**). Sixteen more occlusion rays per vertex are its cost; Embree is 1–15 % of the time
today (ADR-0006), the total is a **guess** until built.

**What scene documents need** (all optional, so old documents keep their hash): a temperature block on objects,
ground and layers (A); a `thermal` block on materials with conductivity, volumetric heat capacity, thickness and
back condition, solar absorptance being integrated from the reflectance (B); a weather block with air
temperature, humidity, wind and cloud by the hour (B).

**Limits and typical errors.** No lateral conduction, evaporation or moisture. Leaves are given air temperature
plus an offset. Engines and heated buildings are level A inputs. All figures here are **summaries**. Pavement, 1-D
model against MnROAD: 1–2 °C mean error, worse in winter (Herb, Marasteanu and Stefan 2006). Urban walls, TUF-3D:
4.0 °C RMSE of the average (a US DOT report, on Krayenhoff and Voogt 2007, *Boundary-Layer Meteorol.* 123,
433–461). Satellite products at ground stations: Landsat 1.8–2.3 K, ECOSTRESS about 3.1 K RMSE. So level B aims at
2–4 K absolute: realistic contrast, not prediction.

## 3. Emissivity

Kirchhoff's law needs **directional-hemispherical** reflectance; biconical spectra give the shape but not the
level. An error of 0.01 in emissivity is 0.25 K at 4 µm, 0.62 K at 10 µm and 0.74 K at 12 µm (**measured**,
reflected sky ignored).

**Coverage in the local release 0.3.0** (**measured**; finite values, no gap above 100 nm):

- ECOSTRESS: 1 894 of 3 451 cover 3–14 µm; 1 446 are directional-hemispherical and usable, 279 are biconical and
  169 unknown.
- USGS splib07: 602 of 2 457, all but one biconical (the other a transmittance): none usable.
- SLUM (London): 74 emissivity spectra for 8–14 µm only: tiles, brick, asphalt, PVC, concrete, 8 metals.
- DLR, EcoSIS, GHISA and MADLib: none.

| ECOSTRESS class | mineral | vegetation | rock | meteorite | npv | soil | man-made | lunar | snow/ice | water |
|---|---|---|---|---|---|---|---|---|---|---|
| Covering 3–14 µm | 773 | 490 | 385 | 59 | 59 | 52 | 50 | 17 | 5 | 4 |
| Of these directional-hemispherical | 424 | 487 | 349 | 0 | 58 | 52 | 50 | 17 | 5 | 4 |

Only 390 records cover 0.4–14 µm in one piece (295 of them rock).

**Missing:** coloured and white paint (the 16 paints are nearly all black), car paint, aluminium, steel and zinc
over the full range, plastics, coated glass (one window glass is there), canopies, and leaf transmittance paired
with leaf reflectance. SLUM fills part of this in the LWIR.

Decisions:

- Reflectance stays the only stored quantity. Emissivity spectra are converted on reading, `ρ = 1 − ε`, through
  `Spectrum.complement` (`core/spectrum.py:234`), and only for opaque samples.
- A material may **join two records**, one below and one above a wavelength it names. Both sources are reported.
  They are different samples, and the run says so.
- Biconical spectra are refused above 2.6 µm unless the user scales them to a known value.
- Window glass is opaque in the LWIR: a measured spectrum, not today's pane model, whose glass formula ends at
  4.6 µm (`render/fresnel.py`).
- Missing metals come from optical constants and the existing metal model, after a licence check.

## 4. Atmosphere

### 4.1 Gas table

Format version 1 already holds pressure, temperature and water axes, arbitrary cell edges and a flag for how
water lines were cut. **No format change is needed.** A second file covers the thermal range:

| Item | Decision |
|---|---|
| Lines | HITRAN 689–3930 cm⁻¹ (3–14 µm is 714–3333, plus 25 cm⁻¹ of wings, plus the gap to today's 2.6 µm): H₂O, CO₂, O₃, CH₄, N₂O, CO. Not in `data/hitran`, which starts near 3930 cm⁻¹: a **new download to approve** |
| Water continuum | MT_CKD, 0–20 000 cm⁻¹, matching lines cut at 25 cm⁻¹ less their pedestal. Read from the user's copy when the table is built, folded into the water cross-section |
| Other | Ozone lines at 9.6 µm (its amount is already an input). Known gap: CO₂ line mixing, near 4.2 µm and beyond 13 µm (**memory**). N₂ collision-induced absorption near 4.3 µm must be added; `GASES` has no N₂ (`gas/profiles.py:34`) |
| Cells | 0.5 cm⁻¹ for 7.5–14 µm (5 nm at 10 µm, for 17 nm bands such as HyTES); 2 cm⁻¹ for 3–7.5 µm. About 2 200 cells, as today |
| Weights | Planck radiance at 290 K instead of the sun |
| Line spacing | 0.0005 cm⁻¹ below 1333 cm⁻¹, 0.001 above; today 0.01. The Doppler half-width of CO₂ at 220 K is only 0.0006 cm⁻¹ at 714 cm⁻¹. About 3.3 M samples against 2.1 M |
| Size, build | 20–45 MB (18.8 MB today); about an hour on two processes. Both **guesses** |

**Continuum licence.** MT_CKD_H2O is offered "for scientific and research purposes only", and AER must agree in
writing before it goes into commercial software or data. So it is never bundled, and a table built with it is
not published. Whether simulated images made with it may be used commercially is a question for the owner. A
possible free substitute is the window formula of Roberts, Selby and Biberman 1976 (*Appl. Opt.* 15, 2085),
older and limited to 8–12 µm; its coefficients were not checked.

### 4.2 Emission and layers

Step one is the integral over layers without scattering, with Planck radiance linear in optical depth inside a
layer. It is closed form, about 50 lines, and later the oracle for step two. It gives path emission and
transmittance to the sensor's height on ADR-0005's view lattice (no azimuth dependence, so one dimension less),
and downwelling radiance by zenith angle.

The temperature profile becomes an input: when this was written it was the US Standard profile with 288.15 K at the
surface (since WP-1.4m the gases take the temperatures of the document's `profile`; the surface temperature still
cannot be set). First version: six standard profiles, plus an air temperature at the surface that fades into the
profile over the lowest 2 km. The layers stay but the lowest 2 km need finer ones; the package measures how many
keep the error below 0.05 K.

### 4.3 Downwelling as sky shapes

Thermal sky radiance depends on zenith only and brightens towards the horizon. **Measured**, over 180 cases with
optical depths 0.01–8: an isotropic shape plus three more leaves 1.0 % rms error, plus two 4.3 %. Decision:
**four thermal sky channels**. Behind a surface of reflectance 0.1 that is about 0.1 % of the radiance, below
0.1 K. Clouds are a uniform cover at a given temperature, later.

### 4.4 Scattering

Aerosol is thin here (Ångström exponent 1.4): an optical depth of 0.5 at 550 nm is 0.035 at 3.7 µm and 0.009 at
10 µm. Rayleigh scattering is negligible. **Measured** with the solver on one layer 17 K colder than the ground,
optical depth 0.5 at 550 nm:
Taking extinction as absorption errs by −0.29 K at nadir and −0.46 K at 60° (4 µm), −0.08 K at 10 µm. Dropping
the scattering part errs by +0.06 and +0.24 K at 4 µm, +0.04 and +0.17 K at 10 µm.

Decision: the first solver drops the scattering part. PythonicDISORT, already a dependency, takes a polynomial
source per layer. **Measured:** it reproduces the closed form for one and two layers to 1e-6. It is used later
for haze, dust and scattered sunlight in the MWIR. Dust and cloud have larger particles, so the exponent above
does not hold for them.

**Sun beyond 2.6 µm.** The local TSIS-1 file ends at 2730 nm. The extended reference spectrum reaches 200 µm (Coddington et al. 2023,
*Earth and Space Science* 10, e2022EA002637; **summary**). Until it is approved, a black-body sun with a warning
serves the MWIR.

## 5. Instrument

- **Units.** Radiance stays W m⁻² sr⁻¹ nm⁻¹ in every product; brightness temperature in K is an extra layer: the
  temperature at which a black body gives the same **band-averaged** radiance, by a table per band. Inverting
  Planck at the band centre is not accepted.
- **NEdT.** Reported per band at a stated temperature (300 K): noise in electrons divided by `dN/dT`. A sensor
  may give NEdT instead of noise figures; it is then turned into read noise. Example: 0.05 K at 10.9 µm and 300
  K is 7.1e-6 W m⁻² sr⁻¹ nm⁻¹ (**measured**).
- **Warm optics.** Emission `(1 − τ) B(T_optics)` adds electrons and their shot noise to every pixel. Optics
  with 10 % loss at 290 K add 9.5 % of a 300 K scene's signal at 10.9 µm (**measured**).
- **Saturation.** From the full well, background included; the run reports each band's saturation temperature.
- **Calibration.** Two black bodies at given temperatures yield gain and offset; the errors of their temperature
  and emissivity are optional inputs. Default: perfect calibration, noise only.

## 6. Validation

| Case | Expected | Tolerance |
|---|---|---|
| Black body; isothermal closed cavity, every material type | `B(T)` in every sample | Node error, 15 mK; zero variance |
| Grey body under a uniform sky | `εB(T) + ρB(T_sky)` | Node error |
| Two large parallel plates | `L_1 = (ε_1 B_1 + ρ_1 ε_2 B_2) / (1 − ρ_1 ρ_2)` | z-score below 5 |
| Diffuse sphere with a hole, opening share `f` | `εB / (1 − ρ(1 − f))`, black surroundings at 0 K | z-score below 5 |
| Absorbing layer, constant source (`T B_s + (1 − T) B_a`) and linear source | Closed form, and PythonicDISORT | 1e-6 relative |
| Concrete half-space, step and sine heating | Textbook solution | 0.05 K |

Published cases to look up (only titles seen): cavities, Hanssen and Prokhorov 2004; V-grooves, Mulford et al.

**Data worth asking the owner for** (nothing was downloaded; no sizes were found):

| Data | Use | Licence as read |
|---|---|---|
| HyTES L1 radiance, ORNL DAAC 10.3334/ORNLDAAC/2462, 256 bands 7.5–12 µm | Airborne hyperspectral radiance; L2 for temperature and emissivity | Open, no restriction stated; login needed |
| ECOSTRESS and Landsat 8/9 TIRS over water and desert | Satellite scale | US government data, terms not read |
| SURFRAD | Upwelling and downwelling longwave, air temperature: levels A and B | NOAA fair-use policy, not read |

First real comparison: a lake at night, where temperature and emissivity are known best.

## 7. Labels and products

| Layer | Definition |
|---|---|
| `surface_temperature_k` | Mean over the pixel of the first hit's temperature. **Not** what a perfect retrieval returns |
| `radiometric_temperature_k`, per band | Temperature from the pixel's own emission, weighted by emissivity |
| `emissivity`, per band | One minus the surface's albedo towards the viewer, as the model has it |
| `sunlit_fraction` | Share of the pixel with the sun visible |
| `path_emission`, `upward_transmittance`, `downwelling` | Per band; what a retrieval has to estimate |

Both temperatures are given because in a mixed pixel they can differ by 1–2 K (section 1.3). Brightness temperature
at the sensor is a product, not truth. The existing `TRUTH` layer kind and unit "K" suffice (`io/product.py`).

## 8. Interfaces: what to change now

### 8.1 Change now

First row done as WP-6.0b: a band whose response (down to 2⁻⁹) or a grid that ends beyond 2600 nm is refused when
documents are checked and again at the start. The other two are in `docs/development/WORK_PACKAGES.md`.

| Where | Change | Why | Cost |
|---|---|---|---|
| `services/atmosphere.py:519` (the `NoAtmosphere` branch) | Refuse grids beyond 2600 nm with `none` as well, saying that emission is not simulated. The other branch refuses already (`:308`) | **A wrong image without a word.** Verified: a 10.9 µm band, `atmosphere: none`, synthetic sun runs to the end; radiance at most 5.7e-6, where a 300 K surface emits 9.6e-3. No warning mentions emission. With the TSIS file present the run is refused, but only because the sun's spectrum ends at 2730 nm | An hour, one test |
| WP-1.16d1 and d3 briefs (Rust loop) | Keep in the interface: records with **signed** weights, any number of channels, more than one record store per trace, and point and lit flag available at every vertex | All exist in Python today (`histories.py:78-97`, `tracer.py:604`). Cheap to keep, costly to add to a finished port | Two sentences in the brief |
| WP-1.17 brief (assembly by tiles) | The first pass returns a named set of means, not a fixed array of ten channels | Emission adds one mean, thermal sky four | One sentence |

### 8.2 Can wait

Each of these blocks thermal, but its change is additive or local, and doing it now buys nothing.

| Where | Assumption | Later change |
|---|---|---|
| `services/atmosphere.py:243`; `atmosphere/model.py:330, 396`; `scene/spec/models.py:219` | Sun above the horizon (also the dataset factory: `factory/draws.py:178`) | Night: no solar tables. A refusal today, not a wrong result |
| `services/run/colour.py:42`; `pipeline.py:843, 953` | Division by the sun's irradiance for `toa_reflectance` and the quick look | Refuse that output at night; quick look from brightness temperature |
| `services/run/renderer.py:85` | A render request always has a sun and sky shapes | Make them optional |
| `atmosphere/model.py:193, 904` | Optical state and solar tables only | Thermal state and tables beside them |
| `analytic.py:98`; `discrete_ordinates.py:518`; `points.py:43`; `gas_build/__main__.py:36`; `gas_build/reduce.py:43, 63` | 250–2600 nm, 0.01 cm⁻¹ | New limits with the new table |
| `gas_tables.py:50, 52`; `gas/profiles.py:34` | Overhang in nm; no N₂; one fixed temperature profile | Overhang in cells; WP-6.8, 6.9 |
| `services/specs/crosscheck.py:110, 159` | Derived grid step at most 1 nm: 6 000 points for 8–14 µm. Slow, not wrong | Step from the band width and the table's cells |
| `scene/spec/models.py:412, 657, 951` | No temperature, no thermal properties | Optional fields through `Added`; old hashes stay |
| `materials/processing.py:142` | Coverage judged over 400–2500 nm: a 0.4–14 µm pack would accept spectra without thermal data | Judge each range asked for. Thermal-only packs are right already |
| `instrument/params.py`, `radiance.py` | No background from optics; one detector for all bands | Added electrons per band; detector groups |

No change needed: grids and sensor bands reach 100 000 nm; `EMISSIVITY` and "K" exist; transfer may stay
non-negative (`render/transfer.py:37`) and spectra within 0–1 (`render/materials.py:81`), as emission has its own
cube and table.

## 9. Packages

| Package (one developer each) | Testable outcome | Needs | Tier (`docs/development/ORCHESTRATION.md`) |
|---|---|---|---|
| WP-6.0b Refuse, done | Section 8.1, first row: that run is refused when checked and at the start, with the reason | – | A |
| WP-6.1 Temperature arithmetic | Inverse Planck and band brightness temperature; round trip below 1 mK for 180–1500 K, 3–14 µm | – | A |
| WP-6.2 Emission histories | Node ladder, second store, one temperature per object, in Python. Isothermal cavity black with zero variance for every material type; solar results unchanged to the byte | 6.1 | A |
| WP-6.3 Emission without air | Assembly with a uniform sky temperature; grey body, two plates, sphere with a hole | 6.2 | A |
| WP-6.4 Documents and night | Temperature fields, night runs, clear refusals, old hashes unchanged | 6.2 | B |
| WP-6.5 First thermal image | `orss run` makes an LWIR image without air, by night too, with temperature and emissivity truth | 6.3, 6.4 | A |
| WP-6.6 Sunlit and shaded | Two temperatures per object; share of the pixel equals the analytic shadow of a box | 6.5 | A |
| WP-6.7 Thermal materials | Joined spectra, emissivity read as reflectance, coverage per range, a small thermal pack | – | A |
| WP-6.8 Thermal gas table | Lines, continuum from the user's copy, N₂, ozone; transmittance against a direct line-by-line sum below 0.5 % per 5 nm | Download, licence | A |
| WP-6.9 Emission of the air | Layer integral, temperature profiles, downwelling and four sky shapes; closed forms | 6.8 | A |
| WP-6.10 Thermal assembly with air | Two-way products, adjacency; black ground and air at one temperature give `B(T)` in every band; closed form for a grey ground | 6.5, 6.9 | A |
| WP-6.11 Thermal instrument | NEdT in equals NEdT measured in a uniform image; warm optics, saturation, two-point calibration, brightness temperature layer | 6.1, 6.5 | A |
| WP-6.12 MWIR by day | Sun beyond 2.6 µm added to emission; the ratios of section 1.1 | 6.10, sun file | A |
| WP-6.13 Scattering | PythonicDISORT with thermal source; equals 6.9 without aerosol | 6.10 | A |
| WP-6.14 Heat balance, one column | Conduction, sun, sky, wind for a thermal class; textbook cases, then a measured day | 6.7 | A |
| WP-6.15 Exposure from the renderer | Past sun and sky view at each vertex; a moved shadow leaves the expected trace | 6.6, 6.14 | A |
| WP-6.16 Real scenes | A lake at night, a desert site, one HyTES line; error budget written down | 6.10, 6.11, data | A |
| WP-6.17 Rust loop | Emission records as in Python, to the bit | 6.6, 1.16d3 | A |

Order: 6.1 to 6.6 first, which need no download and give a useful picture for close range and clear,
dry air. 6.7 and 6.8 can run beside them. Heat balance comes after the radiation chain is validated, because its
errors (2–4 K) would hide all others.

## Rejected

Symbols per temperature class only (cannot follow continuous temperatures); a Taylor series around a mean
temperature (poor at 4 µm for contrasts of tens of kelvin, useless for engines); emissivity symbols with the direct
sum (one more spectrum per hit, black only on average for glossy materials); a separate thermal renderer (two codes
to validate, and MWIR by day needs both parts).

## Questions for the owner

They wait until thermal work starts.

1. May the HITRAN lines 689–3930 cm⁻¹ and the N₂ data be downloaded?
2. **Shapes the atmosphere work (WP-6.8 to 6.10):** MT_CKD is for research use only: accept it as a user-supplied file? Is commercial use of images planned?
3. May the extended TSIS-1 solar spectrum be downloaded?
4. Which validation data first? The proposal is SURFRAD and one night Landsat scene of a lake.
5. Paints, metals and plastics: buy or measure spectra, or accept optical constants and generic values?

## Sources read

- MT_CKD: <https://hitran.org/mtckd>; licence <https://github.com/AER-RC/MT_CKD_H2O/blob/master/LICENSE.md>; to
  cite: Mlawer et al. 2023, *JQSRT* 306, 108645.
- HyTES: NASA Earthdata page of doi:10.3334/ORNLDAAC/2462.
- Local: OpenSpecLib release v0.3.0; installed source of PythonicDISORT 2.0.3.
- Citation only: Salisbury, Wald and D'Aria 1994, *J. Geophys. Res.* 99, 11897–11911 (Kirchhoff's law in practice).
