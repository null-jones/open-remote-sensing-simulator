# What these files hold and whom to credit

- `gobabeb_crop.json`, `gobabeb_scene.json`: contains modified Copernicus Sentinel data 2022.
- `utrecht_scene.json`: contains modified Copernicus Sentinel data 2025 (angles and responses from the product's metadata; no pixel of the picture).
- `crops.json`: the SHA-256 of each window. The two Utrecht windows are sealed and not committed; `fetch.py` cuts them again.
- The HYPERNETS mast data (De Vis, P., Bialek, A., Sinclair, M. (2023), Zenodo, <https://doi.org/10.5281/zenodo.8039303>) are **not** in this folder. The record says CC BY 4.0, the files' own `licence` attribute says CC BY-NC-ND; the stricter one counts here, so the values derived from them are not committed (owner's decision, 2026-12-24). `prepare.py` makes them in `data/sentinel2/derived`, checksum in `crops.json`.
- `air.json`: AERONET version 3, Gobabeb 2022-06-08 (level 2.0) and Cabauw 2025-06-12 (level 1.5, may change). We thank the principal investigators, Stuart Piketh and Gillian Maggs-Kölling (Gobabeb) and J.C. (Johan) Esveld (Cabauw), and their staff for establishing and maintaining the sites. They have not checked or endorsed this use.
- `grass.json`: USGS Spectral Library Version 7, record "Lawn Grass GDS91_green" (public domain; Kokaly et al. 2017, doi:10.3133/ds1035), through OpenSpecLib v0.3.0.
- `dark_water_predicted.json`: ORSS's prediction for the dark water.
- `desert_results.json`: verdicts of the comparison with Sentinel-2B, and the mean and range of the difference in whole percent. No reflectance: from a simulated value, even the one without gases, the public atmosphere model gives the mast's value back to within about 0.2 %, so none is committed.
- `dark_water_results.json`: contains modified Copernicus Sentinel data 2025 (statistics of the lake's window only, made after the prediction's commit that it names). The water outline is © OpenStreetMap contributors (ODbL) and is not committed.
