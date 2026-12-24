# Water constituent data

`phytoplankton_absorption.csv`: chlorophyll-specific absorption of algae (mean and standard
deviation between cultures) and of one cyanobacterium, m^2 mg^-1, 400 to 800 nm.

Derived from: L. A. Clementson and B. Wojtasiewicz, "Dataset on the in vivo absorption
characteristics and pigment composition of various phytoplankton species", Data in Brief 25,
104020 (2019), doi:10.1016/j.dib.2019.104020, table mmc1. Licence: CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/.

Changes by ORSS: each culture's absorption divided by its chlorophyll-a, resampled to 2 nm,
averaged by algal class and then between classes, negative noise set to 0; the red alga and one
culture with negative absorption left out. Rebuild with `scripts/water_tables.py`, whose
docstring says the method.
