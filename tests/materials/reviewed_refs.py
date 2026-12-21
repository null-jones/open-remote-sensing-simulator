# ruff: noqa: E501
"""The four ``LicenseRef-`` definitions that the default licence policy pins, as they are in
the OpenSpecLib v0.3.0 release (``usgs_splib07``, ``ghisa``, ``ecosis`` and ``ecostress`` footers).

These are the test oracle for the policy's hashes: ``test_licence.py`` checks that each
definition below hashes to the policy's pin, and (with ``ORSS_OPENSPECLIB_DIR`` set) that it is
what the release's files contain. Each is a few sentences of licence description quoted
from the footers, kept so tests can build files that carry the reviewed definition.
"""

from __future__ import annotations

from typing import Final

REVIEWED_RELEASE: Final = "v0.3.0"

REVIEWED_DEFINITIONS: Final[dict[str, dict[str, str]]] = {
    "LicenseRef-USGS-PublicDomain": {
        "name": "U.S. Government work, public domain",
        "text": "A work of the United States Government, not subject to copyright protection in the United States. The USGS metadata (useconst) asks users who modify the data to describe their modifications, and appreciates acknowledgment of the U.S. Geological Survey.",
        "url": "https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits",
    },
    "LicenseRef-NASA-EOSDIS-Open": {
        "name": "NASA EOSDIS data: openly shared, without restriction",
        "text": "This dataset is openly shared, without restriction, in accordance with the EOSDIS Data Use and Citation Guidance. (Statement on each GHISA product page at NASA Earthdata / LP DAAC.) Cite the product's DOI.",
        "url": "https://www.earthdata.nasa.gov/engage/open-data-services-software-policies/data-use-guidance",
    },
    "LicenseRef-EcoSIS-CC-BY": {
        "name": "Creative Commons Attribution (version not stated)",
        "text": "EcoSIS licence label 'Creative Commons Attribution'; no version is given.",
    },
    "LicenseRef-ECOSTRESS-Terms": {
        "name": "ECOSTRESS Spectral Library terms of use (NASA JPL)",
        "text": "Distributed free of charge by NASA's Jet Propulsion Laboratory. No standard licence is attached; the provider's terms at https://speclib.jpl.nasa.gov apply. Cite Meerdink et al. (2019), doi:10.1016/j.rse.2019.05.015.",
        "url": "https://speclib.jpl.nasa.gov",
    },
}
