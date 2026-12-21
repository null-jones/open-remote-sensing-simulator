"""Limits shared by the instrument modules (no numerical imports)."""

from __future__ import annotations

__all__ = ["MAX_DRNU_RELATIVE_STD", "MAX_PRNU_RELATIVE_STD"]

#: Largest accepted PRNU relative standard deviation. A Gaussian gain ``1 + s z`` becomes
#: negative at ``z < -1/s``; at s = 0.1 that is a 10-sigma event (probability 7.6e-24), so no
#: truncation is needed and the mean and standard deviation stay exactly as requested.
MAX_PRNU_RELATIVE_STD = 0.1

#: Largest accepted dark-current non-uniformity relative standard deviation. The factor is
#: log-normal (never negative) with mean 1; s = 2 is a heavy tail (sigma_ln = 1.27, 99.9th
#: percentile factor about 7.6) that covers hot-pixel-rich arrays.
MAX_DRNU_RELATIVE_STD = 2.0
