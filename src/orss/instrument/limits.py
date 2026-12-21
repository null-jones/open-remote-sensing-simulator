"""Limits shared by the instrument modules (no numerical imports)."""

from __future__ import annotations

__all__ = [
    "DEFAULT_MAX_OUTPUT_BYTES",
    "MAX_DRNU_RELATIVE_STD",
    "MAX_POISSON_MEAN",
    "MAX_PRNU_RELATIVE_STD",
]

#: Largest accepted PRNU relative standard deviation. A Gaussian gain ``1 + s z`` becomes
#: negative at ``z < -1/s``; at s = 0.1 that is a 10-sigma event (probability 7.6e-24), so no
#: truncation is needed and the mean and standard deviation stay exactly as requested.
MAX_PRNU_RELATIVE_STD = 0.1

#: Largest accepted dark-current non-uniformity relative standard deviation. The factor is
#: log-normal (never negative) with mean 1; s = 2 is a heavy tail (sigma_ln = 1.27, 99.9th
#: percentile factor about 7.6) that covers hot-pixel-rich arrays.
MAX_DRNU_RELATIVE_STD = 2.0

#: ``Generator.poisson`` raises above this mean (numpy: ``lam`` must be below
#: 9.223372036854775e18, the int64 range); the instrument model refuses larger means with a
#: message that names the cause.
MAX_POISSON_MEAN = 9.0e18

#: Default limit, in bytes, on the output one instrument call may allocate (a digital-number
#: cube plus its validity mask, or a fixed-pattern map): 8 GiB, the same as
#: :meth:`orss.core.BandSet.apply`. Process larger scenes in row blocks, or raise the limit.
DEFAULT_MAX_OUTPUT_BYTES = 8 * 2**30
