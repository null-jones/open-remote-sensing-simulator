"""Brute-force oracles for the analytic backend's albedo and diffuse transmittance.

Independent of the implementation: they integrate the phase function itself with
``scipy.integrate.quad``. Used by ``test_analytic_fixes.py`` (slow cases, directly) and by
``make_references.py``, which stores the values of the cases that stay in the default run.
No dependency on ``orss``.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Callable

from scipy.integrate import IntegrationWarning, quad


def p_hg(cos_theta: float, g: float) -> float:
    return (1.0 - g * g) / (1.0 + g * g - 2.0 * g * cos_theta) ** 1.5


def p_rayleigh(cos_theta: float) -> float:
    return 0.76 + 0.72 * cos_theta * cos_theta  # depolarisation: chi_2 = 0.096


def _quad(f: Callable[[float], float], a: float, b: float, epsrel: float) -> float:
    """``scipy.integrate.quad`` without the IntegrationWarning (the oracles are validated by
    comparison with each other and with closed forms, not by that warning)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        value, _ = quad(f, a, b, epsabs=0.0, epsrel=epsrel, limit=300)
    return float(value)


def _azimuth_mean(
    cos_axis: float, sin_product: float, phase: Callable[[float], float], epsrel: float
) -> float:
    """``(1 / pi) integral_0^pi phase(cos_axis + sin_product cos(phi)) dphi``: the azimuthal
    mean of a phase function, by quadrature of the phase function itself."""
    return _quad(
        lambda phi: phase(cos_axis + sin_product * math.cos(phi)), 0.0, math.pi, epsrel
    ) / (math.pi)


def _phase(kind: str, g: float) -> Callable[[float], float]:
    return p_rayleigh if kind == "rayleigh" else (lambda c: p_hg(c, g))


def _panels(extra: float) -> list[float]:
    return sorted({0.0, 1e-6, 1e-4, 1e-2, 0.1, 0.5, 1.0, extra})


def brute_force_albedo(tau: float, g: float, kind: str, epsrel: float = 2e-8) -> float:
    """Spherical albedo for ``omega = 1`` and a single phase function, straight from the
    definition: the integral over the two cosines and the azimuth of the phase function
    ``P(cos Theta)`` with ``cos Theta = -mu_u mu_d + sin sin cos(phi)``, times
    ``mu_u mu_d / (mu_u + mu_d) [1 - exp(-tau (1/mu_u + 1/mu_d))]``."""
    phase = _phase(kind, g)

    def inner(mu_u: float) -> float:
        def integrand(mu_d: float) -> float:
            sin_u = math.sqrt(max(1.0 - mu_u * mu_u, 0.0))
            sin_d = math.sqrt(max(1.0 - mu_d * mu_d, 0.0))
            mean = _azimuth_mean(-mu_u * mu_d, sin_u * sin_d, phase, epsrel)
            geometric = mu_u * mu_d / (mu_u + mu_d)
            return mean * geometric * -math.expm1(-tau * (1.0 / mu_u + 1.0 / mu_d))

        edges = _panels(mu_u)  # the backscatter peak of the azimuth mean is at mu_d = mu_u
        return sum(_quad(integrand, a, b, epsrel) for a, b in itertools.pairwise(edges))

    edges = _panels(1.0)
    return sum(_quad(inner, a, b, epsrel) for a, b in itertools.pairwise(edges))


def brute_force_diffuse(
    tau: float, zenith_deg: float, g: float, kind: str, epsrel: float = 1e-10
) -> float:
    """``E_diff / E0`` for ``omega = 1`` and a single phase function: the hemisphere integral of
    ``mu_d`` times the single-scattered downward radiance, with the azimuth integral done on the
    phase function and the kernel written out from the integral over optical depth."""
    mu0 = math.cos(math.radians(zenith_deg))
    sin0 = math.sin(math.radians(zenith_deg))
    phase = _phase(kind, g)

    def integrand(mu_d: float) -> float:
        sin_d = math.sqrt(max(1.0 - mu_d * mu_d, 0.0))
        mean = _azimuth_mean(mu0 * mu_d, sin0 * sin_d, phase, epsrel)
        # K = int_0^tau dtau' exp(-tau'/mu0) exp(-(tau - tau')/mu_d) / mu_d * mu_d ... written
        # as the closed form of that integral; the exponent difference is handled with expm1.
        x = tau * (1.0 / mu_d - 1.0 / mu0)
        kernel = math.exp(-tau / mu0) * (tau / mu_d) * (1.0 if x == 0.0 else -math.expm1(-x) / x)
        return mu_d * mean * kernel

    edges = _panels(mu0)
    total = sum(_quad(integrand, a, b, epsrel) for a, b in itertools.pairwise(edges))
    return 0.5 * total


def brute_force_upward_transmittance(
    tau_r: float, tau_a: float, omega_a: float, g: float, view_zenith_deg: float
) -> float:
    """``t_d`` from its definition (ADR-0001 Amendment 1), with no use of reciprocity.

    A unit radiance leaves the surface in every upward direction ``u``. At optical depth
    ``tau'`` below the top it has fallen to ``exp(-(tau - tau') / mu_u)``. The source function
    in the view direction ``v`` is ``(1 / 4 pi) integral dOmega_u omega P(u . v) L_up``, and the
    radiance at the top is ``integral_0^tau dtau' / mu exp(-tau' / mu) J(tau')``. The integrals
    over ``tau'`` (innermost), the azimuth and ``mu_u`` are all by ``quad``.
    """
    tau = tau_r + tau_a
    mu = math.cos(math.radians(view_zenith_deg))
    sin_v = math.sin(math.radians(view_zenith_deg))

    def omega_p(c: float) -> float:
        return (tau_r * p_rayleigh(c) + omega_a * tau_a * p_hg(c, g)) / tau

    def over_depth(mu_u: float) -> float:
        return _quad(lambda t: math.exp(-t / mu) * math.exp(-(tau - t) / mu_u), 0.0, tau, 1e-12)

    def over_mu(mu_u: float) -> float:
        sin_u = math.sqrt(max(1.0 - mu_u * mu_u, 0.0))
        mean = _azimuth_mean(mu * mu_u, sin_v * sin_u, omega_p, 1e-10)
        return mean * over_depth(mu_u)

    edges = _panels(mu)
    integral = sum(_quad(over_mu, a, b, 1e-9) for a, b in itertools.pairwise(edges))
    # (1 / 4 pi) * 2 pi (the full azimuth, of which `mean` is the mean) / mu
    return integral / (2.0 * mu)


def brute_force_ediff_from_layer(
    tau_r: float, tau_a: float, omega_a: float, g: float, zenith_deg: float
) -> float:
    """``E_diff / E0`` of a mixed layer: the Rayleigh and aerosol parts add (the integrals are
    linear in ``omega P``)."""
    tau = tau_r + tau_a
    rayleigh = brute_force_diffuse(tau, zenith_deg, 0.0, "rayleigh") if tau_r > 0.0 else 0.0
    aerosol = brute_force_diffuse(tau, zenith_deg, g, "hg") if tau_a > 0.0 else 0.0
    return (tau_r * rayleigh + omega_a * tau_a * aerosol) / tau
