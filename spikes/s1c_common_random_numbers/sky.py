"""Spectral sky models, closed-form irradiance oracles and Mitsuba sky mechanisms (spike S1b).

Conventions: world frame z-up, the sky occupies the upper hemisphere. A direction
*towards* the sky is written omega = (sin(theta) cos(phi), sin(theta) sin(phi), cos(theta)),
with mu = cos(theta) the cosine of the zenith angle. Wavelengths in nm, spectral radiance
in W m^-2 sr^-1 nm^-1, spectral irradiance in W m^-2 nm^-1.

Analytic test skies (all piecewise linear in wavelength between table knots):

    L(theta, lambda) = L0(lambda) * (1 + a(lambda) * cos(theta))          (A2)

Horizontal, unoccluded plate:  E(lambda) = 2 pi L0 * integral_0^1 (1 + a mu) mu d mu
                                         = pi L0 (1 + 2 a / 3).
Plate at the bottom of a black well that only lets through the cone theta < alpha
(mu0 = cos alpha):             E(lambda) = 2 pi L0 [ (1 - mu0^2) / 2 + a (1 - mu0^3) / 3 ].
Uniform sky (a = 0):           E = pi L0 (1 - mu0^2) = pi L0 sin^2(alpha).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from s1lib import TABLE_MAX_NM, TABLE_MIN_NM, TabulatedSpectrum, gaussian, regular_grid_nm

# ---------------------------------------------------------------------------
# Test sky spectra (pure functions; a reviewer can re-evaluate them by hand)
# ---------------------------------------------------------------------------


def sky_base_radiance_spectrum() -> TabulatedSpectrum:
    """L0(lambda) in W m^-2 sr^-1 nm^-1 on a 5 nm grid, 250-2650 nm (S1's table range, which covers every band's support).

    L0 = 0.08 * (450 / lambda)^3 + 0.004 - 0.003 G(1380, 30) - 0.0035 G(1870, 40)

    A Rayleigh-like lambda^-3 fall-off (0.08 at 450 nm, about 4e-4 at 2500 nm) plus a
    small flat floor and two synthetic absorption dips, so the sky is strongly blue
    and still non-zero in the SWIR. Not a physical sky; what matters is that it is
    known exactly and varies by more than an order of magnitude across bands.
    """
    wl = regular_grid_nm(TABLE_MIN_NM, TABLE_MAX_NM, 5.0)
    l0 = 0.08 * (450.0 / wl) ** 3 + 0.004 - 0.003 * gaussian(wl, 1380.0, 30.0) - 0.0035 * gaussian(wl, 1870.0, 40.0)
    return TabulatedSpectrum(wl, l0)


def sky_anisotropy_spectrum(kind: str) -> TabulatedSpectrum:
    """a(lambda), dimensionless, on a 5 nm grid, 250-2650 nm.

    ``separable``:      a = 1.5 at every wavelength (zenith 2.5x brighter than the horizon).
    ``non_separable``:  a = 2.0 - 2.6 * (lambda - 400) / 2100, i.e. +2.0 at 400 nm (zenith-bright)
                        to -0.6 at 2500 nm (horizon-bright), crossing 0 at about 1015 nm
                        (+2.19 at 250 nm and -0.79 at 2650 nm, the table ends).
    ``uniform``:        a = 0.
    1 + a mu stays >= 0.21 > 0 for every mu in [0, 1] over the table.
    """
    wl = regular_grid_nm(TABLE_MIN_NM, TABLE_MAX_NM, 5.0)
    if kind == "separable":
        a = np.full_like(wl, 1.5)
    elif kind == "non_separable":
        a = 2.0 - 2.6 * (wl - 400.0) / 2100.0
    elif kind == "uniform":
        a = np.zeros_like(wl)
    else:
        raise ValueError(f"unknown anisotropy kind {kind!r}; expected 'separable', 'non_separable' or 'uniform'")
    return TabulatedSpectrum(wl, a)


def horizontal_irradiance_factor(a: TabulatedSpectrum, cone_half_angle_deg: float = 90.0) -> TabulatedSpectrum:
    """F(lambda) such that E(lambda) = pi * L0(lambda) * F(lambda) for L = L0 (1 + a mu).

    F = 2 [ (1 - mu0^2) / 2 + a (1 - mu0^3) / 3 ],  mu0 = cos(cone half angle).
    Unoccluded (half angle 90 deg, mu0 = 0): F = 1 + 2 a / 3.
    F is affine in a, so it is piecewise linear on the same grid as a: the product
    R_j * rho * L0 * F is still a polynomial between knots and integrates exactly.
    """
    mu0 = math.cos(math.radians(cone_half_angle_deg))
    if cone_half_angle_deg >= 90.0:
        mu0 = 0.0
    f = 2.0 * ((1.0 - mu0**2) / 2.0 + a.values * (1.0 - mu0**3) / 3.0)
    return TabulatedSpectrum(a.wavelength_nm, f)


# ---------------------------------------------------------------------------
# Tabulated sky L(mu, phi, lambda)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TabulatedSky:
    """Sky radiance tabulated on (mu, phi, lambda) knots, trilinear interpolation.

    - ``mu_knots``: cos(zenith), strictly increasing from 0 (horizon) to 1 (zenith).
    - ``phi_knots_deg``: azimuth, regular, starting at 0, periodic (the last cell wraps to 0).
    - ``wavelength_nm``: regular grid; zero outside it (like Mitsuba's ``regular``).
    - ``radiance``: array (n_mu, n_phi, n_lambda) in W m^-2 sr^-1 nm^-1.
    Below the horizon (mu < 0) the sky radiance is zero.
    """

    mu_knots: np.ndarray
    phi_knots_deg: np.ndarray
    wavelength_nm: np.ndarray
    radiance: np.ndarray

    def __post_init__(self) -> None:
        if self.radiance.shape != (len(self.mu_knots), len(self.phi_knots_deg), len(self.wavelength_nm)):
            raise ValueError("radiance must have shape (n_mu, n_phi, n_lambda)")
        if self.mu_knots[0] != 0.0 or self.mu_knots[-1] != 1.0 or np.any(np.diff(self.mu_knots) <= 0):
            raise ValueError("mu_knots must increase strictly from 0 to 1")
        if np.any(self.radiance < 0) or not np.all(np.isfinite(self.radiance)):
            raise ValueError("sky radiance must be finite and non-negative")

    @staticmethod
    def from_separable_model(l0: TabulatedSpectrum, a: TabulatedSpectrum, n_mu: int = 2, n_phi: int = 1) -> TabulatedSky:
        """Tabulate L = L0 (1 + a mu). Linear in mu, so 2 mu knots already make it exact."""
        if not np.array_equal(l0.wavelength_nm, a.wavelength_nm):
            raise ValueError("L0 and a must share a grid")
        mu = np.linspace(0.0, 1.0, n_mu)
        phi = np.linspace(0.0, 360.0, n_phi, endpoint=False)
        rad = l0.values[None, None, :] * (1.0 + a.values[None, None, :] * mu[:, None, None])
        rad = np.broadcast_to(rad, (n_mu, n_phi, len(l0.wavelength_nm))).copy()
        return TabulatedSky(mu, phi, l0.wavelength_nm.copy(), rad)

    def evaluate(self, mu: np.ndarray, phi_deg: np.ndarray, wavelength_nm: np.ndarray) -> np.ndarray:
        """Reference float64 trilinear evaluation (broadcasting); 0 below the horizon / off-grid."""
        mu = np.asarray(mu, dtype=np.float64)
        phi = np.mod(np.asarray(phi_deg, dtype=np.float64), 360.0)
        wl = np.asarray(wavelength_nm, dtype=np.float64)
        mu, phi, wl = np.broadcast_arrays(mu, phi, wl)
        n_mu, n_phi, n_wl = self.radiance.shape
        i_mu = np.clip(np.searchsorted(self.mu_knots, mu, side="right") - 1, 0, n_mu - 2) if n_mu > 1 else np.zeros_like(mu, int)
        t_mu = (mu - self.mu_knots[i_mu]) / (self.mu_knots[i_mu + 1] - self.mu_knots[i_mu]) if n_mu > 1 else np.zeros_like(mu)
        dphi = 360.0 / n_phi
        x_phi = phi / dphi
        i_phi0 = np.floor(x_phi).astype(int) % n_phi
        t_phi = x_phi - np.floor(x_phi)
        i_phi1 = (i_phi0 + 1) % n_phi
        dwl = self.wavelength_nm[1] - self.wavelength_nm[0]
        x_wl = (wl - self.wavelength_nm[0]) / dwl
        i_wl = np.clip(np.floor(x_wl).astype(int), 0, n_wl - 2)
        t_wl = x_wl - i_wl
        out = np.zeros(mu.shape)
        for dm, wm in ((0, 1 - t_mu), (1, t_mu)):
            for ip, wp in ((i_phi0, 1 - t_phi), (i_phi1, t_phi)):
                for dl, wlw in ((0, 1 - t_wl), (1, t_wl)):
                    out += wm * wp * wlw * self.radiance[i_mu + dm, ip, i_wl + dl]
        valid = (mu >= 0) & (wl >= self.wavelength_nm[0]) & (wl <= self.wavelength_nm[-1])
        return np.where(valid, out, 0.0)

    def cell_sampling_weights(self) -> np.ndarray:
        """Weights for the piecewise-constant direction pdf: (n_mu-1) x n_phi cells.

        weight = (max over the cell's corners of the wavelength-summed radiance) * dmu * dphi,
        plus 1e-3 of the mean, so that the pdf is positive wherever L can be positive.
        """
        lum = self.radiance.sum(axis=2)  # (n_mu, n_phi)
        nxt = np.roll(lum, -1, axis=1)
        corner_max = np.maximum.reduce([lum[:-1], lum[1:], nxt[:-1], nxt[1:]])
        dmu = np.diff(self.mu_knots)[:, None]
        w = corner_max * dmu
        return (w + 1e-3 * w.mean()).ravel()


def alias_table(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Walker/Vose alias table for a discrete distribution proportional to ``weights``.

    Returns (prob float32, alias uint32, pmf float32). Sampling: i = floor(u n); keep i with
    probability prob[i], else take alias[i]. Exact in float64; prob is stored in float32.
    """
    w = np.asarray(weights, dtype=np.float64)
    if np.any(w < 0) or not np.all(np.isfinite(w)) or w.sum() <= 0:
        raise ValueError("weights must be finite, non-negative and not all zero")
    n = len(w)
    pmf = w / w.sum()
    scaled = pmf * n
    prob = np.ones(n)
    alias = np.arange(n)
    small = [i for i in range(n) if scaled[i] < 1.0]
    large = [i for i in range(n) if scaled[i] >= 1.0]
    while small and large:
        s_i, l_i = small.pop(), large.pop()
        prob[s_i] = scaled[s_i]
        alias[s_i] = l_i
        scaled[l_i] = scaled[l_i] + scaled[s_i] - 1.0
        (small if scaled[l_i] < 1.0 else large).append(l_i)
    return prob.astype(np.float32), alias.astype(np.uint32), pmf.astype(np.float32)


# ---------------------------------------------------------------------------
# Mechanism 4: Python-registered spectral sky emitter
# ---------------------------------------------------------------------------


def register_tabulated_sky_emitter(plugin_name: str = "orss_tabulated_sky", direction_sampler: str = "alias") -> None:
    """Register the plugin ``orss_tabulated_sky`` for the active variant.

    Must be called after ``mi.set_variant``. The emitter takes one string property,
    ``sky_key``, naming a :class:`TabulatedSky` previously put in a module-level registry
    by :func:`install_sky` (plugin properties cannot carry arbitrary Python objects).

    ``direction_sampler``: "alias" (default, O(1), loop-free) or "discrete_distribution"
    (``mi.DiscreteDistribution``, a binary search). The latter exists only to reproduce the
    Metal compile stall recorded by a0_probes.py.
    """
    if direction_sampler not in ("alias", "discrete_distribution"):
        raise ValueError("direction_sampler must be 'alias' or 'discrete_distribution'")
    import drjit as dr
    import mitsuba as mi

    is_jit = dr.is_jit_v(mi.Float)

    def to_storage(a: np.ndarray):
        # JIT: a device array addressed with dr.gather. Scalar: a plain Python list (fastest per-element access).
        return mi.Float(a.astype(np.float32)) if is_jit else [float(v) for v in a.astype(np.float32)]

    def gather(table, index, mask):
        if is_jit:
            return dr.gather(mi.Float, table, index, mask)
        return table[int(index)] if mask else 0.0

    def gather_u(table, index, mask):
        if is_jit:
            return dr.gather(mi.UInt32, table, index, mask)
        return table[int(index)] if mask else 0

    class TabulatedSkyEmitter(mi.Emitter):
        """Environment emitter for a tabulated L(mu, phi, lambda); see :class:`TabulatedSky`.

        Direction sampling: choose a (mu, phi) cell from a discrete distribution, then
        uniform mu and phi inside it. Since d omega = d mu d phi, the solid-angle pdf
        is p_cell / (dmu * dphi), exact and positive over the upper hemisphere.
        """

        def __init__(self, props: mi.Properties) -> None:
            super().__init__(props)
            sky: TabulatedSky = _SKY_REGISTRY[props["sky_key"]]
            self.m_flags = mi.EmitterFlags.Infinite
            n_mu, n_phi, n_wl = sky.radiance.shape
            self.n_mu, self.n_phi, self.n_wl = n_mu, n_phi, n_wl
            self.wl_min = float(sky.wavelength_nm[0])
            self.wl_max = float(sky.wavelength_nm[-1])
            self.dwl = float(sky.wavelength_nm[1] - sky.wavelength_nm[0])
            self.dphi_rad = 2.0 * math.pi / n_phi
            self.mu_knots_np = sky.mu_knots.astype(np.float64)
            self.uniform_mu = bool(np.allclose(np.diff(sky.mu_knots), sky.mu_knots[1] - sky.mu_knots[0]))
            if not self.uniform_mu:
                raise ValueError("this spike emitter supports uniformly spaced mu knots only")
            self.dmu = float(sky.mu_knots[1] - sky.mu_knots[0])
            self.table = to_storage(sky.radiance.ravel())
            weights = sky.cell_sampling_weights()
            prob, alias, pmf = alias_table(weights)
            self.n_cells = len(weights)
            self.distr = mi.DiscreteDistribution(weights.astype(np.float32)) if direction_sampler == "discrete_distribution" else None
            if is_jit:
                self.alias_prob, self.alias_idx, self.cell_pmf = mi.Float(prob), mi.UInt32(alias), mi.Float(pmf)
            else:
                self.alias_prob, self.alias_idx, self.cell_pmf = prob.tolist(), alias.tolist(), pmf.tolist()
            self.bsphere_center = mi.ScalarPoint3f(0.0, 0.0, 0.0)
            self.bsphere_radius = 1.0

        # -- helpers --------------------------------------------------------
        def _lookup(self, d, wavelengths, active):
            """Trilinear L(d, lambda) for the 4 hero wavelengths. Returns mi.UnpolarizedSpectrum."""
            mu = d.z
            phi = dr.atan2(d.y, d.x)
            phi = dr.select(phi < 0.0, phi + 2.0 * math.pi, phi)
            x_mu = dr.clip(mu / self.dmu, 0.0, float(self.n_mu - 1))
            i_mu = dr.minimum(mi.UInt32(dr.floor(x_mu)), self.n_mu - 2)
            t_mu = x_mu - mi.Float(i_mu)
            x_phi = phi / self.dphi_rad
            i_phi0 = mi.UInt32(dr.floor(x_phi)) % self.n_phi
            t_phi = x_phi - dr.floor(x_phi)
            i_phi1 = (i_phi0 + 1) % self.n_phi
            valid_dir = active & (mu > 0.0)
            result = mi.UnpolarizedSpectrum(0.0)
            for k in range(4):
                wl = wavelengths[k]
                x_wl = (wl - self.wl_min) / self.dwl
                i_wl = dr.minimum(mi.UInt32(dr.maximum(dr.floor(x_wl), 0.0)), self.n_wl - 2)
                t_wl = x_wl - mi.Float(i_wl)
                ok = valid_dir & (wl >= self.wl_min) & (wl <= self.wl_max)
                acc = mi.Float(0.0)
                for dm, wm in ((0, 1.0 - t_mu), (1, t_mu)):
                    for ip, wp in ((i_phi0, 1.0 - t_phi), (i_phi1, t_phi)):
                        base = ((i_mu + dm) * self.n_phi + ip) * self.n_wl + i_wl
                        v0 = gather(self.table, base, ok)
                        v1 = gather(self.table, base + 1, ok)
                        acc += wm * wp * ((1.0 - t_wl) * v0 + t_wl * v1)
                result[k] = dr.select(ok, acc, 0.0)
            return result

        def _pdf(self, d, active):
            mu = d.z
            phi = dr.atan2(d.y, d.x)
            phi = dr.select(phi < 0.0, phi + 2.0 * math.pi, phi)
            i_mu = dr.minimum(mi.UInt32(dr.clip(dr.floor(mu / self.dmu), 0.0, float(self.n_mu - 2))), self.n_mu - 2)
            i_phi = mi.UInt32(dr.floor(phi / self.dphi_rad)) % self.n_phi
            idx = i_mu * self.n_phi + i_phi
            pmf = gather(self.cell_pmf, idx, active & (mu > 0.0))
            return dr.select(active & (mu > 0.0), pmf / (self.dmu * self.dphi_rad), 0.0)

        # -- Emitter interface ----------------------------------------------
        def set_scene(self, scene):
            bbox = scene.bbox()
            if bbox.valid():
                bs = bbox.bounding_sphere()
                self.bsphere_center = mi.ScalarPoint3f(bs.center)
                self.bsphere_radius = max(float(bs.radius) * (1.0 + 1e-4), 1e-4)

        def eval(self, si, active=True):
            return self._lookup(-si.wi, si.wavelengths, active)

        def sample_direction(self, it, sample, active=True):
            # Walker alias method: O(1), no loop. A binary search (mi.DiscreteDistribution)
            # puts a symbolic loop inside the emitter's symbolic call, which the Metal
            # backend did not finish compiling in > 5 min (see a0_probes.py).
            if self.distr is not None:
                idx, u, _ = self.distr.sample_reuse_pmf(sample.x, active)
                return self._finish_sample(it, sample, idx, u, active)
            scaled = sample.x * self.n_cells
            i = dr.minimum(mi.UInt32(scaled), self.n_cells - 1)
            u0 = scaled - mi.Float(i)
            p_keep = gather(self.alias_prob, i, active)
            keep = u0 < p_keep
            idx = dr.select(keep, i, gather_u(self.alias_idx, i, active))
            u = dr.select(keep, u0 / dr.maximum(p_keep, 1e-30), (u0 - p_keep) / dr.maximum(1.0 - p_keep, 1e-30))
            u = dr.clip(u, 0.0, 0.99999994)
            return self._finish_sample(it, sample, idx, u, active)

        def _finish_sample(self, it, sample, idx, u, active):
            i_mu = idx // self.n_phi
            i_phi = idx - i_mu * self.n_phi
            mu = (mi.Float(i_mu) + u) * self.dmu
            phi = (mi.Float(i_phi) + sample.y) * self.dphi_rad
            sin_theta = dr.safe_sqrt(1.0 - mu * mu)
            d = mi.Vector3f(sin_theta * dr.cos(phi), sin_theta * dr.sin(phi), mu)
            radius = dr.maximum(self.bsphere_radius, dr.norm(it.p - mi.Point3f(self.bsphere_center)))
            dist = 2.0 * radius
            ds = mi.DirectionSample3f() if not is_jit else dr.zeros(mi.DirectionSample3f)
            ds.p = it.p + d * dist
            ds.n = -d
            ds.uv = sample
            ds.time = it.time
            ds.pdf = self._pdf(d, active)
            ds.delta = False
            ds.d = d
            ds.dist = dist
            ds.emitter = mi.EmitterPtr(self) if is_jit else self
            value = self._lookup(d, it.wavelengths, active)
            # scalar variants evaluate both select() branches eagerly: never divide by a zero pdf
            weight = value * dr.select(ds.pdf > 0.0, 1.0 / dr.maximum(ds.pdf, 1e-30), 0.0)
            return ds, weight

        def pdf_direction(self, it, ds, active=True):
            return self._pdf(ds.d, active)

        def eval_direction(self, it, ds, active=True):
            return self._lookup(ds.d, it.wavelengths, active)

        def sample_wavelengths(self, si, sample, active=True):
            raise NotImplementedError("camera-driven integrators only")

        def sample_ray(self, time, sample1, sample2, sample3, active=True):
            raise NotImplementedError("camera-driven integrators only")

        def sample_position(self, ref, ds, active=True):
            raise NotImplementedError

        def bbox(self):
            return mi.ScalarBoundingBox3f()

        def traverse(self, callback):
            pass

        def parameters_changed(self, keys):
            pass

        def to_string(self):
            return f"TabulatedSkyEmitter[n_mu={self.n_mu}, n_phi={self.n_phi}, n_wl={self.n_wl}]"

    mi.register_emitter(plugin_name, lambda props: TabulatedSkyEmitter(props))


_SKY_REGISTRY: dict[str, TabulatedSky] = {}


def install_sky(key: str, sky: TabulatedSky, plugin_name: str = "orss_tabulated_sky") -> dict:
    """Make ``sky`` available to the plugin and return the emitter dict for ``mi.load_dict``."""
    _SKY_REGISTRY[key] = sky
    return {"type": plugin_name, "sky_key": key}


# ---------------------------------------------------------------------------
# Mechanism 2: dome of flat mesh patches, each an `area` emitter with its own spectrum
# ---------------------------------------------------------------------------


def projected_solid_angle_polygon(vertices_m: np.ndarray, point_m: np.ndarray, normal: np.ndarray) -> float:
    """Projected solid angle  integral_polygon (n . omega) d omega  of a flat polygon above the
    tangent plane of ``point_m`` (Lambert's polygon formula, e.g. Arvo 1995, "Applications of
    irradiance tensors", eq. 7):

        PSA = 1/2 * | sum_i Theta_i (n . u_i) |,   a_i = unit(v_i - p),
        Theta_i = arccos(a_i . a_{i+1}),  u_i = unit(a_i x a_{i+1}).

    Valid when the whole polygon lies on the non-negative side of the plane through p with normal n.
    Units: sr.
    """
    a = vertices_m - point_m[None, :]
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    total = 0.0
    for i in range(len(a)):
        ai, aj = a[i], a[(i + 1) % len(a)]
        cross = np.cross(ai, aj)
        norm = np.linalg.norm(cross)
        if norm == 0.0:
            continue
        theta = math.acos(max(-1.0, min(1.0, float(np.dot(ai, aj)))))
        total += theta * float(np.dot(normal, cross / norm))
    return 0.5 * abs(total)


@dataclass(frozen=True)
class DomePatch:
    vertices_m: np.ndarray  # (3, 3) triangle, wound so the normal points to the dome centre
    mu_mid: float  # mid of the cell's mu range; the patch radiance is L(mu_mid, lambda)
    projected_solid_angle_sr: float  # seen from the origin, normal +z


def dome_patches(n_rings: int, n_sectors: int, radius_m: float) -> list[DomePatch]:
    """Triangulated hemispherical dome, rings uniform in mu (equal solid angle per cell).

    Each (ring, sector) cell has corners on the sphere; it is split into two triangles
    (one for the top ring, whose upper corners coincide at the zenith). A cell's two
    triangles get the same radiance L(mu_mid).
    """
    mu_edges = np.linspace(0.0, 1.0, n_rings + 1)
    phi_edges = np.linspace(0.0, 2.0 * math.pi, n_sectors + 1)

    def p(mu: float, phi: float) -> np.ndarray:
        s = math.sqrt(max(0.0, 1.0 - mu * mu))
        return radius_m * np.array([s * math.cos(phi), s * math.sin(phi), mu])

    out = []
    origin, up = np.zeros(3), np.array([0.0, 0.0, 1.0])
    for r in range(n_rings):
        mu0, mu1 = mu_edges[r], mu_edges[r + 1]
        mu_mid = 0.5 * (mu0 + mu1)
        for s in range(n_sectors):
            f0, f1 = phi_edges[s], phi_edges[s + 1]
            if r == n_rings - 1:
                tris = [np.array([p(mu0, f0), p(mu0, f1), p(1.0, 0.0)])]
            else:
                tris = [np.array([p(mu0, f0), p(mu0, f1), p(mu1, f1)]), np.array([p(mu0, f0), p(mu1, f1), p(mu1, f0)])]
            for t in tris:
                n = np.cross(t[1] - t[0], t[2] - t[0])
                if np.dot(n, t.mean(axis=0)) > 0:  # make the normal point inwards
                    t = t[[0, 2, 1]]
                out.append(DomePatch(t, mu_mid, projected_solid_angle_polygon(t, origin, up)))
    return out


def dome_meshes(patches: list[DomePatch], radiance_for_mu, black_bsdf: dict) -> dict:
    """One Mitsuba mesh (one triangle) per patch, with an `area` emitter of radiance
    ``radiance_for_mu(mu_mid)`` (a Mitsuba spectrum dict) and a black BSDF.

    The black BSDF matters: a shape without a BSDF gets Mitsuba's default diffuse(0.5),
    which would reflect the scene's light back down (pitfall recorded in RESULT.md).
    """
    import mitsuba as mi

    meshes = {}
    for i, patch in enumerate(patches):
        props = mi.Properties()
        props["emitter"] = mi.load_dict({"type": "area", "radiance": radiance_for_mu(patch.mu_mid)})
        props["bsdf"] = mi.load_dict(black_bsdf)
        mesh = mi.Mesh(f"dome_{i:05d}", 3, 1, props)
        params = mi.traverse(mesh)
        params["vertex_positions"] = patch.vertices_m.astype(np.float32).ravel().tolist()
        params["faces"] = [0, 1, 2]
        params.update()
        meshes[f"dome_{i:05d}"] = mesh
    return meshes


# ---------------------------------------------------------------------------
# Mechanism 3: a quadrature of directional emitters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuadratureNode:
    mu: float
    phi_rad: float
    solid_angle_weight_sr: float  # w_mu * dphi; sum over nodes = 2 pi


def sky_quadrature(n_mu: int, n_phi: int) -> list[QuadratureNode]:
    """Gauss-Legendre in mu on [0, 1] x midpoint rule in phi. Each node becomes a directional
    emitter with irradiance (normal to the beam) E_i = L(omega_i, lambda) * w_i, so that
    sum_i E_i mu_i approximates the plate irradiance integral L mu d mu d phi. Exact for
    L polynomial in mu of degree <= 2 n_mu - 2 and constant in phi (unoccluded)."""
    x, w = np.polynomial.legendre.leggauss(n_mu)
    mu = 0.5 * (x + 1.0)
    w_mu = 0.5 * w
    dphi = 2.0 * math.pi / n_phi
    return [QuadratureNode(float(m), (j + 0.5) * dphi, float(wm * dphi)) for m, wm in zip(mu, w_mu, strict=True) for j in range(n_phi)]


def quadrature_emitters(nodes: list[QuadratureNode], radiance_for_mu, power_proxy_for_mu) -> dict:
    """``directional`` emitters; ``sampling_weight`` proportional to the node's plate-irradiance proxy."""
    out = {}
    for i, nd in enumerate(nodes):
        s = math.sqrt(1.0 - nd.mu * nd.mu)
        direction_to_sky = np.array([s * math.cos(nd.phi_rad), s * math.sin(nd.phi_rad), nd.mu])
        out[f"skydir_{i:04d}"] = {
            "type": "directional",
            "direction": (-direction_to_sky).tolist(),
            "irradiance": radiance_for_mu(nd.mu, nd.solid_angle_weight_sr),
            "sampling_weight": float(power_proxy_for_mu(nd.mu) * nd.solid_angle_weight_sr * nd.mu),
        }
    return out


# ---------------------------------------------------------------------------
# Azimuth-dependent sky and knot weights for a tilted plate (A2b)
# ---------------------------------------------------------------------------


def azimuthal_sky(
    l0: TabulatedSpectrum, a: TabulatedSpectrum, n_mu: int = 17, n_phi: int = 24, sun_azimuth_deg: float = 30.0
) -> TabulatedSky:
    """L = L0 (1 + a mu) (1 + c(lambda) sin(theta) cos(phi - phi_s)), tabulated on knots.

    c(lambda) = 0.8 - 0.6 (lambda - 400) / 2100 (0.8 at 400 nm, 0.2 at 2500 nm): a circumsolar-like
    lobe that is stronger in the blue. The *tabulated* (trilinear) sky is the reference; the
    oracle integrates its bilinear angular basis exactly enough (see knot_weights_tilted_plate).
    """
    wl = l0.wavelength_nm
    c = 0.8 - 0.6 * (wl - 400.0) / 2100.0
    mu = np.linspace(0.0, 1.0, n_mu)
    phi = np.radians(np.linspace(0.0, 360.0, n_phi, endpoint=False))
    sin_t = np.sqrt(1.0 - mu**2)
    lobe = 1.0 + c[None, None, :] * (sin_t[:, None, None] * np.cos(phi[None, :, None] - math.radians(sun_azimuth_deg)))
    rad = l0.values[None, None, :] * (1.0 + a.values[None, None, :] * mu[:, None, None]) * lobe
    return TabulatedSky(mu, np.degrees(phi), wl.copy(), rad)


def knot_weights_tilted_plate(sky: TabulatedSky, normal: np.ndarray, n_mu_fine: int = 2048, n_phi_fine: int = 4096) -> np.ndarray:
    """W[i_mu, i_phi] (sr) with E(lambda) = sum W * L_knot(lambda) for a plate with unit ``normal``.

    E = integral over the upper hemisphere of L_tab(mu, phi) max(0, n . omega) dmu dphi; L_tab is
    a bilinear combination of knot values (hat functions in mu and periodic hats in phi), so
    W = integral hat_i(mu) hat_k(phi) max(0, n . omega) dmu dphi, computed by the midpoint rule on
    a fine grid (n_mu_fine x n_phi_fine). The kink of max(0, .) limits the rule to O(h^2):
    halving the grid changes sum|W| by 9e-6 relative for a 40 deg tilt, so the default grid is
    good to about 3e-6 (two orders below the Monte Carlo standard errors it is compared with).
    """
    mu_f = (np.arange(n_mu_fine) + 0.5) / n_mu_fine
    phi_f = (np.arange(n_phi_fine) + 0.5) * 2.0 * math.pi / n_phi_fine
    dmu, dphi = 1.0 / n_mu_fine, 2.0 * math.pi / n_phi_fine
    sin_t = np.sqrt(1.0 - mu_f**2)
    cos_term = np.maximum(
        0.0,
        normal[0] * sin_t[:, None] * np.cos(phi_f)[None, :]
        + normal[1] * sin_t[:, None] * np.sin(phi_f)[None, :]
        + normal[2] * mu_f[:, None],
    )
    n_mu, n_phi = len(sky.mu_knots), len(sky.phi_knots_deg)
    # hat functions in mu
    i_mu = np.clip(np.searchsorted(sky.mu_knots, mu_f, side="right") - 1, 0, n_mu - 2)
    t_mu = (mu_f - sky.mu_knots[i_mu]) / (sky.mu_knots[i_mu + 1] - sky.mu_knots[i_mu])
    h_mu = np.zeros((n_mu, n_mu_fine))
    h_mu[i_mu, np.arange(n_mu_fine)] += 1.0 - t_mu
    h_mu[i_mu + 1, np.arange(n_mu_fine)] += t_mu
    x_phi = phi_f / (2.0 * math.pi / n_phi)
    i0 = np.floor(x_phi).astype(int) % n_phi
    t_phi = x_phi - np.floor(x_phi)
    h_phi = np.zeros((n_phi, n_phi_fine))
    h_phi[i0, np.arange(n_phi_fine)] += 1.0 - t_phi
    h_phi[(i0 + 1) % n_phi, np.arange(n_phi_fine)] += t_phi
    return h_mu @ cos_term @ h_phi.T * dmu * dphi
