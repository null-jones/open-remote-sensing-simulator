"""Wavelength-independent path tracer that records histories and truth.

For each pixel sample: intersect, record the sun's contribution at the vertex (next-event
estimation), sample a new direction, and repeat; a ray that leaves the scene contributes to every
sky basis, evaluated at its direction. All random numbers come from the ``numpy.random.Generator``
passed in, and no decision depends on a spectrum, so the recorded paths serve every wavelength.

Estimator, per path with vertices 1..D (equations as in Mitsuba's ``path`` for diffuse surfaces):

    K_dir    = E[ sum_k prod_{i<k} w_i * f_k(sun) |cos(sun)| V_k(sun) ]   [sr^-1]
    K_sky,j  = E[ prod_{i<=K} w_i * g_j(d_escape) ]                        [dimensionless]

where w_i = f cos / pdf at vertex i, a product of one spectrum and a wavelength-independent
number. K_dir is per unit irradiance on a plane normal to the beam; K_sky,j is radiance per unit
radiance of the basis g_j.

Surface kinds:

- ``lambert``: one-sided diffuse reflector, f = rho/pi (the back face is black, as in Mitsuba).
  Optionally a mixture of two spectra, f = ((1 - m) rho_1 + m rho_2)/pi, and a grey map
  f = s rho/pi, with m and s wavelength independent (textures).
- ``leaf``: two-sided bi-Lambertian, reflectance and transmittance; the side is chosen with a
  fixed probability of 1/2.
- ``gloss``: one-sided diffuse plus an isotropic GGX lobe with Schlick's Fresnel term,
  f = rho/pi + D G/(4 cos_i cos_o) * (F0 (1 - s) + s), s = (1 - cos_h)^5
  (Schlick, Computer Graphics Forum 13, 233, 1994; Walter et al., EGSR 2007, eqs. 33-34).
  The three terms have the spectra rho, F0 and 1.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from geometry import Geometry, Hits, offset_origin
from histories import SYMBOL, Histories, symbol_keys

LAMBERT, LEAF, GLOSS = 0, 1, 2
NO_SYMBOL = -1  # the white term of the gloss lobe: spectrum identically 1

SkyBasis = Callable[[np.ndarray], np.ndarray]  # unit directions (n, 3) -> (n,) radiance


@dataclass(frozen=True)
class Surface:
    """Scattering of one material: its kind and the symbols of its spectra.

    ``first`` is the reflectance; ``second`` is the transmittance (leaf) or F0 (gloss).
    ``alpha`` is the GGX roughness, which must not depend on wavelength.
    """

    kind: int
    first: int
    second: int = NO_SYMBOL
    alpha: float = 0.0
    # Textures over the surface's (u, v), looked up at the nearest texel; row 0 is v = 0.
    mix: np.ndarray | None = None  # lambert: fraction of ``second`` at each point, 0-1
    scale: np.ndarray | None = None  # lambert: factor on the reflectance; keep scale * rho <= 1


@dataclass(frozen=True)
class Camera:
    """Orthographic camera looking straight down on [-half, half]^2; row 0 is +y, column 0 is -x."""

    rows: int
    cols: int
    half_width_m: float
    height_m: float

    def rays(self, row: np.ndarray, col: np.ndarray, jitter: np.ndarray):
        half_y = self.half_width_m * self.rows / self.cols
        x = (col + jitter[:, 0]) / self.cols * 2 * self.half_width_m - self.half_width_m
        y = half_y - (row + jitter[:, 1]) / self.rows * 2 * half_y
        origin = np.stack([x, y, np.full_like(x, self.height_m)], axis=1).astype(np.float32)
        direction = np.zeros_like(origin)
        direction[:, 2] = -1.0
        return origin, direction


@dataclass(frozen=True)
class Scene:
    geometry: Geometry
    surfaces: Sequence[Surface]  # one per material
    shape_material: np.ndarray  # (n_shapes,) material of each shape, in geometry.names order
    n_symbols: int
    n_shapes: int | None = None  # object ids; default len(geometry.names) (more with instances)


@dataclass(frozen=True)
class Truth:
    """Per-pixel labels from the camera samples of a block; all arrays (rows, cols[, n])."""

    abundance: np.ndarray  # (rows, cols, n_materials) fraction of samples whose first hit is each
    instance: np.ndarray  # (rows, cols) int32 most frequent first-hit shape, -1 for no hit
    shadow_fraction: np.ndarray  # fraction of surface samples that the sun does not light


@dataclass(frozen=True)
class Trace:
    histories: Histories
    truth: Truth
    alive_fraction: list  # fraction of camera paths still being followed after k bounces
    truncated_fraction: float  # fraction of camera paths cut off by max_depth


def sun_direction(zenith_deg: float, azimuth_deg: float) -> np.ndarray:
    """Unit vector towards the sun; azimuth counts from +x towards +y."""
    z, a = math.radians(zenith_deg), math.radians(azimuth_deg)
    return np.array([math.sin(z) * math.cos(a), math.sin(z) * math.sin(a), math.cos(z)])


def trace(
    scene: Scene,
    camera: Camera,
    sun: np.ndarray,
    sky: Sequence[SkyBasis],
    spp: int,
    max_depth: int,
    rng: np.random.Generator,
    block: tuple[int, int, int, int] | None = None,
    spp_per_batch: int | None = None,
    roulette: tuple[int, np.ndarray] | None = None,
    split_mix: str = "none",
    buffer_limit: int = 4_000_000,
) -> Trace:
    """Trace a block of the image.

    block: (row, col, rows, cols); default the whole image. max_depth: most surface vertices per
    path (Mitsuba's ``max_depth`` minus 1). roulette: (first_bounce, proxy), with proxy a
    per-symbol survival probability in (0, 1]; from that bounce on a path survives its latest
    scattering with that probability and is reweighted, which is unbiased for every spectrum.
    split_mix: how a mixed surface is treated. "none": one of the two spectra is chosen with its
    fraction. "sun": the sun term records both, weighted; the path continues with one. "all":
    also the path splits in two at every mixed vertex (up to 2**depth branches).
    """
    r0, c0, rows, cols = block or (0, 0, camera.rows, camera.cols)
    n_pix, n_mat = rows * cols, len(scene.surfaces)
    histories = Histories(n_pix, 1 + len(sky), buffer_limit=buffer_limit)
    keys = symbol_keys(scene.n_symbols)
    kind = np.array([s.kind for s in scene.surfaces])
    first = np.array([s.first for s in scene.surfaces])
    second = np.array([s.second for s in scene.surfaces])
    alpha = np.array([s.alpha for s in scene.surfaces], np.float32)
    sun = np.asarray(sun, np.float32)

    abundance = np.zeros(n_pix * n_mat)
    n_shapes = scene.n_shapes or len(scene.geometry.names)
    shape_count = np.zeros(n_pix * n_shapes, np.int32)
    surface_count, shadow_count = np.zeros(n_pix), np.zeros(n_pix)
    alive = np.zeros(max_depth + 1)
    truncated = 0

    batch = spp_per_batch or spp
    starts = range(0, spp, batch)
    # a child generator per batch: the numbers a batch draws do not depend on earlier batches
    for start, rng_batch in zip(starts, rng.spawn(len(starts)), strict=True):
        n_s = min(batch, spp - start)
        pixel = np.repeat(np.arange(n_pix), n_s)
        origin, direction = camera.rays(
            r0 + pixel // cols,
            c0 + pixel % cols,
            rng_batch.random((len(pixel), 2), dtype=np.float32),
        )
        key = np.zeros(len(pixel), np.uint64)
        symbols = np.zeros((len(pixel), 0), SYMBOL)
        length = np.zeros(len(pixel), np.int32)  # symbols used (white terms add none)
        weight = np.ones(len(pixel), np.float32)

        for bounce in range(max_depth + 1):
            alive[bounce] += len(pixel)
            if not len(pixel):
                break
            hits = scene.geometry.intersect(origin, direction)
            # sky: rays that left the scene
            escaped = np.ones(len(pixel), bool)
            escaped[hits.index] = False
            if sky and escaped.any():
                g = np.stack([basis(direction[escaped]) for basis in sky], axis=1)
                _record(
                    histories,
                    pixel[escaped],
                    key[escaped],
                    symbols[escaped],
                    length[escaped],
                    1,
                    g * weight[escaped, None] / spp,
                )
            if bounce == max_depth:
                truncated += len(hits.index)
                break

            i = hits.index
            pixel, key, symbols, length = pixel[i], key[i], symbols[i], length[i]
            weight, direction = weight[i], direction[i]
            material = scene.shape_material[hits.shape]
            # geometric normal on the side the ray came from
            back = np.sum(hits.normal * direction, axis=1) > 0
            n = np.where(back[:, None], -hits.normal, hits.normal)
            cos_o = np.maximum(-np.sum(n * direction, axis=1), 1e-6)
            cos_sun = n @ sun
            two_sided = kind[material] == LEAF
            front = two_sided | ~back

            # shadow rays: to the sun, from whichever side it is on
            need = front & (two_sided | (cos_sun > 0)) & (cos_sun != 0)
            sun_dirs = np.broadcast_to(sun, (int(need.sum()), 3))
            lit = np.zeros(len(pixel), bool)
            lit[need] = ~scene.geometry.occluded(
                offset_origin(hits.point[need], n[need], sun_dirs), sun_dirs
            )

            if bounce == 0:
                abundance += np.bincount(pixel * n_mat + material, minlength=abundance.size) / spp
                shape_count += np.bincount(
                    pixel * n_shapes + hits.instance, minlength=shape_count.size
                ).astype(np.int32)
                surface_count += np.bincount(pixel, minlength=n_pix)
                # sunlit means: the sun is on the viewed side and nothing is in the way
                shadow_count += np.bincount(pixel, weights=~(lit & (cos_sun > 0)), minlength=n_pix)

            # textures: the reflectance symbol, its fraction of the second spectrum and a factor
            symbol_1, mix = first[material].copy(), np.zeros(len(pixel), np.float32)
            for m_index, surface in enumerate(scene.surfaces):
                if surface.mix is None and surface.scale is None:
                    continue
                at = material == m_index
                if surface.scale is not None:
                    weight[at] *= _texel(surface.scale, hits.uv[at])
                if surface.mix is not None:
                    mix[at] = _texel(surface.mix, hits.uv[at])
            symbol_2 = np.where(mix > 0, second[material], symbol_1)
            if split_mix == "none":
                symbol_1 = np.where(rng_batch.random(len(mix)) < mix, symbol_2, symbol_1)
                diffuse_terms = [(symbol_1, 1.0)]
            else:
                diffuse_terms = [(symbol_1, 1.0 - mix), (symbol_2, mix)]

            # sun: next-event estimation
            _sun_records(
                histories, pixel, key, symbols, length, keys, weight / spp, material,
                kind, diffuse_terms, second, alpha, n, -direction, sun, lit, cos_o, cos_sun,
            )  # fmt: skip

            # sample the next direction; symbol = spectrum of the sampled term
            i_alive = np.flatnonzero(front)
            pixel, key, symbols, length = (
                pixel[i_alive], key[i_alive], symbols[i_alive], length[i_alive]
            )  # fmt: skip
            material, n, cos_o = material[i_alive], n[i_alive], cos_o[i_alive]
            direction, weight = direction[i_alive], weight[i_alive]
            symbol_1, symbol_2, mix = symbol_1[i_alive], symbol_2[i_alive], mix[i_alive]
            point = hits.point[i_alive]
            if split_mix == "sun":
                symbol_1 = np.where(rng_batch.random(len(mix)) < mix, symbol_2, symbol_1)
            elif split_mix == "all":
                # two branches where both spectra are present, one elsewhere
                branch_1, branch_2 = np.flatnonzero(mix < 1), np.flatnonzero(mix > 0)
                both = np.concatenate([branch_1, branch_2])
                weight = weight[both] * np.concatenate([1 - mix[branch_1], mix[branch_2]])
                symbol_1 = np.concatenate([symbol_1[branch_1], symbol_2[branch_2]])
                pixel, key, symbols, length, material, n, cos_o, direction, point = (
                    a[both]
                    for a in (pixel, key, symbols, length, material, n, cos_o, direction, point)
                )
            direction, symbol, factor = _sample(
                material, kind, symbol_1, second, alpha, n, -direction, cos_o, rng_batch
            )
            weight = weight * factor
            keep = factor > 0
            if roulette is not None and bounce >= roulette[0]:
                proxy = np.where(symbol >= 0, roulette[1][np.maximum(symbol, 0)], 1.0)
                q = np.clip(proxy, 0.05, 1.0).astype(np.float32)
                keep &= rng_batch.random(len(q), dtype=np.float32) < q
                weight = weight / q
            symbols, length, key = _append(symbols, length, key, symbol, keys)
            pixel, key, symbols, length = pixel[keep], key[keep], symbols[keep], length[keep]
            weight, direction, point, n = weight[keep], direction[keep], point[keep], n[keep]
            origin = offset_origin(point, n, direction)
        histories.compact()

    histories.compact()
    count = shape_count.reshape(n_pix, n_shapes)
    instance = np.where(count.any(axis=1), count.argmax(axis=1), -1).astype(np.int32)
    truth = Truth(
        abundance=abundance.reshape(rows, cols, n_mat),
        instance=instance.reshape(rows, cols),
        shadow_fraction=(shadow_count / np.maximum(surface_count, 1)).reshape(rows, cols),
    )
    total = n_pix * spp
    return Trace(histories, truth, list(alive / total), truncated / total)


def _append(symbols, length, key, symbol, keys):
    """Append one symbol per path (NO_SYMBOL appends nothing), updating the order-free key.

    Rows are padded to a common width; positions past ``length`` are ignored.
    """
    used = symbol >= 0
    width = symbols.shape[1]
    if used.any() and length[used].max() >= width:
        symbols = np.concatenate([symbols, np.zeros((len(symbols), 1), SYMBOL)], axis=1)
    else:
        symbols = symbols.copy()
    rows = np.flatnonzero(used)
    symbols[rows, length[rows]] = symbol[rows]
    return symbols, length + used, key + np.where(used, keys[np.maximum(symbol, 0)], 0)


def _record(histories, pixel, key, symbols, length, channel, weight):
    """Add records grouped by history length (``Histories.add`` takes one length per call)."""
    for n in np.flatnonzero(np.bincount(length)):
        m = length == n
        histories.add(pixel[m], key[m], symbols[m, :n], channel, weight[m])


def _sun_records(
    histories, pixel, key, symbols, length, keys, weight, material,
    kind, diffuse_terms, second, alpha, n, wo, sun, lit, cos_o, cos_sun,
):  # fmt: skip
    """Sun contribution at this vertex: one record per spectral term of the BSDF."""
    k = kind[material]
    base = weight * np.abs(cos_sun) / math.pi  # f = spectrum / pi for the diffuse terms
    terms = []
    # diffuse reflection (and, for a leaf, transmission when the sun is behind)
    behind = (k == LEAF) & (cos_sun < 0)
    for symbol, fraction in diffuse_terms:
        value = (base * fraction).astype(np.float32)
        terms.append((lit & (value != 0), np.where(behind, second[material], symbol), value))
    gloss = lit & (k == GLOSS)
    if gloss.any():
        spec, s = _ggx_term(n[gloss], wo[gloss], sun, alpha[material][gloss], cos_o[gloss])
        value = np.zeros(len(pixel), np.float32)
        white = np.zeros(len(pixel), np.float32)
        value[gloss] = weight[gloss] * spec * (1 - s)
        white[gloss] = weight[gloss] * spec * s
        terms.append((gloss, second[material], value))
        terms.append((gloss, np.full(len(pixel), NO_SYMBOL), white))
    for mask, symbol, w in terms:
        if not mask.any():
            continue
        s2, l2, k2 = _append(symbols[mask], length[mask], key[mask], symbol[mask], keys)
        _record(histories, pixel[mask], k2, s2, l2, 0, w[mask])


def _texel(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Nearest texel of a (height, width) map at (u, v) in [0, 1]; the edge texel outside."""
    height, width = texture.shape
    col = np.clip((uv[:, 0] * width).astype(np.int64), 0, width - 1)
    row = np.clip((uv[:, 1] * height).astype(np.int64), 0, height - 1)
    return texture[row, col].astype(np.float32)


def _ggx_term(n, wo, wi, alpha, cos_o):
    """(D G / (4 cos_o), s): the gloss BRDF times cos_i, without its Fresnel factor.

    D is the GGX normal distribution and G the separable Smith shadowing term
    (Walter et al. 2007, eqs. 33, 34); s = (1 - wo.h)^5.
    """
    wi = np.broadcast_to(wi, wo.shape)
    h = wo + wi
    h = h / np.linalg.norm(h, axis=1, keepdims=True)
    cos_i = np.sum(n * wi, axis=1)
    cos_h = np.sum(n * h, axis=1)
    a2 = alpha**2
    d = a2 / (math.pi * (cos_h**2 * (a2 - 1) + 1) ** 2)

    def g1(c):
        c = np.maximum(c, 1e-6)
        return 2.0 / (1.0 + np.sqrt(1.0 + a2 * (1.0 / c**2 - 1.0)))

    value = np.where(cos_i > 0, d * g1(cos_i) * g1(cos_o) / (4.0 * cos_o), 0.0)
    s = np.clip(1.0 - np.sum(wo * h, axis=1), 0.0, 1.0) ** 5
    return value.astype(np.float32), s.astype(np.float32)


def _frame(n):
    """Two unit tangents for unit normals (Duff et al., JCGT 6(1), 2017)."""
    sign = np.where(n[:, 2] >= 0, 1.0, -1.0).astype(np.float32)
    a = -1.0 / (sign + n[:, 2])
    b = n[:, 0] * n[:, 1] * a
    t = np.stack([1 + sign * n[:, 0] ** 2 * a, sign * b, -sign * n[:, 0]], axis=1)
    bt = np.stack([b, sign + n[:, 1] ** 2 * a, -n[:, 1]], axis=1)
    return t, bt


def _local_to_world(n, cos_theta, phi):
    t, bt = _frame(n)
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta**2))
    return (
        t * (sin_theta * np.cos(phi))[:, None]
        + bt * (sin_theta * np.sin(phi))[:, None]
        + n * cos_theta[:, None]
    )


def _sample(material, kind, reflect, second, alpha, n, wo, cos_o, rng):
    """Next direction, the symbol of the term sampled, and its wavelength-independent weight."""
    count = len(material)
    u = rng.random((count, 3), dtype=np.float32)
    k = kind[material]
    direction = _local_to_world(n, np.sqrt(1.0 - u[:, 0]), 2 * math.pi * u[:, 1])
    symbol = reflect.copy()
    factor = np.ones(count, np.float32)

    leaf = k == LEAF
    if leaf.any():
        through = leaf & (u[:, 2] < 0.5)
        direction[through] -= 2 * np.sum(direction * n, axis=1, keepdims=True)[through] * n[through]
        symbol[through] = second[material][through]
        factor[leaf] = 2.0

    gloss = np.flatnonzero(k == GLOSS)
    if len(gloss):
        _sample_gloss(
            gloss, material, second, alpha, n, wo, cos_o, u, rng, direction, symbol, factor
        )
    return direction.astype(np.float32), symbol, factor


def _sample_gloss(idx, material, second, alpha, n, wo, cos_o, u, rng, direction, symbol, factor):
    """One-sample mixture of cosine and GGX-normal sampling, then one spectral term.

    The three terms of f cos_i / pdf are non-negative and wavelength independent apart from their
    spectrum, so one is chosen in proportion to its geometric weight and carries their sum.
    """
    a = alpha[material][idx]
    normal, out = n[idx], wo[idx]
    spec_lobe = u[idx, 2] < 0.5
    u0, u1 = u[idx, 0], u[idx, 1]
    cos_h = np.sqrt((1 - u0) / (1 + (a**2 - 1) * u0))
    h = _local_to_world(normal, cos_h, 2 * math.pi * u1)
    reflected = 2 * np.sum(out * h, axis=1, keepdims=True) * h - out
    wi = np.where(spec_lobe[:, None], reflected, direction[idx]).astype(np.float32)

    cos_i = np.sum(normal * wi, axis=1)
    half = out + wi
    half /= np.linalg.norm(half, axis=1, keepdims=True)
    c_h = np.clip(np.sum(normal * half, axis=1), 0, 1)
    o_h = np.clip(np.sum(out * half, axis=1), 1e-6, 1)
    d = a**2 / (math.pi * (c_h**2 * (a**2 - 1) + 1) ** 2)
    pdf = 0.5 * np.maximum(cos_i, 0) / math.pi + 0.5 * d * c_h / (4 * o_h)
    value, s = _ggx_term(normal, out, wi, a, cos_o[idx])
    ok = cos_i > 0
    diffuse = np.where(ok, cos_i / math.pi, 0.0)
    value = np.where(ok, value, 0.0)
    total = diffuse + value
    pick = rng.random(len(idx), dtype=np.float32) * total
    is_diffuse = pick < diffuse
    is_f0 = ~is_diffuse & (pick < diffuse + value * (1 - s))
    symbol[idx] = np.where(
        is_diffuse, symbol[idx], np.where(is_f0, second[material][idx], NO_SYMBOL)
    )
    factor[idx] = np.where(ok, total / np.maximum(pdf, 1e-12), 0.0)
    direction[idx] = wi


__all__ = [
    "GLOSS", "LAMBERT", "LEAF", "NO_SYMBOL", "Camera", "Hits", "Scene", "Surface", "Trace",
    "Truth", "sun_direction", "trace",
]  # fmt: skip
