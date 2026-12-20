"""Spatially varying spectral reflectance in stock Mitsuba 3 (spike S1b, part B).

Mechanisms built here:

1. ``blendbsdf`` trees whose leaves are ``diffuse`` BSDFs with tabulated reflectance and
   whose weights are 1-channel ``bitmap`` textures (``filter_type: nearest``):
   - ``chain``: K-1 nested blends, node k has weight [index > k] (K-1 weight maps).
   - ``bitplane``: a balanced binary tree; every node at depth d shares the bit-plane map
     of bit (L-1-d) of the index, so only ceil(log2 K) weight maps are needed.
2. Geometry split: one triangle mesh per material, made of the texels that carry it.
3. A Python-registered texture (``orss_spectral_index``) that reads an index map and a
   brightness map (nearest texel) and returns brightness * rho_index(lambda) from a table.

Texel convention (verified by ``b0_conventions.py``): for a ``rectangle`` shape,
uv = ((x_local + 1) / 2, (y_local + 1) / 2); a texture tensor of shape (H, W) maps
column c to u in [c/W, (c+1)/W) and row r to v in [r/H, (r+1)/H). So array row r is
local y in [-1 + 2r/H, -1 + 2(r+1)/H): row 0 is at the *bottom* (y = -1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from s1lib import TABLE_MAX_NM, TABLE_MIN_NM, TabulatedSpectrum, gaussian, regular_grid_nm

# ---------------------------------------------------------------------------
# Test material library
# ---------------------------------------------------------------------------


def material_library(n_materials: int, seed: int = 20261220) -> list[TabulatedSpectrum]:
    """K distinct, smooth, made-up reflectance spectra on a 5 nm grid, 250-2650 nm (S1's table range).

    rho_k = clip(b_k + s_k (lambda - 400)/2100 + sum_{i<4} h_ki G(c_ki, w_ki), 0.02, 0.95)
    with b in [0.05, 0.5], s in [-0.2, 0.3], h in [-0.25, 0.35], c in [450, 2450], w in [30, 250] nm,
    all drawn from numpy's PCG64 with the given seed. Material 0..3 are therefore always the same
    four spectra for a fixed seed. Not real materials; they only need to be known and distinct.
    """
    rng = np.random.default_rng(seed)
    wl = regular_grid_nm(TABLE_MIN_NM, TABLE_MAX_NM, 5.0)
    out = []
    for _ in range(n_materials):
        rho = rng.uniform(0.05, 0.5) + rng.uniform(-0.2, 0.3) * (wl - 400.0) / 2100.0
        for _ in range(4):
            rho = rho + rng.uniform(-0.25, 0.35) * gaussian(wl, rng.uniform(450.0, 2450.0), rng.uniform(30.0, 250.0))
        out.append(TabulatedSpectrum(wl, np.clip(rho, 0.02, 0.95)))
    return out


BLACK_DIFFUSE = {"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.0}}
"""An all-zero `regular` spectrum is rejected by Mitsuba ("no probability mass found"); `uniform` 0 is exact."""


# ---------------------------------------------------------------------------
# Mechanism 1: blendbsdf trees with nearest-filtered 1-channel bitmaps
# ---------------------------------------------------------------------------


def _bitmap(values: np.ndarray, filter_type: str) -> dict:
    """1-channel float32 bitmap texture from an (H, W) array (row 0 = v in [0, 1/H))."""
    import mitsuba as mi

    data = np.ascontiguousarray(values.astype(np.float32)[:, :, None])
    return {"type": "bitmap", "data": mi.TensorXf(data), "raw": True, "filter_type": filter_type, "wrap_mode": "clamp"}


def _diffuse(spectrum: TabulatedSpectrum) -> dict:
    return {"type": "diffuse", "reflectance": spectrum.to_mitsuba()}


def blend_chain_bsdf(index_map: np.ndarray, spectra: list[TabulatedSpectrum], filter_type: str = "nearest") -> dict:
    """blend(w_0, rho_0, blend(w_1, rho_1, ... blend(w_{K-2}, rho_{K-2}, rho_{K-1}))), w_k = [index > k].

    blendbsdf returns (1 - w) * bsdf_0 + w * bsdf_1, so at a texel with index i the chain
    selects rho_i exactly (all weights are 0 or 1 with nearest filtering).
    """
    k = len(spectra)
    node = _diffuse(spectra[k - 1])
    for level in range(k - 2, -1, -1):
        node = {
            "type": "blendbsdf",
            "weight": _bitmap((index_map > level).astype(np.float32), filter_type),
            "bsdf_0": _diffuse(spectra[level]),
            "bsdf_1": node,
        }
    return node


def blend_bitplane_bsdf(index_map: np.ndarray, spectra: list[TabulatedSpectrum], filter_type: str = "nearest") -> dict:
    """Balanced binary blend tree: node at depth d chooses on bit (L-1-d) of the index, L = ceil(log2 K).

    All nodes at one depth share one bit-plane bitmap *object* (loaded once, referenced by
    every node), and every spectrum is one shared ``diffuse`` object, so memory is L maps + K
    spectra; the tree itself still has 2^L - 1 blend nodes. Leaves beyond K-1 reuse the last
    spectrum (never selected for a valid index map).
    """
    import mitsuba as mi

    k = len(spectra)
    n_bits = max(1, math.ceil(math.log2(k)))
    planes = [mi.load_dict(_bitmap(((index_map >> b) & 1).astype(np.float32), filter_type)) for b in range(n_bits)]
    leaves = [mi.load_dict(_diffuse(s)) for s in spectra]

    def build(depth: int, prefix: int):
        if depth == n_bits:
            return leaves[min(prefix, k - 1)]
        bit = n_bits - 1 - depth
        return {
            "type": "blendbsdf",
            "weight": planes[bit],
            "bsdf_0": build(depth + 1, prefix),
            "bsdf_1": build(depth + 1, prefix | (1 << bit)),
        }

    return build(0, 0)


def brightness_blend(bsdf: dict, brightness_map: np.ndarray, filter_type: str = "nearest") -> dict:
    """s(x) * bsdf via blend(weight = s, black diffuse, bsdf). Requires 0 <= s <= 1 (blendbsdf clips)."""
    if np.any(brightness_map < 0) or np.any(brightness_map > 1):
        raise ValueError("blendbsdf clips its weight to [0, 1]; brightness must lie in [0, 1]")
    return {"type": "blendbsdf", "weight": _bitmap(brightness_map, filter_type), "bsdf_0": BLACK_DIFFUSE, "bsdf_1": bsdf}


# ---------------------------------------------------------------------------
# Mechanism 3: geometry split (one mesh per material)
# ---------------------------------------------------------------------------


def texel_quads_mesh(
    name: str, index_map: np.ndarray, material: int, half_size_m: float, bsdf: dict, face_brightness: np.ndarray | None = None
):
    """A Mitsuba triangle mesh of all texels whose index equals ``material``, on the plate z = 0.

    The plate spans [-half_size_m, half_size_m]^2; texel (r, c) of an (H, W) map covers
    x in [-h + 2h c/W, -h + 2h (c+1)/W], y in [-h + 2h r/H, -h + 2h (r+1)/H] (same convention as
    the rectangle uv mapping). Normals +z. Returns None if no texel carries the material.
    If ``face_brightness`` (H, W) is given, it is attached as the 1-channel face attribute
    ``face_brightness`` (two triangles per texel carry the texel's value).
    """
    import mitsuba as mi

    rows, cols = np.nonzero(index_map == material)
    if rows.size == 0:
        return None
    h_px, w_px = index_map.shape
    x0 = -half_size_m + 2.0 * half_size_m * cols / w_px
    x1 = -half_size_m + 2.0 * half_size_m * (cols + 1) / w_px
    y0 = -half_size_m + 2.0 * half_size_m * rows / h_px
    y1 = -half_size_m + 2.0 * half_size_m * (rows + 1) / h_px
    n = rows.size
    verts = np.zeros((n, 4, 3), dtype=np.float32)
    verts[:, 0, :2] = np.stack([x0, y0], 1)
    verts[:, 1, :2] = np.stack([x1, y0], 1)
    verts[:, 2, :2] = np.stack([x1, y1], 1)
    verts[:, 3, :2] = np.stack([x0, y1], 1)
    base = (np.arange(n, dtype=np.uint32) * 4)[:, None]
    faces = np.concatenate([base + np.array([0, 1, 2], np.uint32), base + np.array([0, 2, 3], np.uint32)], axis=1).reshape(-1, 3)
    props = mi.Properties()
    props["bsdf"] = mi.load_dict(bsdf)
    mesh = mi.Mesh(name, n * 4, n * 2, props)
    params = mi.traverse(mesh)
    params["vertex_positions"] = mi.Float(verts.ravel()) if hasattr(mi.Float, "__len__") else verts.ravel().tolist()
    params["faces"] = faces.ravel()
    if face_brightness is not None:
        fb = np.repeat(face_brightness[rows, cols].astype(np.float32), 2)
        mesh.add_attribute("face_brightness", 1, fb.tolist() if not hasattr(mi.Float, "__len__") else mi.Float(fb))
    params.update()
    return mesh


# ---------------------------------------------------------------------------
# Mechanism 4: Python-registered spectral index texture
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndexedSpectralMap:
    """index_map (H, W) int in [0, K); brightness (H, W) float >= 0; spectra on one regular grid."""

    index_map: np.ndarray
    brightness: np.ndarray
    spectra: tuple[TabulatedSpectrum, ...]

    def __post_init__(self) -> None:
        if self.index_map.shape != self.brightness.shape:
            raise ValueError("index_map and brightness must have the same shape")
        if self.index_map.min() < 0 or self.index_map.max() >= len(self.spectra):
            raise ValueError("index_map values must lie in [0, K)")
        g = self.spectra[0].wavelength_nm
        if any(not np.array_equal(s.wavelength_nm, g) for s in self.spectra):
            raise ValueError("all spectra must share one regular wavelength grid")


_MAP_REGISTRY: dict[str, IndexedSpectralMap] = {}


def install_map(key: str, m: IndexedSpectralMap) -> dict:
    _MAP_REGISTRY[key] = m
    return {"type": "orss_spectral_index", "map_key": key}


def register_spectral_index_texture() -> None:
    """Register ``orss_spectral_index`` for the active variant (call after ``mi.set_variant``)."""
    import drjit as dr
    import mitsuba as mi

    is_jit = dr.is_jit_v(mi.Float)

    def gather(table, index, mask):
        if is_jit:
            return dr.gather(mi.Float, table, index, mask)
        return table[int(index)] if mask else 0.0

    def gather_u(table, index, mask):
        if is_jit:
            return dr.gather(mi.UInt32, table, index, mask)
        return table[int(index)] if mask else 0

    class SpectralIndexTexture(mi.Texture):
        """rho(x, lambda) = brightness[texel(x)] * spectra[index[texel(x)]](lambda), nearest texel, linear in lambda."""

        def __init__(self, props: mi.Properties) -> None:
            super().__init__(props)
            m: IndexedSpectralMap = _MAP_REGISTRY[props["map_key"]]
            self.h, self.w = m.index_map.shape
            g = m.spectra[0].wavelength_nm
            self.wl_min, self.wl_max = float(g[0]), float(g[-1])
            self.dwl = float(g[1] - g[0])
            self.n_wl = len(g)
            table = np.stack([s.values for s in m.spectra]).astype(np.float32).ravel()
            idx = m.index_map.astype(np.uint32).ravel()
            bri = m.brightness.astype(np.float32).ravel()
            if is_jit:
                self.table, self.idx, self.bri = mi.Float(table), mi.UInt32(idx), mi.Float(bri)
            else:
                self.table, self.idx, self.bri = table.tolist(), idx.tolist(), bri.tolist()
            self.mean_value = float(np.mean(table))

        def _texel(self, si, active):
            u = si.uv.x - dr.floor(si.uv.x)
            v = si.uv.y - dr.floor(si.uv.y)
            col = dr.minimum(mi.UInt32(u * self.w), self.w - 1)
            row = dr.minimum(mi.UInt32(v * self.h), self.h - 1)
            t = row * self.w + col
            return gather_u(self.idx, t, active), gather(self.bri, t, active)

        def eval(self, si, active=True):
            k, s = self._texel(si, active)
            out = mi.UnpolarizedSpectrum(0.0)
            for lane in range(4):
                wl = si.wavelengths[lane]
                x = (wl - self.wl_min) / self.dwl
                i = dr.minimum(mi.UInt32(dr.maximum(dr.floor(x), 0.0)), self.n_wl - 2)
                t = x - mi.Float(i)
                ok = active & (wl >= self.wl_min) & (wl <= self.wl_max)
                base = k * self.n_wl + i
                v = (1.0 - t) * gather(self.table, base, ok) + t * gather(self.table, base + 1, ok)
                out[lane] = dr.select(ok, s * v, 0.0)
            return out

        def eval_1(self, si, active=True):
            raise NotImplementedError("spectral texture: eval_1 is not defined")

        def mean(self):
            return self.mean_value

        def is_spatially_varying(self):
            return True

        def traverse(self, callback):
            pass

        def parameters_changed(self, keys):
            pass

        def to_string(self):
            return f"SpectralIndexTexture[{self.h}x{self.w}, n_wl={self.n_wl}]"

    mi.register_texture("orss_spectral_index", lambda props: SpectralIndexTexture(props))
