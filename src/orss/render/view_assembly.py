"""Assembly with the view of each pixel (ADR-0005, WP-1.14d).

Atmosphere tables are known at nodes of the view lattice. The frame carries a grid of control
points, each seen from its own direction; at each the terms of the assembly equation are
interpolated from the nodes, and between control points they are blended bilinearly over the
image::

    L(pixel) = A K_dir + sum_j B_j K_sky_j + C K_sky_iso + D

``A`` and ``B_j`` are the two-way fields, ``C`` the sky returned by the surroundings and seen
directly, ``D`` the path radiance plus all the light of the surroundings (``path + around`` of
:func:`~orss.render.assembly.assemble_block`), W m^-2 sr^-1 nm^-1. The environment is one for
the whole frame, so ``C`` and ``D`` are contracted with it once per node.

Interpolation is that of :func:`~orss.atmosphere.views.interpolate_tables`, done for all
control points at once: ``-mu ln T_up`` for the transmittance, ratios to ``T_up`` for ``A``,
``B_j`` and ``C``, and the logarithm for ``D``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.model import AtmosphereTables
from orss.atmosphere.views import ViewNode, view_stencil
from orss.render.assembly import Environment, _adjacency_products, _coupling, _to_tables_grid
from orss.render.transfer import TransferBlock

__all__ = ["ViewAssembler"]

FloatArray = NDArray[np.float64]


def _lines(pixels: NDArray[np.floating], lines: FloatArray) -> tuple[NDArray[np.int64], FloatArray]:
    """For image coordinates, the cell of the control grid they are in and how far across."""
    cell = np.clip(np.searchsorted(lines, pixels, side="right") - 1, 0, lines.size - 2)
    part = (pixels - lines[cell]) / (lines[cell + 1] - lines[cell])
    return cell, part


class ViewAssembler:
    """Radiance of blocks of an image whose view changes over the frame.

    Args:
        nodes: tables of one atmosphere, sun and grid at every node the control points use.
        environment: the frame's, formed with any tables of that atmosphere and sun: what it
            uses of them does not depend on the view.
        u, v: image coordinates, pixels, of the control lines, increasing, from the first edge
            of the image to the last.
        zenith_deg, azimuth_deg: the view at each control point, ``(len(v), len(u))``,
            degrees; zenith in [0, 70], azimuth from the scene towards the sensor, clockwise
            from north.

    Raises:
        KeyError: a node a control point needs is missing.
    """

    def __init__(
        self,
        nodes: Mapping[ViewNode, AtmosphereTables],
        environment: Environment,
        u: FloatArray,
        v: FloatArray,
        zenith_deg: FloatArray,
        azimuth_deg: FloatArray,
    ) -> None:
        self._u, self._v = np.asarray(u, np.float64), np.asarray(v, np.float64)
        self._tables = next(iter(nodes.values()))
        sun = self._tables.geometry.solar_azimuth_deg
        stencils = [
            view_stencil(float(z), float(a) - sun)
            for z, a in zip(np.ravel(zenith_deg), np.ravel(azimuth_deg), strict=True)
        ]
        used = sorted({node for stencil in stencils for node, _ in stencil})
        index = {node: i for i, node in enumerate(used)}
        weights = np.zeros((len(stencils), len(used)))
        for point, stencil in enumerate(stencils):
            for node, weight in stencil:
                weights[point, index[node]] = weight
        self._weights = weights.reshape(self._v.size, self._u.size, len(used))
        self._mu = np.cos(np.radians(np.asarray(zenith_deg, np.float64)))

        wavelengths = self._tables.grid.wavelength_nm.size
        bases = len(self._tables.sky_bases)
        self._depth = np.empty((len(used), wavelengths))
        self._up = np.empty((len(used), wavelengths))
        self._ratio = np.empty((len(used), bases + 2, wavelengths))
        add = np.empty((len(used), wavelengths))
        for i, node in enumerate(used):
            tables = nodes[node]
            up = tables.transmittance_up
            seen_direct, seen_diffuse = _coupling(tables, environment)
            adjacent_direct, adjacent_sky = _adjacency_products(tables)
            around = adjacent_direct * environment.k_dir + seen_diffuse * environment.k_sky[0]
            for product, mean in zip(adjacent_sky, environment.k_sky, strict=True):
                around = around + product * mean
            carried = np.vstack(
                [tables.two_way_direct_w_m2_nm, tables.two_way_sky_w_m2_sr_nm, seen_direct]
            )
            self._ratio[i] = np.divide(carried, up, out=np.zeros_like(carried), where=up > 0.0)
            self._up[i] = up
            mu = tables.geometry.cos_view_zenith
            self._depth[i] = -mu * np.log(np.where(up > 0.0, up, 1.0))
            add[i] = tables.path_radiance_w_m2_sr_nm + around
        self._add = add
        self._positive = add > 0.0
        self._log_add = np.log(np.where(self._positive, add, 1.0))
        first = nodes[used[0]]
        # the two-way fields cannot exceed what arrives at the ground
        self._most = np.vstack(
            [first.direct_irradiance_normal_w_m2_nm, first.sky_radiance_coeff_w_m2_sr_nm]
        )
        self._rows: dict[int, FloatArray] = {}

    def terms(self, row: int) -> FloatArray:
        """``(A, B_0 .. B_n, C, D)`` at the control points of control line ``row``:
        ``(len(u), bases + 3, wavelengths)``."""
        weights = self._weights[row]
        present = (weights != 0.0).astype(np.float64)
        mu = self._mu.reshape(self._v.size, self._u.size)[row][:, np.newaxis]
        through = np.exp(-np.maximum(weights @ self._depth, 0.0) / mu)
        dark = present @ (self._up <= 0.0).astype(np.float64) > 0.0
        up = np.where(dark, np.clip(weights @ self._up, 0.0, 1.0), through)
        ratio = np.tensordot(weights, self._ratio, axes=1) * up[:, np.newaxis, :]
        ratio = np.maximum(ratio, 0.0)
        ratio[:, :-1] = np.minimum(ratio[:, :-1], self._most)
        zero = present @ (~self._positive).astype(np.float64) > 0.0
        add = np.where(zero, np.maximum(weights @ self._add, 0.0), np.exp(weights @ self._log_add))
        return np.concatenate([ratio, add[:, np.newaxis, :]], axis=1)

    def _across(self, row: int, cell: NDArray[np.int64], part: FloatArray) -> FloatArray:
        """Control line ``row`` blended to the pixel columns, ``(cols, terms, wavelengths)``."""
        if row not in self._rows:
            self._rows[row] = self.terms(row)
        line = self._rows[row]
        share = part[:, np.newaxis, np.newaxis]
        return (1.0 - share) * line[cell] + share * line[cell + 1]

    def assemble(self, block: TransferBlock) -> FloatArray:
        """At-sensor radiance of one block, ``(rows, cols, wavelengths)`` on the tables' grid,
        W m^-2 sr^-1 nm^-1. Blocks are placed by their offsets, so any tiling gives the same."""
        rows, cols = block.shape
        k_dir, *k_sky = _to_tables_grid(block, self._tables)
        across, part_u = _lines(block.col_offset + np.arange(cols) + 0.5, self._u)
        down, part_v = _lines(block.row_offset + np.arange(rows) + 0.5, self._v)
        out = np.empty_like(k_dir)
        for cell in np.unique(down):
            top = self._across(int(cell), across, part_u)
            bottom = self._across(int(cell) + 1, across, part_u)
            for r in np.flatnonzero(down == cell):
                terms = top + float(part_v[r]) * (bottom - top)
                radiance = k_dir[r] * terms[:, 0]
                for j, k in enumerate(k_sky):
                    radiance += k[r] * terms[:, 1 + j]
                radiance += k_sky[0][r] * terms[:, -2]
                out[r] = radiance + terms[:, -1]
            # lines above this cell are not needed again by blocks below
            self._rows = {i: line for i, line in self._rows.items() if i >= cell}
        return out

    def working_bytes(self, cols: int) -> int:
        """Memory held while assembling a block of ``cols`` columns."""
        terms = self._ratio.shape[1] + 1
        lines = 4 * (self._u.size + cols) * terms * self._up.shape[1]
        return int(
            8 * (lines + self._ratio.size + 4 * self._up.size) + 8 * math.prod(self._weights.shape)
        )
