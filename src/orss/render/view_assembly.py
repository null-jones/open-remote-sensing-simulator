"""Assembly with the view of each pixel (ADR-0005, WP-1.14d).

Of the terms of the assembly equation only two depend on the view to any degree: what the
atmosphere lets through from a pixel to the sensor, and what it adds. With ``S`` the light
leaving the pixel as :func:`~orss.render.assembly.assemble_block` forms it for the centre's view,
divided by the centre's ``T_up``::

    L(pixel) = G(pixel) S(pixel) + D(pixel)
    S        = (A_c K_dir + sum_j B_c,j K_sky_j + C_c K_bounce) / T_up,c
    G        = T_up(pixel) q(pixel),  q = (A / T_up) / (A_c / T_up,c)

``A``, ``B_j`` are the two-way fields, ``C`` the sky returned by the surroundings and seen
directly, ``D`` the path radiance plus all the light of the surroundings (``path + around``),
W m^-2 sr^-1 nm^-1. Without gas lines ``A / T_up``, ``B_j / T_up`` and ``C / T_up`` do not
depend on the view, so ``q = 1`` and the equation is exact. With gas lines they are means over a
band of products, and depend on it a little: ``q``, their change for the direct sun, stands for
all of them.

``G`` and ``D`` are formed at control points of the image, interpolated from the nodes of the
view lattice (``-mu ln T_up`` for the transmittance, ``q`` linearly, ``D`` in its logarithm),
and blended bilinearly between them.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.model import AtmosphereTables
from orss.atmosphere.views import ViewNode, view_stencil
from orss.render.assembly import (
    Environment,
    _adjacency_products,
    _bounced,
    _coupling,
    _to_tables_grid,
)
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
        centre: tables of the same for the view at the frame's centre.
        environment: the frame's, formed with ``centre``.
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
        centre: AtmosphereTables,
        environment: Environment,
        u: FloatArray,
        v: FloatArray,
        zenith_deg: FloatArray,
        azimuth_deg: FloatArray,
    ) -> None:
        self._u, self._v = np.asarray(u, np.float64), np.asarray(v, np.float64)
        self._tables = centre
        sun = centre.geometry.solar_azimuth_deg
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

        up = centre.transmittance_up
        seen_direct, _ = _coupling(centre, environment)
        carried = np.vstack(
            [centre.two_way_direct_w_m2_nm, centre.two_way_sky_w_m2_sr_nm, seen_direct]
        )
        # A_c / T_up, B_c,j / T_up and C_c / T_up, on the tables' grid
        self._leaving = np.divide(carried, up, out=np.zeros_like(carried), where=up > 0.0)

        wavelengths = centre.grid.wavelength_nm.size
        self._depth = np.empty((len(used), wavelengths))
        self._up = np.empty((len(used), wavelengths))
        self._change = np.empty((len(used), wavelengths))
        add = np.empty((len(used), wavelengths))
        for i, node in enumerate(used):
            tables = nodes[node]
            up = tables.transmittance_up
            _, seen_diffuse = _coupling(tables, environment)
            adjacent_direct, adjacent_sky = _adjacency_products(tables)
            around = adjacent_direct * environment.k_dir + seen_diffuse * _bounced(
                environment.k_sky, tables
            )
            for product, mean in zip(adjacent_sky, environment.k_sky, strict=True):
                around = around + product * mean
            ratio = np.divide(
                tables.two_way_direct_w_m2_nm, up, out=np.zeros_like(up), where=up > 0.0
            )
            self._change[i] = np.divide(
                ratio, self._leaving[0], out=np.ones_like(up), where=self._leaving[0] > 0.0
            )
            self._up[i] = up
            self._depth[i] = -tables.geometry.cos_view_zenith * np.log(np.where(up > 0.0, up, 1.0))
            add[i] = tables.path_radiance_w_m2_sr_nm + around
        self._add = add
        self._positive = add > 0.0
        self._log_add = np.log(np.where(self._positive, add, 1.0))
        self._rows: dict[int, tuple[FloatArray, FloatArray]] = {}

    def terms(self, row: int) -> tuple[FloatArray, FloatArray]:
        """``(G, D)`` at the control points of control line ``row``, each
        ``(len(u), wavelengths)``."""
        weights = self._weights[row]
        present = (weights != 0.0).astype(np.float64)
        mu = self._mu.reshape(self._v.size, self._u.size)[row][:, np.newaxis]
        through = np.exp(-np.maximum(weights @ self._depth, 0.0) / mu)
        dark = present @ (self._up <= 0.0).astype(np.float64) > 0.0
        up = np.where(dark, np.clip(weights @ self._up, 0.0, 1.0), through)
        gain = up * np.maximum(weights @ self._change, 0.0)
        zero = present @ (~self._positive).astype(np.float64) > 0.0
        add = np.where(zero, np.maximum(weights @ self._add, 0.0), np.exp(weights @ self._log_add))
        return gain, add

    def _across(
        self, row: int, cell: NDArray[np.int64], part: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Control line ``row`` blended to the pixel columns, ``(cols, wavelengths)`` each."""
        if row not in self._rows:
            self._rows[row] = self.terms(row)
        share = part[:, np.newaxis]
        gain, add = (
            (1.0 - share) * line[cell] + share * line[cell + 1] for line in self._rows[row]
        )
        return gain, add

    def assemble(self, block: TransferBlock) -> FloatArray:
        """At-sensor radiance of one block, ``(rows, cols, wavelengths)`` on the tables' grid,
        W m^-2 sr^-1 nm^-1. Blocks are placed by their offsets, so any tiling gives the same."""
        rows, cols = block.shape
        k_dir, *k_sky = _to_tables_grid(block, self._tables)
        out: FloatArray = k_dir * self._leaving[0]
        for k, leaving in zip(k_sky, self._leaving[1:-1], strict=True):
            out += k * leaving
        out += _bounced(k_sky, self._tables) * self._leaving[-1]
        across, part_u = _lines(block.col_offset + np.arange(cols) + 0.5, self._u)
        down, part_v = _lines(block.row_offset + np.arange(rows) + 0.5, self._v)
        for cell in np.unique(down):
            gain, add = self._across(int(cell), across, part_u)
            gain_below, add_below = self._across(int(cell) + 1, across, part_u)
            gain_below -= gain
            add_below -= add
            for r in np.flatnonzero(down == cell):
                share = float(part_v[r])
                out[r] *= gain + share * gain_below
                out[r] += add + share * add_below
            # lines above this cell are not needed again by blocks below
            self._rows = {i: line for i, line in self._rows.items() if i >= cell}
        return out
