"""Where to put wildfire lookouts on a mountain map.

A lookout sees smoke only if no ridge is in the way. A good set of lookouts sees as much of the
places where fires start as possible, and sees them from two sides, because two directions are needed
to say where the smoke is. Trying all sets is hopeless. This finds a good one, and also a proof of
how far it can be from the best one.
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import numpy as np

EARTH = 6_371_000 / 0.87  # metres. Air bends light down a little, as if the earth were larger.


class Land(NamedTuple):
    height: np.ndarray  # metres
    risk: np.ndarray  # where fires start, adds up to 1
    cell: float  # metres per cell


def visible(land: Land, at: tuple[int, int], tower: float = 15, smoke: float = 20, reach: float = 15_000) -> np.ndarray:  # fmt: skip
    """The cells where a column of `smoke` metres can be seen from a tower. Follows the line to every
    single cell, in steps as long as a cell."""
    height, cell = land.height, land.cell
    eye = height[at] + tower
    rows, columns = np.indices(height.shape)
    dr, dc = (rows - at[0]).ravel(), (columns - at[1]).ravel()
    away = np.hypot(dr, dc)
    order = np.argsort(-away, kind="stable")  # the farthest first, so that the rest can be cut off
    dr, dc, away = dr[order], dc[order], np.maximum(away[order], 1e-9)

    def slope(top: np.ndarray, distance: np.ndarray | float) -> np.ndarray:
        metres = distance * cell
        return (top - metres**2 / (2 * EARTH) - eye) / metres

    highest = np.full(len(away), -np.inf)  # the steepest ground on the way to each cell
    for step in range(1, int(away[0]) + 1):
        n = int(np.searchsorted(-away, -step))  # cells that are farther away than this
        r, c = at[0] + dr[:n] * step / away[:n], at[1] + dc[:n] * step / away[:n]
        r0, c0 = np.minimum(r.astype(int), height.shape[0] - 2), np.minimum(c.astype(int), height.shape[1] - 2)  # fmt: skip
        fr, fc = r - r0, c - c0
        ground = (1 - fr) * ((1 - fc) * height[r0, c0] + fc * height[r0, c0 + 1]) + fr * ((1 - fc) * height[r0 + 1, c0] + fc * height[r0 + 1, c0 + 1])  # fmt: skip
        np.maximum(highest[:n], slope(ground, step), out=highest[:n])
    seen = np.zeros(height.size, bool)
    seen[order] = (slope(height.ravel()[order] + smoke, away) >= highest - 1e-9) & (
        away * cell <= reach
    )
    seen[at[0] * height.shape[1] + at[1]] = True
    return seen.reshape(height.shape)


class Choice:
    """Picks lookouts from candidates. `sees` says which candidate sees which cell. The first lookout
    that sees a cell earns credit[0] of its risk, the second one credit[1], and so on."""

    def __init__(self, sees: np.ndarray, risk: np.ndarray, credit: Sequence[float] = (0.7, 0.3)) -> None:  # fmt: skip
        if any(a < b for a, b in pairwise(credit)):
            raise ValueError("a later lookout may not earn more than an earlier one")
        self.sees = sees.reshape(len(sees), -1).astype(np.float32)
        self.risk = risk.ravel().astype(np.float64)
        self.credit = np.array([*credit, 0.0])

    def worth(self, chosen: Sequence[int]) -> float:
        earned = np.concatenate([[0.0], np.cumsum(self.credit)])
        return float(self.risk @ earned[self._count(chosen)])

    def _count(self, chosen: Sequence[int]) -> np.ndarray:
        count = self.sees[list(chosen)].sum(axis=0).astype(int)
        return np.minimum(count, len(self.credit) - 1)

    def gains(self, chosen: Sequence[int]) -> np.ndarray:
        """What each candidate would add. The chosen ones cannot be added again."""
        gain = self.sees @ (self.risk * self.credit[self._count(chosen)]).astype(np.float32)
        gain[list(chosen)] = -np.inf
        return gain

    def greedy(self, count: int) -> list[int]:
        """Always adds the best next one. Never worse than 63% of the best possible set, because a
        lookout adds less the more there already are (Nemhauser, Wolsey and Fisher, 1978)."""
        if count > len(self.sees):
            raise ValueError("there are fewer candidates than lookouts")
        chosen: list[int] = []
        for _ in range(count):
            chosen.append(int(self.gains(chosen).argmax()))
        return chosen

    def swap(self, chosen: Sequence[int]) -> list[int]:
        """Moves single lookouts as long as that helps."""
        chosen, moved = list(chosen), True
        while moved:
            moved = False
            for i in range(len(chosen)):
                others = chosen[:i] + chosen[i + 1 :]
                new = int(self.gains(others).argmax())
                if self.worth([*others, new]) > self.worth(chosen) + 1e-6:
                    chosen, moved = [*others[:i], new, *others[i:]], True
        return chosen

    def limit(self, count: int, known: float, rounds: int = 400) -> float:
        """No set of this size is worth more than this. `known` is the worth of a good set.

        Think of a price for seeing each cell. A buyer takes every credit that is worth more than the
        price, and the `count` lookouts that collect the most in prices are built. For any prices at
        all, buyer and builder together get at least as much as the best real set (this is Lagrange's
        dual). So the prices are changed step by step until that sum is as small as possible.
        """
        value = self.risk[:, None] * self.credit[:-1]
        price, best, pace, stuck = value[:, 0] / 2, np.inf, 1.0, 0
        for _ in range(rounds):
            earned = self.sees @ price.astype(np.float32)
            built = np.argpartition(-earned, count - 1)[:count]
            bound = float(
                np.maximum(value - price[:, None], 0).sum() + earned[built].sum(dtype=float)
            )
            if bound < best - 1e-6:
                best, stuck = bound, 0
            else:
                stuck += 1
                if stuck == 15:
                    pace, stuck = pace / 2, 0
            slope = self.sees[built].sum(axis=0) - (value > price[:, None]).sum(axis=1)
            size = float(slope @ slope)
            if size == 0:
                break
            price = np.maximum(price - pace * max(bound - known, 1e-9) / size * slope, 0)
        return best


def mountains(size: int = 100, seed: int = 0, cell: float = 150.0) -> Land:
    """A made-up landscape with peaks up to 1,500 m. Fires are more likely on slopes that face south
    and in a few dry areas."""
    rng = np.random.default_rng(seed)

    def rough(steepness: float) -> np.ndarray:
        waves = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size))
        waves[0, 0] = np.inf
        shape = np.fft.irfft2(waves**-steepness * np.exp(2j * np.pi * rng.random(waves.shape)), (size, size))  # fmt: skip
        return (shape - shape.min()) / (shape.max() - shape.min())

    height = 1500 * rough(2.1)
    south = np.gradient(height, cell, axis=0)  # rows grow to the south, so downhill is negative
    risk = np.exp(-4 * south) * np.exp(5 * rough(2.5))
    return Land(height, risk / risk.sum(), cell)


def peaks(land: Land, count: int, apart: float = 0) -> list[tuple[int, int]]:
    """The highest places, at least `apart` metres from each other."""
    found: list[tuple[int, int]] = []
    for flat in np.argsort(-land.height, axis=None):
        at = divmod(int(flat), land.height.shape[1])
        if all(np.hypot(at[0] - r, at[1] - c) * land.cell >= apart for r, c in found):
            found.append(at)
            if len(found) == count:
                break
    return found


def picture(
    land: Land, towers: Sequence[tuple[int, int]], path: str | Path, scale: int = 5
) -> None:
    """A shaded map as a PNG: green is seen by two lookouts, yellow by one, red by none."""
    count = sum(visible(land, t).astype(int) for t in towers)
    down, right = np.gradient(land.height, land.cell)
    light = np.clip(0.62 + 1.6 * (down + right) / np.sqrt(1 + down**2 + right**2), 0.15, 1)
    colours = np.array([[222, 96, 74], [238, 205, 104], [122, 176, 122]])[np.minimum(count, 2)]
    image = (colours * light[..., None]).repeat(scale, 0).repeat(scale, 1)
    yy, xx = np.indices(image.shape[:2])
    for r, c in towers:
        away = np.hypot(yy - (r + 0.5) * scale, xx - (c + 0.5) * scale)
        image[away < 1.7 * scale] = (30, 30, 34)
        image[away < 1.1 * scale] = (255, 255, 255)
    rows = np.pad(
        image.astype(np.uint8).reshape(len(image), -1), ((0, 0), (1, 0))
    )  # a filter byte each

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    head = struct.pack(">IIBBBBB", image.shape[1], image.shape[0], 8, 2, 0, 0, 0)
    body = (
        chunk(b"IHDR", head)
        + chunk(b"IDAT", zlib.compress(rows.tobytes(), 9))
        + chunk(b"IEND", b"")
    )
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + body)
