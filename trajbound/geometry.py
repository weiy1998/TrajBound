from functools import lru_cache
from itertools import combinations
from math import ceil, floor, isfinite

import numpy as np
import torch

from .config import Grid


def valid_lags(stamps):
    if len(stamps) != 5:
        raise ValueError("Expected five timestamps")
    dt = []
    for k in range(1, 5):
        a, b = stamps[-k - 1], stamps[-k]
        if not (isfinite(a) and isfinite(b) and 0 < a < b):
            break
        dt.append(stamps[-1] - a)
    return tuple(dt)


def vertices(slopes, lo, hi, fixed=False):
    eps = 1e-10
    width = 0.0 if fixed else 0.5
    pts = {(xi, v) for xi in (-width, width) for v in (lo, hi)}
    lines = {(0.0, 0)}
    for s in slopes:
        a, b = sorted((-s * lo, -s * hi))
        lines.update((s, n) for n in range(ceil(a - width - eps), floor(b + width + eps) + 1))

    def add(x, v):
        if -width - eps <= x <= width + eps and lo - eps <= v <= hi + eps:
            pts.add((max(-width, min(width, x)), max(lo, min(hi, v))))

    for s, n in lines:
        for v in (lo, hi):
            add(s * v + n, v)
        if s != 0:
            for x in (-width, width):
                add(x, (x - n) / s)
    if not fixed:
        for (s, n), (t, m) in combinations(lines, 2):
            if s == t:
                continue
            v = (m - n) / (s - t)
            add(s * v + n, v)
    return sorted(pts)


@lru_cache(maxsize=32)
def _table(grid: Grid, lags, mode):
    R, D = grid.rows, grid.doppler
    cols = []
    valid = np.zeros((len(lags), R, D), dtype=bool)
    row = np.arange(R)
    for d in range(D):
        center = (grid.zero - d) * grid.dv
        lo, hi = center - grid.dv / 2, center + grid.dv / 2
        slopes = []
        for k, dt in enumerate(lags):
            s = dt / grid.dr * (-1 if mode == "reversed" else 1)
            left, right = sorted((-s * lo, -s * hi))
            mask = (
                (row >= 1) & (row < R - 1) & (row + left - 0.5 >= 0) & (row + right + 0.5 <= R - 1)
            )
            valid[k, :, d] = mask
            slopes.append(s if mask.any() else 0.0)
        points = [(0.0, center)]
        if mode != "center":
            points += vertices(slopes, lo, hi, mode == "fixed_range")
        cols.append((points, slopes))
    P = max(len(c[0]) for c in cols)
    offsets = np.zeros((len(lags) + 1, D, P), np.float64)
    for d, (pts, slopes) in enumerate(cols):
        x, v = np.array(pts + [pts[0]] * (P - len(pts))).T
        offsets[0, d] = x
        for k, s in enumerate(slopes):
            offsets[k + 1, d] = x - s * v
    offsets = np.clip(offsets, -R, R)
    integer = np.floor(offsets).astype(np.int64)
    return integer, offsets - integer, valid


class Trajectory:
    def __init__(self, history, stamps, grid, mode="shared"):
        if mode not in ("shared", "fixed_range", "independent", "reversed", "center", "off"):
            raise ValueError(mode)
        self.mode = mode
        self.grid = grid
        self.history = (history[:-1].flip(0) * 0.25).clamp(0, 1)
        if isinstance(stamps, torch.Tensor):
            stamps = stamps.detach().cpu().tolist()
        lags = valid_lags(stamps) if mode != "off" else ()
        self.count = len(lags)
        if not self.count:
            return
        indices, frac, valid = _table(grid, lags, mode)
        self.indices = torch.as_tensor(indices, device=history.device)
        self.frac = torch.as_tensor(frac, device=history.device, dtype=history.dtype)
        self.valid = torch.as_tensor(valid, device=history.device)

    def block(self, start, stop):
        R = self.grid.rows
        if not self.count:
            z = self.history.new_zeros((stop - start, self.grid.angles, self.grid.doppler))
            return z, z, z
        rows = torch.arange(start, stop, device=self.history.device)[:, None, None]

        def interp(h, i):
            idx = rows + self.indices[i]
            x0 = h.index_select(0, idx.clamp(0, R - 1).flatten()).view(*idx.shape, -1)
            x1 = h.index_select(0, (idx + 1).clamp(0, R - 1).flatten()).view_as(x0)
            return torch.lerp(x0, x1, self.frac[i][..., None])

        total = 0.0
        low = high = 0.0
        for k in range(self.count):
            h = self.history[k]
            delta = interp(h, k + 1) - interp(h, 0)
            delta = delta * self.valid[k, start:stop, :, None, None]
            total = total + delta
            if self.mode == "independent":
                low = low + delta.amin(2)
                high = high + delta.amax(2)
        if self.mode != "independent":
            low, high = total.amin(2), total.amax(2)
        return tuple(t.transpose(1, 2) * 0.25 for t in (low, total[:, :, 0], high))
