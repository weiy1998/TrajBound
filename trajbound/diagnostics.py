from pathlib import Path

import numpy as np
import torch

from .backbone import normalize_maps
from .data import Windows
from .geometry import Trajectory, valid_lags
from .model import VIEWS


def export_window(cfg, root, split, index, path):
    ds = Windows(root, split, cfg)
    item = ds[index]
    if path.suffix != ".npz":
        raise ValueError("Specify an .npz path")
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        path,
        **{v: x.numpy() for v, x in item["maps"].items()},
        timestamps=item["stamps"].numpy(),
        **{v + "_target": item["labels"][v].numpy() for v in VIEWS},
    )
    return {"sequence": item["sequence"], "frame": item["frame"], "file": str(path)}


def read_window(path, cfg, device):
    with np.load(path, allow_pickle=False) as arr:
        x = {}
        for v, shape in cfg.grid.shapes.items():
            value = arr[v]
            if value.shape != (5, *shape) or not np.isfinite(value).all() or np.iscomplexobj(value):
                raise ValueError(f"Expected five real, finite {v} maps of shape {shape}")
            x[v] = torch.as_tensor(value, device=device, dtype=torch.float32)[None]
        t = torch.as_tensor(arr["timestamps"], dtype=torch.float64)[None]
        if t.shape != (1, 5):
            raise ValueError("Expected five timestamp values in seconds")
    return x, t


@torch.inference_mode()
def bounds(cfg, window, device, path=None, cell=None):
    x, t = read_window(window, cfg, device)
    g = cfg.grid
    ra = g.register(normalize_maps(x["ra"])[0], "ra")
    arrays = {}
    for mode in ("shared", "fixed_range", "independent"):
        geom = Trajectory(ra, t[0], g, mode)
        pieces = []
        for r in range(0, g.rows, cfg.block):
            triple = geom.block(r, min(r + cfg.block, g.rows))
            pieces.append(torch.stack(triple).cpu())
        lo, center, hi = torch.cat(pieces, dim=1).numpy()
        arrays[mode + "_lo"] = lo
        arrays[mode + "_hi"] = hi
        if mode == "shared":
            arrays["center"] = center
    keys = [
        "independent_lo",
        "shared_lo",
        "fixed_range_lo",
        "center",
        "fixed_range_hi",
        "shared_hi",
        "independent_hi",
    ]
    if any((arrays[a] > arrays[b] + 2e-6).any() for a, b in zip(keys, keys[1:], strict=False)):
        raise ArithmeticError("Interval inclusion failed")
    stats = {
        "valid_timestamp_lags": len(valid_lags(t[0].tolist())),
        "r_first": g.first,
        "axis_order": "registered range, RA azimuth, RD Doppler",
        "mean_width_all_pairs": {
            m: float(np.mean(arrays[m + "_hi"] - arrays[m + "_lo"]))
            for m in ("shared", "fixed_range", "independent")
        },
    }
    if cell is not None:
        r, a, d = cell
        if not (g.first <= r < g.ranges and 0 <= a < g.angles and 0 <= d < g.doppler):
            raise ValueError("Cell outside the common domain")
        stats["cell"] = cell
        stats["values"] = {key: float(value[r - g.first, a, d]) for key, value in arrays.items()}
    if path:
        if path.suffix != ".npz":
            raise ValueError("Use .npz output")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays, r_first=g.first)
    return stats
