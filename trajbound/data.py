import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

NAMES = {"ra": "range_angle", "rd": "range_doppler", "ad": "angle_doppler"}
SPLITS = {"train": "train", "val": "val", "validation": "val", "test": "test"}


def sequences(root):
    path = root / "splits.json"
    groups = {k: [] for k in ("train", "val", "test")}
    if path.is_file():
        for key, value in json.loads(path.read_text()).items():
            if not isinstance(value, list):
                raise TypeError("Expected a sequence name list per split")
            groups[SPLITS[key.lower()]].extend(value)
    else:
        meta = json.loads((root / "data_seq_ref.json").read_text())
        for key, seq in meta.items():
            groups[SPLITS[seq["split"].strip().lower()]].append(key)
    all_ids = [name for split in groups.values() for name in split]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Repeated sequence within or across splits")
    if any(not s or Path(s).name != s or s in ("..", ".") for s in all_ids):
        raise ValueError("Invalid sequence name")
    return groups


def read_times(seq, ids):
    csvfile = seq / "adc_times.csv"
    if csvfile.exists():
        with csvfile.open(newline="") as f:
            rows = list(csv.DictReader(f))
        mapping = {int(r["frame"]): float(r["seconds"]) for r in rows}
        if len(mapping) != len(rows):
            raise ValueError(f"Duplicate timestamp index in {csvfile}")
        return {k: mapping.get(k, 0.0) for k in ids}
    path = seq / f"adc_ts_{seq.name}.txt"
    if not path.is_file():
        raise FileNotFoundError(
            f"Provide {path} (integer ns indexed by frame) or {csvfile} (frame,seconds)"
        )
    ns = [int(row.strip()) if row.strip() else 0 for row in path.read_text().splitlines()]
    if not ns or max(ids) >= len(ns):
        raise ValueError(
            f"ADC frame indices do not fit {path}. Use adc_times.csv to map IDs explicitly."
        )
    start = min((x for x in ns if x > 0), default=0)
    return {i: 1.0 + (ns[i] - start) * 1e-9 if ns[i] > 0 else 0.0 for i in ids}


def load_array(path, shape):
    x = np.load(path, allow_pickle=False)
    if x.shape != shape or np.iscomplexobj(x) or not np.isfinite(x).all():
        raise ValueError(f"Expected finite real {shape} in {path}, got {x.shape}")
    return x.astype(np.float32, copy=False)


def mask_array(path, shape):
    x = np.load(path, allow_pickle=False)
    if x.shape == shape:
        if not np.isin(x, [-1, 0, 1, 2, 3, 255]).all():
            raise ValueError(f"Unknown class in {path}")
        return np.where(x < 0, 255, x).astype(np.int64)
    if x.shape == (*shape, 4):
        x = x.transpose(2, 0, 1)
    if x.shape != (4, *shape) or not np.isin(x, [0, 1]).all():
        raise ValueError(f"Expected a class-index map or 4 binary masks in {path}")
    return np.where(x.sum(0) == 1, x.argmax(0), 255).astype(np.int64)


class Windows(Dataset):
    def __init__(self, root, split, cfg):
        root = Path(root)
        self.cfg = cfg
        self.windows = []
        self.frames = {}
        self.times = {}
        self.root = root
        self.skipped = 0
        self.ann = "new_annotations" if cfg.protocol == "carrada-rac" else "annotations"
        self.dirs = {v: f"{name}_{cfg.signals}" for v, name in NAMES.items()}
        for name in sorted(sequences(root)[split]):
            seq = root / name
            files = list((seq / self.dirs["ra"]).glob("*.npy"))
            if not files:
                raise FileNotFoundError(seq / self.dirs["ra"])
            frames = {int(p.stem): p.stem for p in files}
            if len(frames) != len(files) or min(frames) < 0:
                raise ValueError(f"Duplicate or negative frame in {seq}")
            self.frames[name] = frames
            self.times[name] = read_times(seq, frames)
            for sub in self.dirs.values():
                available = {p.stem for p in (seq / sub).glob("*.npy")}
                if available != set(frames.values()):
                    raise ValueError(f"Inconsistent view frame IDs in {seq / sub}")
            before = len(self.windows)
            for k in sorted(frames):
                if any(j not in frames for j in range(k - 4, k + 1)):
                    self.skipped += 1
                    continue
                mask = seq / self.ann / "dense" / frames[k]
                for v in ("ra", "rd"):
                    p = mask / (NAMES[v] + ".npy")
                    if not p.exists():
                        raise FileNotFoundError(p)
                self.windows.append((name, k))
            if len(self.windows) == before:
                raise ValueError(f"No contiguous windows in {seq}")
        if not self.windows:
            raise ValueError(f"Empty split {split} in {root}")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        name, k = self.windows[i]
        frames = self.frames[name]
        seq = self.root / name
        shapes = self.cfg.grid.shapes
        maps = {
            v: torch.from_numpy(
                np.stack(
                    [
                        load_array(seq / sub / (frames[j] + ".npy"), shapes[v])
                        for j in range(k - 4, k + 1)
                    ]
                )
            )
            for v, sub in self.dirs.items()
        }
        masks = {
            v: torch.from_numpy(
                mask_array(seq / self.ann / "dense" / frames[k] / (NAMES[v] + ".npy"), shapes[v])
            )
            for v in ("ra", "rd")
        }
        stamps = torch.tensor(
            [self.times[name][j] for j in range(k - 4, k + 1)], dtype=torch.float64
        )
        return {
            "maps": maps,
            "labels": masks,
            "stamps": stamps,
            "sequence": name,
            "frame": frames[k],
        }
