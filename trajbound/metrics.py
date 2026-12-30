import numpy as np
import torch

from .data import NAMES
from .model import VIEWS


class Scores:
    def __init__(self):
        self.cm = {v: np.zeros((4, 4), dtype=np.int64) for v in VIEWS}
        self.changed = dict.fromkeys(VIEWS, 0)
        self.accepted = dict.fromkeys(VIEWS, 0)

    @torch.no_grad()
    def update(self, out, labels):
        for v in VIEWS:
            o = out[v]
            y = labels[v]
            ok = (y >= 0) & (y < 4)
            pred = o["prob"].argmax(1)
            base = o["base"].argmax(1)
            codes = (y[ok] * 4 + pred[ok]).cpu().numpy()
            self.cm[v] += np.bincount(codes, minlength=16).reshape(4, 4)
            self.changed[v] += int(((pred != base) & ok).sum())
            if "accept" in o:
                self.accepted[v] += int((o["accept"] & ok).sum())

    def result(self):
        res = {}
        for v, cm in self.cm.items():
            if not cm.sum():
                raise ValueError("No valid pixels to evaluate")
            tp = cm.diagonal()
            total = cm.sum(0) + cm.sum(1)
            iou = 100 * tp / np.maximum(total - tp, 1)
            dice = 200 * tp / np.maximum(total, 1)
            res[v] = {
                "mIoU": float(iou.mean()),
                "mDice": float(dice.mean()),
                "F-IoU": float(iou[1:].mean()),
                "IoU": iou.tolist(),
                "Dice": dice.tolist(),
                "confusion": cm.tolist(),
                "change_pct": 100 * self.changed[v] / int(cm.sum()),
                "accept_pct": 100 * self.accepted[v] / int(cm.sum()),
            }
        for k in ("mIoU", "F-IoU", "mDice"):
            res[k] = sum(res[v][k] for v in VIEWS) / 2
        return res


def local_iou(mask, pred, label, cls, other):
    y, x = np.nonzero(mask)
    if not len(y):
        raise ValueError("Empty instance")

    def region(u, size):
        start, end = u.min(), u.max() + 1
        pad = (end - start + 1) // 2
        return slice(max(0, start - pad), min(size, end + pad))

    window = region(y, mask.shape[0]), region(x, mask.shape[1])
    valid = (label[window] >= 0) & (label[window] < 4) & ~other[window]
    p = (pred[window] == cls) & valid
    t = mask[window] & valid
    return 100 * int((p & t).sum()) / max(1, int((p | t).sum()))


class Instances:
    def __init__(self, annotations, grid):
        self.annotation = annotations
        self.grid = grid
        self.groups = {}
        self.skipped = 0

    def update(self, sequence, frame, times, out, labels):
        g = self.grid
        obs = []
        pred = {v: out[v]["prob"][0].argmax(0).cpu().numpy() for v in VIEWS}
        label = {v: labels[v][0].cpu().numpy() for v in VIEWS}
        for entry in self.annotation[sequence][frame].values():
            masks = {}
            cls = int(entry[NAMES["ra"]]["label"])
            if cls not in (1, 2, 3):
                raise ValueError("Invalid instance class")
            for v in VIEWS:
                view = entry[NAMES[v]]
                if cls != int(view["label"]):
                    raise ValueError("Inconsistent class")
                coords = np.asarray(view["dense"], dtype=int).reshape(-1, 2)
                if (coords < 0).any() or (coords >= g.shapes[v]).any():
                    raise ValueError("Invalid mask")
                mask = np.zeros(g.shapes[v], dtype=bool)
                mask[coords[:, 0], coords[:, 1]] = True
                masks[v] = mask
            if not all(x.any() for x in masks.values()):
                self.skipped += 1
                continue
            rows = set(g.ranges - np.nonzero(masks["ra"])[0]) & set(np.nonzero(masks["rd"])[0])
            obs.append((cls, masks, {r for r in rows if g.first <= r < g.ranges}))
        for i, (cls, masks, rows) in enumerate(obs):
            scores = {}
            for v in VIEWS:
                other = np.zeros_like(masks[v])
                for j, (c, m, _) in enumerate(obs):
                    if j != i and c == cls:
                        other |= m[v]
                scores[v] = local_iou(masks[v], pred[v], label[v], cls, other)
            overlap = any(i != j and rows & rs for j, (_, _, rs) in enumerate(obs))
            keys = ["All", "Overlap" if overlap else "Isolated"]
            if np.all(np.isfinite(times)) and np.all(times > 0) and np.all(np.diff(times) > 0):
                v = np.median((g.zero - np.nonzero(masks["rd"])[1]) * g.dv)
                displacement = abs(v) * (times[-1] - times[0]) / g.dr
                keys.append("<1" if displacement < 1 else "1-3" if displacement < 3 else ">=3")
            else:
                keys.append("invalid_time")
            for key in keys:
                self.groups.setdefault(key, []).append([scores["ra"], scores["rd"]])

    def result(self):
        return {
            "missing_view": self.skipped,
            "groups": {
                k: {
                    "n": len(group),
                    "local_iou_pct": dict(zip(VIEWS, np.mean(group, 0).tolist(), strict=False)),
                }
                for k, group in self.groups.items()
            },
        }
