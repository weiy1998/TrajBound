from collections import defaultdict

import torch
from torch import nn

from .backbone import Branch, normalize_maps
from .config import VARIANTS, Config
from .geometry import Trajectory
from .transfer import Transfer, ad_rank, compatibility

VIEWS = ("ra", "rd")


class TrajBound(nn.Module):
    def __init__(self, cfg: Config | None = None):
        super().__init__()
        self.cfg = cfg or Config()
        self.ra = Branch(False, True)
        self.rd = Branch(True, True)
        self.ad = Branch(True, False)
        self.to_ra = Transfer()
        self.to_rd = Transfer()

    def forward(self, maps, stamps, targets=None, *, rule="shared", variant=None):
        grid = self.cfg.grid
        if rule not in ("shared", "local", "direct", "nominal"):
            raise ValueError(rule)
        if self.training and (variant is not None or rule != "shared"):
            raise ValueError("Choose training ablations in Config, not via inference overrides")
        variant = variant or self.cfg.variant
        flags = VARIANTS[variant]
        batch = maps["ra"].shape[0]
        if tuple(stamps.shape) != (batch, 5):
            raise ValueError("Expected timestamps [B,5]")
        if stamps.is_floating_point() and stamps.dtype != torch.float64:
            raise ValueError("Supply float64 timestamps in seconds to preserve sub-second offsets")
        norm = {}
        for view, shape in grid.shapes.items():
            if tuple(maps[view].shape) != (batch, 5, *shape):
                raise ValueError(f"Expected {view} shape [B,5,{shape}]")
            norm[view] = normalize_maps(maps[view].float())
        encoded = {v: getattr(self, v)(norm[v]) for v in ("ra", "rd", "ad")}
        bases = {v: encoded[v][1] for v in VIEWS}
        if variant == "local":
            return {v: {"prob": b, "base": b} for v, b in bases.items()}
        emb = {v: grid.register(x[0], v).movedim(1, -1) for v, x in encoded.items()}
        aligned = {v: grid.register(b, v).movedim(1, -1) for v, b in bases.items()}
        ranks = ad_rank(grid.register(norm["ad"][:, -1], "ad"))
        hist = grid.register(norm["ra"], "ra")
        lab = {}
        if self.training and targets is not None:
            lab = {v: grid.register(targets[v], v).long().clamp(0, 3) for v in VIEWS}
        buf = {v: defaultdict(list) for v in VIEWS}
        for i in range(batch):
            geom = Trajectory(hist[i], stamps[i], grid, flags[-1])
            for r0 in range(0, grid.rows, self.cfg.block):
                r1 = min(r0 + self.cfg.block, grid.rows)
                sl = slice(r0, r1)
                L = compatibility(
                    emb["ra"][i, sl], emb["rd"][i, sl], emb["ad"][i], ranks[i], self.cfg, flags
                )
                logits = tuple(L + self.cfg.lambda_m * c for c in geom.block(r0, r1))
                for v, s, layer in [("ra", "rd", self.to_ra), ("rd", "ra", self.to_rd)]:
                    table = logits if v == "ra" else tuple(x.transpose(-1, -2) for x in logits)
                    out = layer(
                        aligned[v][i, sl],
                        aligned[s][i, sl],
                        table,
                        self.cfg,
                        train=self.training,
                        labels=lab[v][i, sl] if v in lab else None,
                        rule=rule,
                    )
                    for key, val in out.items():
                        buf[v][key].append(val)
        result = {}
        for v in VIEWS:
            base = bases[v]
            out = {"base": base}
            for key, parts in buf[v].items():
                y = torch.cat(parts, 0).reshape(batch, grid.rows, *parts[0].shape[1:])
                if key in ("prob", "nominal"):
                    out[key] = grid.restore(y.movedim(-1, 1), base, v)
                else:
                    pad = torch.zeros_like(base[:, 0], dtype=y.dtype)
                    out[key] = grid.restore(y, pad, v)
            result[v] = out
        return result
