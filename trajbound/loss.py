import torch
from torch.nn import functional as F

from .model import VIEWS


def valid(y):
    return (y >= 0) & (y < 4)


def segmentation_loss(prob, y):
    mask = valid(y)
    target = F.one_hot(y.clamp(0, 3).long(), 4).movedim(-1, 1).to(prob.dtype) * mask[:, None]
    ce = -(
        target * prob.clamp_min(torch.finfo(prob.dtype).tiny).log()
    ).sum() / mask.sum().clamp_min(1)
    axes = (0, 2, 3)
    intersect = (prob * target).sum(axes)
    mass = (prob * mask[:, None] + target).sum(axes)
    dice = (2 * intersect + 1e-7) / (mass + 1e-7)
    return ce + 1 - dice.mean()


def objective(outputs, labels, cfg):
    losses = {}
    for v in VIEWS:
        o, y = outputs[v], labels[v]
        losses[v + "_fused"] = segmentation_loss(o["prob"], y)
        if cfg.variant == "local":
            continue
        losses[v + "_base"] = cfg.lambda_b * segmentation_loss(o["base"], y)
        if cfg.lambda_t:
            mask = valid(cfg.grid.register(y, v))
            margin = cfg.grid.register(o["margin"], v)
            losses[v + "_margin"] = (
                cfg.lambda_t * ((cfg.rho - margin).relu() * mask).sum() / mask.sum().clamp_min(1)
            )
    return sum(losses.values()), losses
