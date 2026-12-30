import torch
from torch import nn


def ad_rank(x):
    col = x.transpose(-2, -1).contiguous()
    idx = torch.searchsorted(col.sort(-1).values, col, right=True)
    return (idx.to(x.dtype) / col.size(-1)).transpose(-2, -1)


def compatibility(u, h, w, rank, cfg, flags):
    sim, use_rank, embed, _ = flags
    x = torch.bmm(u, h.transpose(1, 2)) / cfg.tau if sim else 0.0
    if use_rank:
        x = x + cfg.lambda_a * 0.5 * (2 * rank - 1)
    if embed:
        x = x + cfg.lambda_a * 0.25 * (
            torch.einsum("raf,adf->rad", u, w) + torch.einsum("rdf,adf->rad", h, w)
        )
    return x


def weights(logits):
    shift = logits[2].amax(-1, keepdim=True).detach()
    return tuple(torch.exp(x - shift) for x in logits)


def _ordered_mean(delta, lo, hi, y):
    with torch.no_grad():
        order = delta.argsort(-1).gather(1, y)
        values = delta.gather(1, y).gather(-1, order)
        lower = lo.gather(-1, order)
        upper_sorted = hi.gather(-1, order)

        def scan(front, back):
            left = nn.functional.pad(front.cumsum(-1), (1, 0))
            right = nn.functional.pad(back.flip(-1).cumsum(-1).flip(-1), (0, 1))
            return left + right

        ratios = scan(upper_sorted * values, lower * values) / scan(upper_sorted, lower)
        switch = ratios.argmin(-1, keepdim=True)
        select = torch.arange(lo.size(-1), device=lo.device) < switch
        upper = torch.zeros_like(select).scatter_(-1, order, select)
    active = torch.where(upper, hi, lo)
    return (delta.gather(1, y) * active).sum(-1) / active.sum(-1)


def minimum_margin(base, src, gate, lo, hi, labels):
    cls = base.size(-1)
    y = labels.unsqueeze(-1).expand(-1, -1, src.size(1))
    p = base.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    gaps = []
    for offset in range(1, cls):
        competitor = (labels + offset) % cls
        diff = p - base.gather(-1, competitor.unsqueeze(-1)).squeeze(-1)
        delta = (src - src.roll(-offset, -1)).transpose(1, 2)
        msg = _ordered_mean(delta, lo, hi, y)
        gaps.append((1 - gate) * diff + gate * msg)
    return torch.stack(gaps, -1).min(-1).values


def statistic(base, src, gate, lo, hi, leader, rho):
    y = leader.unsqueeze(-1).expand(-1, -1, src.size(1))
    p = base.gather(-1, leader.unsqueeze(-1)).squeeze(-1)
    scores = []
    denom = hi.sum(-1)
    for offset in range(1, base.size(-1)):
        b = (leader + offset) % base.size(-1)
        gap = p - base.gather(-1, b.unsqueeze(-1)).squeeze(-1)
        delta = (src - src.roll(-offset, -1)).transpose(1, 2).gather(1, y)
        e = ((1 - gate) * gap - rho).unsqueeze(-1) + gate.unsqueeze(-1) * delta
        scores.append((torch.where(e >= 0, lo, hi) * e).sum(-1) / denom)
    return torch.stack(scores, -1).amin(-1)


class Transfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(12, 1)

    def forward(self, base, src, logits, cfg, *, train, labels=None, rule="shared"):
        lo, nom, hi = weights(logits)
        message = torch.bmm(nom / nom.sum(-1, keepdim=True), src)
        g = self.gate(torch.cat([base, message, (base - message).abs()], -1)).sigmoid()
        p0 = torch.lerp(base, message, g)
        g = g.squeeze(-1)
        if train:
            out = {"prob": p0}
            if labels is not None and cfg.lambda_t:
                out["margin"] = minimum_margin(base, src, g, lo, hi, labels)
            return out
        if rule == "nominal":
            lo = hi = nom
        score = statistic(base, src, g, lo, hi, p0.argmax(-1), cfg.rho)
        accept = score > cfg.epsilon_s
        if rule == "direct":
            accept = torch.ones_like(accept)
        if rule == "local":
            accept = torch.zeros_like(accept)
        return {
            "prob": torch.where(accept[..., None], p0, base),
            "nominal": p0,
            "accept": accept,
            "score": score,
        }
