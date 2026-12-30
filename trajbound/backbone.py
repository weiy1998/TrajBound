import torch
from torch import nn
from torch.nn import functional as F


def normalize_maps(x):
    q = torch.quantile(x.flatten(-2), x.new_tensor([0.25, 0.5, 0.75]), dim=-1)
    lo, med, hi = q.unbind()
    return (x - med[..., None, None]) / (hi - lo).clamp_min(1e-6)[..., None, None]


class Branch(nn.Module):
    def __init__(self, doppler: bool, classified: bool):
        super().__init__()
        stride = (1, 2, 1 if doppler else 2)
        enc = []
        for cin, cout, t in [(1, 32, 3), (32, 64, 3), (64, 256, 1)]:
            enc.extend(
                [
                    nn.Conv3d(cin, cout, (t, 3, 3), stride=stride, padding=(0, 1, 1), bias=False),
                    nn.BatchNorm3d(cout),
                    nn.ReLU(inplace=True),
                ]
            )
        self.encoder = nn.Sequential(*enc)
        dec = []
        for cin, cout in [(256, 64), (64, 32), (32, 16)]:
            dec.extend(
                [
                    nn.Upsample(scale_factor=stride[1:], mode="bilinear", align_corners=False),
                    nn.Conv2d(cin, cout, 3, padding=1),
                    nn.ReLU(inplace=True),
                ]
            )
        self.decoder = nn.Sequential(*dec)
        self.projection = nn.Conv2d(16, 16, 1)
        self.classifier = nn.Conv2d(16, 4, 1) if classified else None

    def forward(self, x):
        z = self.encoder(x.unsqueeze(1)).squeeze(2)
        z = self.decoder(z)
        if z.shape[-2:] != x.shape[-2:]:
            z = F.interpolate(z, size=x.shape[-2:], mode="bilinear", align_corners=False)
        embedding = F.normalize(self.projection(z), dim=1)
        base = None if self.classifier is None else self.classifier(z).softmax(1)
        return embedding, base


def parameter_counts(model):
    return {
        name: sum(p.numel() for p in layer.parameters() if p.requires_grad)
        for name, layer in model.named_children()
    }
