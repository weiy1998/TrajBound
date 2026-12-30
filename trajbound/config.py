import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Grid:
    ranges: int = 256
    angles: int = 256
    doppler: int = 64
    first: int = 4
    zero: int = 32
    dr: float = 0.1953125
    dv: float = 0.41968

    def __post_init__(self):
        if min(self.ranges, self.angles, self.doppler) < 8 or not 1 <= self.first < self.ranges - 1:
            raise ValueError("Invalid grid or common range")
        if not 0 <= self.zero < self.doppler or not (self.dr > 0 and self.dv > 0):
            raise ValueError("Invalid zero column or calibration")

    @property
    def shapes(self):
        return {
            "ra": (self.ranges, self.angles),
            "rd": (self.ranges, self.doppler),
            "ad": (self.angles, self.doppler),
        }

    @property
    def rows(self):
        return self.ranges - self.first

    def register(self, x, view):
        if view == "ra":
            return x[..., 1 : self.rows + 1, :].flip(-2)
        if view == "rd":
            return x[..., self.first :, :]
        if view == "ad":
            return x.flip(-2)
        raise ValueError(view)

    def restore(self, common, original, view):
        out = original.clone()
        if view == "ra":
            out[..., 1 : self.rows + 1, :] = common.flip(-2)
        elif view == "rd":
            out[..., self.first :, :] = common
        else:
            raise ValueError(view)
        return out


VARIANTS = {
    "full": (True, True, True, "shared"),
    "local": (False, False, False, "off"),
    "similarity": (True, False, False, "off"),
    "ad_rank": (True, True, False, "off"),
    "ad_embedding": (True, False, True, "off"),
    "tri_view": (True, True, True, "off"),
    "motion_only": (False, False, False, "shared"),
    "center": (True, True, True, "center"),
    "static": (True, True, True, "off"),
    "reversed": (True, True, True, "reversed"),
    "fixed_range": (True, True, True, "fixed_range"),
    "independent": (True, True, True, "independent"),
}


@dataclass(frozen=True)
class Config:
    grid: Grid = field(default_factory=Grid)
    protocol: str = "carrada"
    variant: str = "full"
    tau: float = 0.15
    lambda_a: float = 2.0
    lambda_m: float = 2.0
    rho: float = 0.02
    epsilon_s: float = 1e-6
    lambda_b: float = 0.5
    lambda_t: float = 0.1
    block: int = 8
    epochs: int = 300
    accumulate: int = 6
    lr: float = 1e-4
    decay_every: int = 20
    decay: float = 0.9
    seed: int = 42
    signals: str = "processed"

    def __post_init__(self):
        if self.signals not in ("processed", "raw"):
            raise ValueError("Choose raw or processed")
        if self.protocol not in ("carrada", "carrada-rac") or self.variant not in VARIANTS:
            raise ValueError("Unrecognized protocol or model variant")
        if (
            min(
                self.tau,
                self.block,
                self.epochs,
                self.accumulate,
                self.lr,
                self.decay_every,
                self.decay,
            )
            <= 0
        ):
            raise ValueError("Invalid training or block settings")
        if (
            min(
                self.lambda_a, self.lambda_m, self.rho, self.epsilon_s, self.lambda_b, self.lambda_t
            )
            < 0
        ):
            raise ValueError("Negative loss weight, tolerance or margin")

    @classmethod
    def from_dict(cls, obj):
        obj = dict(obj)
        return cls(grid=Grid(**obj.pop("grid", {})), **obj)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
