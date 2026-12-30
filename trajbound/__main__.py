import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .backbone import parameter_counts
from .config import VARIANTS, Config
from .data import Windows
from .diagnostics import bounds, export_window, read_window
from .engine import load_model, save_maps, set_seed, test_checkpoint, train
from .geometry import valid_lags
from .model import TrajBound


def device_of(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    return torch.device(name)


def describe(model):
    counts = parameter_counts(model)
    total = sum(counts.values())
    return {"trainable": total, "millions": f"{total / 1e6:.2f} M", "modules": counts}


@torch.inference_mode()
def benchmark(device, checkpoint, window, warmup, repeats):
    if warmup < 0 or repeats <= 0:
        raise ValueError("Invalid iteration count")
    model = load_model(checkpoint, device)
    x, t = read_window(window, model.cfg, device)
    cuda = device.type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        model(x, t)
    sync()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(x, t)
        sync()
        times.append((time.perf_counter() - start) * 1000)
    return dict(
        describe(model),
        device=torch.cuda.get_device_name(device) if cuda else "cpu",
        median_ms=float(np.median(times)),
        p90_ms=float(np.percentile(times, 90)),
        peak_allocated_MiB=torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None,
        warmup=warmup,
        repeats=repeats,
        input=str(window),
        valid_timestamp_lags=len(valid_lags(t[0].tolist())),
    )


def inspect_data(cfg, root):
    stats = {}
    for split in ("train", "val", "test"):
        ds = Windows(root, split, cfg)
        first = ds[0]
        counts = [
            len(valid_lags([ds.times[s][i] for i in range(k - 4, k + 1)])) for s, k in ds.windows
        ]
        stats[split] = {
            "sequences": len(ds.frames),
            "windows": len(ds),
            "no_valid_timestamps": counts.count(0),
            "incomplete_history": sum(n < 4 for n in counts),
            "first_shapes": {k: list(v.shape) for k, v in first["maps"].items()},
        }
    return stats


def cli():
    parser = argparse.ArgumentParser(
        description="Trajectory bounds for multiview radar semantic segmentation"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in [
        "params",
        "check-data",
        "export",
        "bounds",
        "train",
        "evaluate",
        "predict",
        "benchmark",
    ]:
        sub = commands.add_parser(name)
        if name not in ("params", "check-data", "export"):
            sub.add_argument("--device", default="auto")
        if name in ("train", "check-data", "export", "bounds"):
            sub.add_argument("--config", type=Path)
        if name in ("train", "evaluate", "check-data", "export"):
            sub.add_argument("--data", required=True, type=Path)
        if name == "train":
            sub.add_argument("--run", type=Path, required=True)
        if name in ("train", "evaluate"):
            sub.add_argument("--workers", type=int, default=0)
        if name in ("evaluate", "predict", "benchmark"):
            sub.add_argument("--checkpoint", type=Path, required=True)
        if name in ("evaluate", "predict"):
            sub.add_argument(
                "--rule", choices=("shared", "local", "direct", "nominal"), default="shared"
            )
            sub.add_argument("--variant", choices=list(VARIANTS))
        if name == "export":
            sub.add_argument("--split", choices=("train", "val", "test"), default="test")
            sub.add_argument("--index", type=int, default=0)
            sub.add_argument("--output", required=True, type=Path)
        if name in ("bounds", "predict", "benchmark"):
            sub.add_argument("--input", required=True, type=Path)
        if name == "bounds":
            sub.add_argument("--output", type=Path)
            sub.add_argument("--cell", type=int, nargs=3, metavar=("R", "A", "D"))
        if name == "train":
            sub.add_argument("--resume", action="store_true")
            sub.add_argument("--variant", choices=list(VARIANTS))
            sub.add_argument("--epochs", type=int)
            sub.add_argument("--no-margin", action="store_true")
        if name == "evaluate":
            sub.add_argument("--split", choices=("val", "test"), default="test")
            sub.add_argument(
                "--instances", type=Path, help="Matching frame-oriented dense annotation JSON"
            )
            sub.add_argument("--dump", type=Path)
            sub.add_argument("--report", type=Path)
        if name == "predict":
            sub.add_argument("--output", required=True, type=Path)
        if name == "benchmark":
            sub.add_argument("--warmup", type=int, default=3)
            sub.add_argument("--repeats", type=int, default=10)
    a = parser.parse_args()
    cmd = a.command
    device = device_of(getattr(a, "device", "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    cfg = Config.load(a.config) if getattr(a, "config", None) else Config()
    set_seed(cfg.seed)
    if cmd == "params":
        res = describe(TrajBound())
    elif cmd == "benchmark":
        res = benchmark(device, a.checkpoint, a.input, a.warmup, a.repeats)
    elif cmd == "check-data":
        res = inspect_data(cfg, a.data)
    elif cmd == "export":
        res = export_window(cfg, a.data, a.split, a.index, a.output)
    elif cmd == "bounds":
        res = bounds(cfg, a.input, device, a.output, a.cell)
    elif cmd == "train":
        if a.resume and not a.config:
            cfg = Config.load(a.run / "config.json")
        cfg = replace(
            cfg,
            variant=a.variant or cfg.variant,
            epochs=a.epochs if a.epochs is not None else cfg.epochs,
            lambda_t=0.0 if a.no_margin else cfg.lambda_t,
        )
        best = train(cfg, a.data, a.run, device, a.workers, a.resume)
        res = {"best_checkpoint": str(best)}
    elif cmd == "evaluate":
        res = test_checkpoint(
            a.checkpoint,
            a.data,
            device,
            a.split,
            a.workers,
            rule=a.rule,
            variant=a.variant,
            dump=a.dump,
            instances=a.instances,
        )
        if a.report:
            a.report.parent.mkdir(parents=True, exist_ok=True)
            a.report.write_text(json.dumps(res, indent=2))
    elif cmd == "predict":
        if a.output.suffix != ".npz":
            parser.error("Use an .npz output")
        model = load_model(a.checkpoint, device)
        x, t = read_window(a.input, model.cfg, device)
        with torch.inference_mode():
            out = model(x, t, rule=a.rule, variant=a.variant)
        save_maps(a.output, out)
        res = {"output": str(a.output), "valid_timestamp_lags": len(valid_lags(t[0].tolist()))}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    cli()
