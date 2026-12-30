import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import Windows
from .loss import objective
from .metrics import Instances, Scores
from .model import VIEWS, TrajBound


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _loader(data, device, workers, shuffle=False, seed=0):
    return DataLoader(
        data,
        batch_size=1,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
    )


def _move(batch, device):
    def transfer(xs):
        return {k: t.to(device, non_blocking=True) for k, t in xs.items()}

    return transfer(batch["maps"]), batch["stamps"], transfer(batch["labels"])


def train_epoch(model, opt, loader, device):
    model.train()
    n = len(loader)
    step = model.cfg.accumulate
    totals = {}
    opt.zero_grad(set_to_none=True)
    for idx, batch in enumerate(loader):
        maps, t, y = _move(batch, device)
        output = model(maps, t, y)
        loss, parts = objective(output, y, model.cfg)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite objective at {idx}")
        count = min(step, n - idx // step * step)
        (loss / count).backward()
        for name, val in parts.items():
            totals[name] = totals.get(name, 0.0) + val.detach()
        if (idx + 1) % step == 0 or idx + 1 == n:
            opt.step()
            opt.zero_grad(set_to_none=True)
    return {k: float(v) / n for k, v in totals.items()}


def save_maps(path, out):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for view in VIEWS:
        for key, x in out[view].items():
            arrays[view + "_" + key] = x[0].detach().cpu().numpy()
        arrays[view + "_class"] = arrays[view + "_prob"].argmax(0).astype(np.uint8)
    np.savez_compressed(path, **arrays)


@torch.inference_mode()
def evaluate(model, loader, device, *, rule="shared", variant=None, dump=None, instances=None):
    model.eval()
    scores = Scores()
    diagnostics = None
    if instances is not None:
        diagnostics = Instances(json.loads(Path(instances).read_text()), model.cfg.grid)
    for batch in loader:
        maps, t, y = _move(batch, device)
        out = model(maps, t, rule=rule, variant=variant)
        scores.update(out, y)
        seq = batch["sequence"][0]
        frame = batch["frame"][0]
        if diagnostics:
            diagnostics.update(seq, frame, t[0].numpy(), out, y)
        if dump:
            save_maps(Path(dump) / seq / (frame + ".npz"), out)
    result = scores.result()
    result.update(
        windows=len(loader.dataset),
        protocol=model.cfg.protocol,
        variant=variant or model.cfg.variant,
        rule=rule,
    )
    if diagnostics:
        result["instances"] = diagnostics.result()
    return result


def write_checkpoint(path, record):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    torch.save(record, temp)
    temp.replace(path)


def load_model(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = TrajBound(Config.from_dict(state["config"]))
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def train(cfg, root, run, device, workers=0, resume=False):
    run = Path(run)
    file = run / "last.pt"
    if not resume and run.exists() and any(run.iterdir()):
        raise FileExistsError(f"Nonempty run: {run}. Use another directory or --resume.")
    run.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    data = Windows(root, "train", cfg)
    val = _loader(Windows(root, "val", cfg), device, workers)
    model = TrajBound(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=cfg.decay_every, gamma=cfg.decay)
    best = -1.0
    start = 0
    if resume:
        record = torch.load(file, map_location="cpu", weights_only=True)
        saved = dict(record["config"])
        if saved["epochs"] > cfg.epochs:
            raise ValueError("Cannot shorten the run when resuming")
        saved["epochs"] = cfg.epochs
        if saved != asdict(cfg):
            raise ValueError("Resume requires the same config except the final epoch")
        model.load_state_dict(record["model"])
        opt.load_state_dict(record["optimizer"])
        sched.load_state_dict(record["schedule"])
        start, best = record["epoch"], record["best"]
        if not (run / "best.pt").exists():
            raise FileNotFoundError(run / "best.pt")
    (run / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    for epoch in range(start, cfg.epochs):
        lr = opt.param_groups[0]["lr"]
        loader = _loader(data, device, workers, True, cfg.seed + epoch)
        parts = train_epoch(model, opt, loader, device)
        stats = evaluate(model, val, device)
        sched.step()
        better = stats["mIoU"] > best
        best = max(best, stats["mIoU"])
        info = {
            "epoch": epoch + 1,
            "lr": lr,
            "train_windows": len(data),
            "loss": sum(parts.values()),
            "terms": parts,
            "validation": stats,
            "best": best,
        }
        record = {
            "config": asdict(cfg),
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "best": best,
        }
        if better:
            write_checkpoint(run / "best.pt", record)
        write_checkpoint(
            file, dict(record, optimizer=opt.state_dict(), schedule=sched.state_dict())
        )
        with (run / "history.jsonl").open("a") as f:
            f.write(json.dumps(info) + "\n")
        print(
            f"Epoch {epoch + 1}/{cfg.epochs}  loss={info['loss']:.5f}  val_mIoU={stats['mIoU']:.4f}%  best={best:.4f}%",
            flush=True,
        )
    return run / "best.pt"


def test_checkpoint(checkpoint, root, device, split="test", workers=0, **kwargs):
    model = load_model(checkpoint, device)
    loader = _loader(Windows(root, split, model.cfg), device, workers)
    return evaluate(model, loader, device, **kwargs)
