"""Small, dependency-free helpers shared by every part."""

import dataclasses
import json
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from common.paths import METRICS, SMOKE


# ---------------------------------------------------------------- reproducibility / device
def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"


def amp_ctx(device: torch.device):
    """fp16 autocast on CUDA (T4/P100 have no fast bf16); no-op on CPU."""
    return torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda")


def smoke(cfg, **overrides):
    """Return cfg unchanged, or with tiny settings when A04_SMOKE=1 (tests only)."""
    return dataclasses.replace(cfg, **overrides) if SMOKE else cfg


# ---------------------------------------------------------------- models / checkpoints
def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_ckpt(state: dict, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_ckpt(path: Path, device="cpu") -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Train the model or download the weights (see README).")
    return torch.load(path, map_location=device, weights_only=False)


# ---------------------------------------------------------------- metrics / logging
def write_json(obj, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def update_metrics(part: str, **values) -> None:
    """Merge values into results/metrics/<part>.json (source for every report table)."""
    path = METRICS / f"{part}.json"
    data = read_json(path) if path.exists() else {}
    data.update(values)
    write_json(data, path)


class EpochLog:
    """Per-epoch metric rows, printed and persisted as JSON after every epoch."""

    def __init__(self, path: Path):
        self.path, self.rows = Path(path), []

    def add(self, **row) -> None:
        self.rows.append(row)
        print(" | ".join(f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        write_json(self.rows, self.path)


@contextmanager
def timer():
    """Usage: with timer() as t: ...;  t['minutes'] afterwards."""
    out = {}
    t0 = time.perf_counter()
    yield out
    out["minutes"] = round((time.perf_counter() - t0) / 60, 2)
    out["gpu"] = gpu_name()
