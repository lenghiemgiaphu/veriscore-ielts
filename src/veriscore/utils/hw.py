"""Hardware detection: device, VRAM, mixed precision and GBDT GPU backends."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np


@dataclass(frozen=True)
class HardwareInfo:
    device: str
    device_name: str
    vram_gb: float
    bf16: bool
    precision: str


def detect_hardware(device: str = "auto", precision: str = "auto") -> HardwareInfo:
    """Resolve device and precision. Unavailable requests raise instead of degrading silently."""
    try:
        import torch
    except ImportError:
        if device not in ("auto", "cpu"):
            raise RuntimeError(f"device={device!r} requested but torch is not installed") from None
        return HardwareInfo("cpu", "cpu", 0.0, False, "fp32")

    has_cuda = torch.cuda.is_available()
    mps = getattr(torch.backends, "mps", None)
    has_mps = bool(mps and mps.is_available())
    if device == "auto":
        device = "cuda" if has_cuda else "mps" if has_mps else "cpu"
    elif (device == "cuda" and not has_cuda) or (device == "mps" and not has_mps):
        raise RuntimeError(f"device={device!r} requested but not available")

    name, vram, bf16 = device, 0.0, False
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        name, vram = props.name, props.total_memory / 1024**3
        # is_bf16_supported() also accepts GPUs that only emulate bf16. On a T4 a bf16 matrix
        # product took about nine times as long as fp16, so only native support counts.
        bf16 = props.major >= 8
    if precision == "auto":
        precision = ("bf16" if bf16 else "fp16") if device == "cuda" else "fp32"
    elif precision == "bf16" and not bf16:
        raise RuntimeError("bf16 requested but not supported on this device")
    elif precision == "fp16" and device != "cuda":
        raise RuntimeError("fp16 requires CUDA")
    return HardwareInfo(device, name, round(vram, 2), bf16, precision)


@cache
def gbdt_gpu_available(library: str) -> bool:
    """Probe GPU training with a tiny fit. False means the caller should use CPU."""
    if library not in ("lightgbm", "xgboost", "catboost"):
        raise ValueError(f"unknown library: {library}")
    rng = np.random.default_rng(0)
    x, y = rng.random((64, 4)), rng.random(64)
    try:
        if library == "lightgbm":
            import lightgbm as lgb

            lgb.train(
                {"objective": "regression", "device_type": "gpu", "verbosity": -1},
                lgb.Dataset(x, y),
                num_boost_round=1,
            )
        elif library == "xgboost":
            import xgboost as xgb

            if not xgb.build_info().get("USE_CUDA", False):
                return False
            import torch

            if not torch.cuda.is_available():
                return False
            xgb.train({"device": "cuda", "tree_method": "hist"}, xgb.DMatrix(x, y), 1)
        else:
            from catboost import CatBoostRegressor

            CatBoostRegressor(
                iterations=1, task_type="GPU", verbose=False, allow_writing_files=False
            ).fit(x, y)
    except Exception:  # each library raises its own error types
        return False
    return True
