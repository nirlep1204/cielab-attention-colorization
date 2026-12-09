"""Checkpoint persistence, restoration, and historical V1 write protection."""

import os
import random
from pathlib import Path
from typing import Any, Optional
import numpy as np
import torch


PROTECTED_V1_NAMES = {
    "latest.pth",
    "best_generator.pth",
    "epoch10_generator.pth",
}


def capture_rng_state() -> dict[str, Any]:
    """Capture all random number generator states across Python, NumPy, and PyTorch (CPU + CUDA)."""
    return {
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore all random number generator states if present in checkpoint dictionary."""
    if "torch_rng_state" in state and state["torch_rng_state"] is not None:
        torch.set_rng_state(state["torch_rng_state"])
    if "cuda_rng_state" in state and state["cuda_rng_state"] is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        except Exception:
            pass
    if "numpy_rng_state" in state and state["numpy_rng_state"] is not None:
        np.random.set_state(state["numpy_rng_state"])
    if "python_rng_state" in state and state["python_rng_state"] is not None:
        random.setstate(state["python_rng_state"])


def assert_not_v1_path(path: str | os.PathLike) -> None:
    """Strictly prevent overwriting or deleting historical V1 checkpoints."""
    p = Path(path).resolve()
    path_str = str(p).lower().replace("\\", "/")

    if "historical_v1" in path_str or "v1_checkpoint" in path_str:
        raise PermissionError(
            f"Write rejected: Cannot modify protected historical directory: {path}"
        )

    if p.name.lower() in PROTECTED_V1_NAMES and "checkpoints" in path_str:
        if "v2" not in path_str and "exp_" not in path_str:
            raise PermissionError(
                f"Write rejected: Cannot overwrite historical V1 checkpoint: {path}"
            )


def save_checkpoint(state: dict[str, Any], path: str | os.PathLike) -> None:
    """Atomically save checkpoint, automatically appending RNG states if not provided."""
    assert_not_v1_path(path)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    # Attach RNG states if not explicitly provided
    if "torch_rng_state" not in state:
        state.update(capture_rng_state())

    temp_path = p.parent / f"{p.name}.tmp"
    torch.save(state, temp_path)
    if temp_path.exists():
        temp_path.replace(p)


def load_checkpoint(
    path: str | os.PathLike,
    generator: Optional[torch.nn.Module] = None,
    discriminator: Optional[torch.nn.Module] = None,
    optimizer_g: Optional[torch.optim.Optimizer] = None,
    optimizer_d: Optional[torch.optim.Optimizer] = None,
    scheduler_g: Optional[Any] = None,
    scheduler_d: Optional[Any] = None,
    scaler_g: Optional[Any] = None,
    scaler_d: Optional[Any] = None,
    restore_rng: bool = True,
    device: Optional[torch.device] = None,
) -> dict[str, Any]:
    """Load checkpoint weights and training state safely without cross-over overwrites."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {path}")

    dev = device or torch.device("cpu")
    try:
        checkpoint = torch.load(p, map_location=dev, weights_only=False)
    except TypeError:
        checkpoint = torch.load(p, map_location=dev)

    # 1. Load Generator weights (only if generator is explicitly provided)
    if generator is not None:
        if "generator_state_dict" in checkpoint:
            generator.load_state_dict(checkpoint["generator_state_dict"])
        elif "model_state_dict" in checkpoint:
            generator.load_state_dict(checkpoint["model_state_dict"])
        elif "state" in checkpoint:
            generator.load_state_dict(checkpoint["state"])
        elif isinstance(checkpoint, dict) and not any(k.startswith("epoch") or "discriminator" in k for k in checkpoint.keys()):
            generator.load_state_dict(checkpoint)
        else:
            print(f"[Checkpoint] Note: No generator weights found in {path}; generator weights unchanged.")

    # 2. Load Discriminator weights (only if discriminator is explicitly provided)
    if discriminator is not None:
        if "discriminator_state_dict" in checkpoint:
            discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
        elif "model_D_state_dict" in checkpoint:
            discriminator.load_state_dict(checkpoint["model_D_state_dict"])
        else:
            print(f"[Checkpoint] Note: No discriminator weights found in {path}; discriminator weights unchanged.")

    # 3. Load Optimizers
    if optimizer_g is not None:
        if "optimizer_g_state_dict" in checkpoint:
            optimizer_g.load_state_dict(checkpoint["optimizer_g_state_dict"])
        elif "optimizer_G_state_dict" in checkpoint:
            optimizer_g.load_state_dict(checkpoint["optimizer_G_state_dict"])

    if optimizer_d is not None:
        if "optimizer_d_state_dict" in checkpoint:
            optimizer_d.load_state_dict(checkpoint["optimizer_d_state_dict"])
        elif "optimizer_D_state_dict" in checkpoint:
            optimizer_d.load_state_dict(checkpoint["optimizer_D_state_dict"])

    # 4. Load Schedulers
    if scheduler_g is not None and "scheduler_g_state_dict" in checkpoint and checkpoint["scheduler_g_state_dict"] is not None:
        scheduler_g.load_state_dict(checkpoint["scheduler_g_state_dict"])

    if scheduler_d is not None and "scheduler_d_state_dict" in checkpoint and checkpoint["scheduler_d_state_dict"] is not None:
        scheduler_d.load_state_dict(checkpoint["scheduler_d_state_dict"])

    # 5. Load Scalers
    if scaler_g is not None and "scaler_g_state_dict" in checkpoint and checkpoint["scaler_g_state_dict"] is not None:
        scaler_g.load_state_dict(checkpoint["scaler_g_state_dict"])

    if scaler_d is not None and "scaler_d_state_dict" in checkpoint and checkpoint["scaler_d_state_dict"] is not None:
        scaler_d.load_state_dict(checkpoint["scaler_d_state_dict"])

    # 6. Restore RNG
    if restore_rng:
        restore_rng_state(checkpoint)

    return checkpoint
