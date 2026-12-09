"""Hardware detection, memory reporting, and resource management."""

import os
import torch


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_gpu_ram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    props = torch.cuda.get_device_properties(0)
    return float(props.total_memory / (1024 ** 3))


def memory_summary() -> dict:
    if not torch.cuda.is_available():
        return {
            "device": "cpu",
            "cuda_available": False,
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "max_allocated_mb": 0.0,
            "total_gb": 0.0,
        }
    return {
        "device": torch.cuda.get_device_name(0),
        "cuda_available": True,
        "allocated_mb": round(torch.cuda.memory_allocated() / (1024 ** 2), 2),
        "reserved_mb": round(torch.cuda.memory_reserved() / (1024 ** 2), 2),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
        "total_gb": round(get_gpu_ram_gb(), 2),
    }


def clear_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
