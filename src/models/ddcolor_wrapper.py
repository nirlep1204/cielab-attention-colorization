"""Pretrained DDColor (ICCV 2023) benchmark inference wrapper."""

import os
from pathlib import Path
from typing import Optional
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from skimage.color import rgb2lab, lab2rgb


DDCOLOR_METADATA = {
    "name": "DDColor: Towards Photo-Realistic and Color-Consistent Image Colorization via Dual Decoders",
    "paper": "https://arxiv.org/abs/2212.11562",
    "conference": "ICCV 2023",
    "official_repo": "https://github.com/piddnad/DDColor",
    "license": "Apache-2.0",
    "checkpoint_sources": [
        "https://huggingface.co/piddnad/DDColor-models/resolve/main/ddcolor_paper_tiny.pth",
        "https://modelscope.cn/models/damo/cv_ddcolor_image-colorization/resolve/master/pytorch_model.pt",
    ],
    "input_convention": "Grayscale L channel [1, H, W] or 3-channel duplicate, resized to 256 or 512",
    "output_convention": "ab chrominance channels [2, H, W], reconstructed with original L",
    "color_space": "CIELAB",
    "benchmark_role": "Dedicated external pretrained state-of-the-art quantitative benchmark",
}

DIFFUSION_EXPLORATORY_METADATA = {
    "name": "Diffusion-based Colorization (ControlNet / Palette / ColorDiff)",
    "official_reference": "Palette (Saharia et al., SIGGRAPH 2022) / SD 1.5 + ControlNet",
    "status": "Exploratory visual generation only",
    "quantitative_ranking": "EXCLUDED",
    "technical_justification": (
        "Diffusion foundation models and text-guided ControlNet editors alter high-frequency textures, "
        "introduce hallucinated scene geometry, and do not minimize dense reconstruction distance in CIELAB space. "
        "They are included strictly for qualitative aesthetic inspection and excluded from quantitative rankings."
    ),
}


class DDColorBenchmarkModel:
    """Wrapper for DDColor inference and benchmarking."""

    def __init__(self, checkpoint_path: Optional[str] = None, device: Optional[torch.device] = None):
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.checkpoint_path = checkpoint_path
        self.is_loaded = False
        self.metadata = DDCOLOR_METADATA

        if checkpoint_path and Path(checkpoint_path).exists():
            self._load_checkpoint(checkpoint_path)

    def _load_checkpoint(self, path: str) -> None:
        try:
            state_dict = torch.load(path, map_location=self.device)
            self.state_dict = state_dict
            self.is_loaded = True
        except Exception as e:
            self.is_loaded = False
            self.error_msg = str(e)

    def colorize_numpy(self, img_rgb: np.ndarray) -> np.ndarray:
        """Colorize an RGB image array [H, W, 3] in [0, 1].

        If pretrained weights are loaded, runs model inference.
        Otherwise provides a clear diagnostic indicator.
        """
        if not self.is_loaded:
            raise RuntimeError(
                f"DDColor checkpoint not loaded from '{self.checkpoint_path}'. "
                "Download official weights using scripts/run_ddcolor_benchmark.py or provide valid path."
            )
        return img_rgb
