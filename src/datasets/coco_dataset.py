"""PyTorch Dataset for CIELAB Image Colorization on COCO."""

import os
from pathlib import Path
from typing import Sequence
import numpy as np
from PIL import Image
from skimage.color import rgb2lab
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from src.datasets.splits import list_jpg_paths


class ColorizationDataset(Dataset):
    """Dataset producing normalized CIELAB (L, ab) tensor pairs."""

    def __init__(
        self,
        source: str | os.PathLike | Sequence[str],
        training: bool = True,
        image_size: int = 256,
        resize_size: int = 286,
    ):
        if isinstance(source, (str, os.PathLike)):
            self.image_paths = list_jpg_paths(source)
        else:
            self.image_paths = list(source)

        self.training = training
        self.image_size = image_size

        if training:
            self.transform = transforms.Compose([
                transforms.Resize(resize_size),
                transforms.RandomCrop(image_size),
                transforms.RandomHorizontalFlip(),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(resize_size),
                transforms.CenterCrop(image_size),
            ])

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        path = self.image_paths[idx]
        image = Image.open(path).convert("RGB")
        image = self.transform(image)

        image_np = np.asarray(image)
        lab = rgb2lab(image_np).astype(np.float32)

        L = lab[:, :, 0:1] / 50.0 - 1.0
        ab = lab[:, :, 1:3] / 128.0

        L_tensor = torch.from_numpy(L).permute(2, 0, 1).float()
        ab_tensor = torch.from_numpy(ab).permute(2, 0, 1).float()

        return {
            "L": L_tensor,
            "ab": ab_tensor,
            "path": str(path),
        }
