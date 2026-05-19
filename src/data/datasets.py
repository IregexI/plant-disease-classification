from __future__ import annotations
from pathlib import Path
import torch
from torch.utils.data import DataLoader, random_split, Dataset
from PIL import Image
import numpy as np


class SimpleImageFolder(Dataset):
    def __init__(self, root: str | Path, image_size: int = 224, augment: bool = False):
        self.root = Path(root)
        self.image_size = image_size
        self.augment = augment
        self.classes = sorted([p.name for p in self.root.iterdir() if p.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples = []
        for c in self.classes:
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
                self.samples.extend([(p, self.class_to_idx[c]) for p in (self.root / c).glob(ext)])
        if not self.samples:
            raise ValueError(f"No images found under {self.root}. Expected root/class_name/*.jpg")
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB").resize((self.image_size, self.image_size))
        if self.augment and torch.rand(()) < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        arr = np.asarray(img).astype("float32") / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
        return (x - mean) / std, label


class RandomImageDataset(Dataset):
    def __init__(self, size: int, image_size: int, num_classes: int, seed: int = 42):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.rand(size, 3, image_size, image_size, generator=g)
        self.y = torch.randint(0, num_classes, (size,), generator=g)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.x[idx], int(self.y[idx])


def get_imagefolder_loaders(data_dir: str, image_size: int, batch_size: int, val_ratio: float, test_ratio: float, num_workers: int, seed: int):
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset folder not found: {data_path}. Expected ImageFolder format: data_dir/class_name/*.jpg")
    full_eval = SimpleImageFolder(data_path, image_size=image_size, augment=False)
    n = len(full_eval)
    test_n = max(1, int(n * test_ratio))
    val_n = max(1, int(n * val_ratio))
    train_n = n - val_n - test_n
    if train_n < 1:
        raise ValueError("Dataset is too small for requested split ratios.")
    train_ds, val_ds, test_ds = random_split(full_eval, [train_n, val_n, test_n], generator=torch.Generator().manual_seed(seed))
    full_train = SimpleImageFolder(data_path, image_size=image_size, augment=True)
    train_ds.dataset = full_train
    return {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    }, full_eval.classes


def get_fake_loaders(image_size: int = 64, batch_size: int = 8, num_classes: int = 3, seed: int = 42):
    ds = RandomImageDataset(size=15, image_size=image_size, num_classes=num_classes, seed=seed)
    train_ds, val_ds, test_ds = random_split(ds, [9, 3, 3], generator=torch.Generator().manual_seed(seed))
    return {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False),
    }, [f"class_{i}" for i in range(num_classes)]
