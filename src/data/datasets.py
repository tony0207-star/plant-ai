from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder


class CsvImageDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        image_root: str,
        split: str,
        transform=None,
        path_col: str = "image_path",
        label_col: str = "label",
        split_col: str = "split",
        class_to_idx: Optional[Dict[str, int]] = None,
    ) -> None:
        self.df = pd.read_csv(csv_path)
        if split_col in self.df.columns:
            self.df = self.df[self.df[split_col] == split].reset_index(drop=True)

        self.image_root = Path(image_root)
        self.transform = transform
        self.path_col = path_col
        self.label_col = label_col

        if class_to_idx is None:
            classes = sorted(self.df[label_col].astype(str).unique().tolist())
            self.class_to_idx = {name: idx for idx, name in enumerate(classes)}
        else:
            self.class_to_idx = class_to_idx

        self.targets: List[int] = [self.class_to_idx[str(v)] for v in self.df[label_col].tolist()]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image_path = self.image_root / str(row[self.path_col])
        image = Image.open(image_path).convert("RGB")
        target = self.class_to_idx[str(row[self.label_col])]

        if self.transform is not None:
            image = self.transform(image)
        return image, target


def _build_csv_class_map(data_cfg: Dict) -> Dict[str, int]:
    csv_path = data_cfg["csv_path"]
    label_col = data_cfg.get("label_col", "label")
    df = pd.read_csv(csv_path)
    classes = sorted(df[label_col].astype(str).unique().tolist())
    return {name: idx for idx, name in enumerate(classes)}


def build_datasets(data_cfg: Dict, train_transform, eval_transform):
    data_format = data_cfg.get("format", "imagefolder").lower()

    if data_format == "imagefolder":
        train_ds = ImageFolder(root=data_cfg["train_dir"], transform=train_transform)
        val_ds = ImageFolder(root=data_cfg["val_dir"], transform=eval_transform)
        class_to_idx = train_ds.class_to_idx
        return train_ds, val_ds, class_to_idx

    if data_format == "csv":
        class_to_idx = _build_csv_class_map(data_cfg)
        common_kwargs = dict(
            csv_path=data_cfg["csv_path"],
            image_root=data_cfg["image_root"],
            path_col=data_cfg.get("path_col", "image_path"),
            label_col=data_cfg.get("label_col", "label"),
            split_col=data_cfg.get("split_col", "split"),
            class_to_idx=class_to_idx,
        )
        train_ds = CsvImageDataset(split="train", transform=train_transform, **common_kwargs)
        val_ds = CsvImageDataset(split="val", transform=eval_transform, **common_kwargs)
        return train_ds, val_ds, class_to_idx

    raise ValueError(f"Unsupported data.format: {data_format}")
