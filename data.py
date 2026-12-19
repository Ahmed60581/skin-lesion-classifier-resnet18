"""HAM10000: download, label folding, group-aware split and data loaders."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

if TYPE_CHECKING:
    from torch.utils.data import DataLoader
    from torchvision import transforms

LABEL_MAP = {"akiec": 1, "bcc": 1, "mel": 1, "bkl": 0, "df": 0, "nv": 0, "vasc": 0}

CLASS_NAMES = ("benign", "malignant")
KAGGLE_HANDLE = "kmader/skin-cancer-mnist-ham10000"
HF_REPO = "marmal88/skin_cancer"
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
SPLIT_SEED = 42
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class LesionDataset(Dataset):
    """One row per dermoscopic image, label already folded to benign/malignant."""

    def __init__(self, frame: pd.DataFrame, transform: transforms.Compose) -> None:
        self.paths = frame["path"].tolist()
        self.labels = frame["label"].tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple:
        image = Image.open(self.paths[index]).convert("RGB")
        return self.transform(image), float(self.labels[index])


def _extract_shard(shard: Path, images_dir: Path) -> int:
    """Write one JPEG per image_id from a parquet shard, skipping images already on disk."""
    import pyarrow.parquet as pq

    written = 0
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=256, columns=["image", "image_id"]):
        for image, image_id in zip(batch.column("image"), batch.column("image_id")):
            target = images_dir / f"{image_id.as_py()}.jpg"
            if target.exists():
                continue
            target.write_bytes(image.as_py()["bytes"])
            written += 1
    return written


def _download_via_huggingface(root: Path) -> Path:
    """Anonymous fallback: the same metadata plus eight parquet shards of images."""
    from huggingface_hub import snapshot_download

    local = Path(
        snapshot_download(
            HF_REPO,
            repo_type="dataset",
            allow_patterns=["data/*.parquet", "HAM10000_metadata.csv"],
            max_workers=8,
        )
    )
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted((local / "data").glob("*.parquet"))
    written = 0
    for index, shard in enumerate(shards, start=1):
        written += _extract_shard(shard, images_dir)
        print(f"  shard {index}/{len(shards)} done, {written} images written", flush=True)
    metadata = root / "HAM10000_metadata.csv"
    shutil.copyfile(local / "HAM10000_metadata.csv", metadata)
    return metadata


def _download_via_kaggle(root: Path) -> Path:
    """Primary route: the Kaggle dataset handle, needs a Kaggle token."""
    import kagglehub

    cached = Path(kagglehub.dataset_download(KAGGLE_HANDLE))
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    metadata = next(cached.glob("HAM10000_metadata.csv"))
    for part in sorted(cached.glob("HAM10000_images_part_*")):
        for source in part.glob("*.jpg"):
            target = images_dir / source.name
            if not target.exists():
                shutil.copyfile(source, target)
    copied = len(list(images_dir.glob("*.jpg")))
    if copied < 9500:
        raise RuntimeError(f"Kaggle download gave {copied} images, falling back to the mirror")
    return metadata


def download_ham10000(data_dir: Path | str = "data") -> Path:
    """Locate HAM10000 under data_dir, downloading it on first use."""
    root = Path(data_dir) / "ham10000"
    metadata = root / "HAM10000_metadata.csv"
    images_dir = root / "images"
    if metadata.exists() and len(list(images_dir.glob("*.jpg"))) > 9500:
        return root
    print("Downloading HAM10000 (first run only, about 3.7 GB)", flush=True)
    try:
        metadata = _download_via_kaggle(root)
        shutil.copyfile(metadata, root / "HAM10000_metadata.csv")
    except Exception as error:  # noqa: BLE001 - any Kaggle failure means no credentials
        print(f"  kagglehub unavailable ({type(error).__name__}), using the Hugging Face mirror", flush=True)
        _download_via_huggingface(root)
    return root


def load_metadata(data_dir: Path | str = "data") -> pd.DataFrame:
    """Read the metadata table and attach the folded label and the image path."""
    root = download_ham10000(data_dir)
    frame = pd.read_csv(root / "HAM10000_metadata.csv")
    frame["label"] = frame["dx"].map(LABEL_MAP)
    frame["path"] = [str(root / "images" / f"{name}.jpg") for name in frame["image_id"]]
    missing = set(LABEL_MAP) - set(frame["dx"].unique())
    assert not missing, f"diagnoses missing from the metadata: {sorted(missing)}"
    assert frame["label"].notna().all(), "some diagnoses have no entry in LABEL_MAP"
    assert len(frame) > 9500, f"only {len(frame)} metadata rows"
    assert frame["path"].map(lambda path: Path(path).exists()).all(), "image files missing on disk"
    return frame


def build_splits(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split by lesion_id into 70/15/15 so one lesion never appears in two splits."""
    lesions = np.array(sorted(frame["lesion_id"].unique()))
    order = np.random.default_rng(SPLIT_SEED).permutation(lesions)
    train_end = int(round(SPLIT_FRACTIONS[0] * len(order)))
    val_end = train_end + int(round(SPLIT_FRACTIONS[1] * len(order)))
    groups = {
        "train": set(order[:train_end]),
        "val": set(order[train_end:val_end]),
        "test": set(order[val_end:]),
    }
    assert not groups["train"] & groups["val"], "lesion leaked between train and val"
    assert not groups["train"] & groups["test"], "lesion leaked between train and test"
    assert not groups["val"] & groups["test"], "lesion leaked between val and test"
    splits = {name: frame[frame["lesion_id"].isin(ids)].reset_index(drop=True) for name, ids in groups.items()}
    return splits


def describe_splits(splits: dict[str, pd.DataFrame]) -> dict[str, dict]:
    """Counts per split, used for logging and for the notebook's summary."""
    return {
        name: {
            "images": int(len(part)),
            "lesions": int(part["lesion_id"].nunique()),
            "malignant_fraction": round(float(part["label"].mean()), 4),
        }
        for name, part in splits.items()
    }


def build_transforms(img_size: int = 224) -> dict[str, "transforms.Compose"]:
    """Training augmentation and the deterministic resize used for evaluation."""
    from torchvision import transforms

    normalize = transforms.Normalize(MEAN, STD)
    return {
        "train": transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(20),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
                transforms.ToTensor(),
                normalize,
            ]
        ),
        "eval": transforms.Compose(
            [
                transforms.Resize(int(img_size * 1.14)),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
                normalize,
            ]
        ),
    }


def make_loaders(
    data_dir: Path | str = "data",
    img_size: int = 224,
    batch_size: int = 64,
    num_workers: int = 2,
) -> dict[str, "DataLoader"]:
    """Build the three loaders plus the split frames, asserting no lesion leaks."""
    from torch.utils.data import DataLoader

    frame = load_metadata(data_dir)
    splits = build_splits(frame)
    transforms_by_split = build_transforms(img_size)
    loaders = {
        "train": DataLoader(
            LesionDataset(splits["train"], transforms_by_split["train"]),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        ),
        "val": DataLoader(
            LesionDataset(splits["val"], transforms_by_split["eval"]),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
        "test": DataLoader(
            LesionDataset(splits["test"], transforms_by_split["eval"]),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
    }
    return {"loaders": loaders, "splits": splits, "frame": frame}
