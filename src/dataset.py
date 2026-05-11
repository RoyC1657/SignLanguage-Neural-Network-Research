import os
import shutil
import random
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

import config


# ── Transforms ─────────────────────────────────────────────────────────────────

def get_train_transform():
    return transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=config.FLIP_PROB),
        transforms.RandomRotation(degrees=config.ROTATION_DEGREES),
        transforms.ColorJitter(
            brightness=config.BRIGHTNESS_JITTER,
            contrast=config.CONTRAST_JITTER,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def get_eval_transform():
    return transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


# ── Dataset class ──────────────────────────────────────────────────────────────

class SignDataset(Dataset):
    """
    Loads images from a folder structure:
        root/
          A/  img1.jpg  img2.jpg ...
          B/  ...
    Only folders whose names are in config.CLASSES are included.
    """

    def __init__(self, root: str, transform=None):
        self.transform = transform
        self.samples: list[tuple[str, int]] = []
        self.class_to_idx = {cls: i for i, cls in enumerate(config.CLASSES)}

        root_path = Path(root)
        for cls in config.CLASSES:
            cls_dir = root_path / cls
            if not cls_dir.is_dir():
                continue
            for img_path in cls_dir.iterdir():
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    self.samples.append((str(img_path), self.class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# ── Data preparation (run once) ────────────────────────────────────────────────

def prepare_data(raw_dir: str = config.RAW_DIR,
                 processed_dir: str = config.PROCESSED_DIR,
                 seed: int = config.RANDOM_SEED) -> None:
    """
    Splits raw images into train/val/test under processed_dir.
    Reads from raw_dir (read-only), writes to processed_dir.
    The Kaggle ASL dataset has an 'asl_alphabet_train' subfolder.
    """
    random.seed(seed)

    # The Kaggle zip extracts to asl_alphabet_train/asl_alphabet_train/
    raw_root = Path(raw_dir)
    candidates = [raw_root / "asl_alphabet_train" / "asl_alphabet_train",
                  raw_root / "asl_alphabet_train",
                  raw_root]
    source_root = next((p for p in candidates if p.is_dir()), raw_root)

    splits = {
        "train": config.TRAIN_RATIO,
        "val":   config.VAL_RATIO,
        "test":  config.TEST_RATIO,
    }

    for cls in config.CLASSES:
        src_cls_dir = source_root / cls
        if not src_cls_dir.is_dir():
            print(f"  [warn] class folder not found: {src_cls_dir}")
            continue

        images = [p for p in src_cls_dir.iterdir()
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        random.shuffle(images)

        n = len(images)
        n_train = int(n * config.TRAIN_RATIO)
        n_val   = int(n * config.VAL_RATIO)

        buckets = {
            "train": images[:n_train],
            "val":   images[n_train:n_train + n_val],
            "test":  images[n_train + n_val:],
        }

        for split, files in buckets.items():
            dst_dir = Path(processed_dir) / split / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            for f in files:
                dst = dst_dir / f.name
                if not dst.exists():
                    shutil.copy2(f, dst)

        print(f"  {cls}: {len(buckets['train'])} train | "
              f"{len(buckets['val'])} val | {len(buckets['test'])} test")

    print("Data preparation complete.")


if __name__ == "__main__":
    prepare_data()
