import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

import config
from src.model import SignCNN
from src.dataset import SignDataset, get_eval_transform
from src.utils import save_confusion_matrix


def evaluate(checkpoint_path: str = config.BEST_CHECKPOINT) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SignCNN().to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded checkpoint: {checkpoint_path}  (epoch {ckpt.get('epoch', '?')})")

    test_ds     = SignDataset(config.TEST_DIR, transform=get_eval_transform())
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE,
                             shuffle=False, num_workers=config.NUM_WORKERS)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            preds  = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc = (all_preds == all_labels).mean()
    print(f"\nTest accuracy: {acc:.4f}  ({(all_preds == all_labels).sum()}/{len(all_labels)})")

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds,
                                 target_names=config.CLASSES))

    cm = confusion_matrix(all_labels, all_preds)
    save_confusion_matrix(cm, config.CLASSES,
                          save_path=os.path.join(config.BASE_DIR, "confusion_matrix.png"))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=config.BEST_CHECKPOINT,
                        help="Path to .pth checkpoint file")
    args = parser.parse_args()
    evaluate(args.checkpoint)
