import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from src.model import SignCNN
from src.dataset import SignDataset, get_train_transform, get_eval_transform
from src.utils import plot_loss_curve, plot_accuracy_curve, ensure_dirs


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch_idx, (images, labels) in enumerate(loader):
            images, labels = images.to(device), labels.to(device)

            if train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct    += (logits.argmax(dim=1) == labels).sum().item()
            total      += images.size(0)

            if train and (batch_idx + 1) % config.LOG_INTERVAL == 0:
                print(f"  batch {batch_idx+1}/{len(loader)}  "
                      f"loss={loss.item():.4f}")

    return total_loss / total, correct / total


def train():
    torch.manual_seed(config.RANDOM_SEED)
    ensure_dirs(config.CHECKPOINT_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds = SignDataset(config.TRAIN_DIR, transform=get_train_transform())
    val_ds   = SignDataset(config.VAL_DIR,   transform=get_eval_transform())

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE,
                              shuffle=True,  num_workers=config.NUM_WORKERS,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=config.BATCH_SIZE,
                              shuffle=False, num_workers=config.NUM_WORKERS,
                              pin_memory=True)

    model     = SignCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=config.LEARNING_RATE,
                                 weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []
    best_val_acc = 0.0

    for epoch in range(1, config.NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{config.NUM_EPOCHS}")

        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer,
                                    device, train=True)
        va_loss, va_acc = run_epoch(model, val_loader,   criterion, None,
                                    device, train=False)
        scheduler.step()

        train_losses.append(tr_loss);  val_losses.append(va_loss)
        train_accs.append(tr_acc);     val_accs.append(va_acc)

        print(f"  train loss={tr_loss:.4f}  acc={tr_acc:.4f} | "
              f"val loss={va_loss:.4f}  acc={va_acc:.4f}")

        ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"epoch_{epoch:02d}.pth")
        torch.save({"epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "val_acc": va_acc}, ckpt_path)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save({"epoch": epoch,
                        "model_state": model.state_dict(),
                        "val_acc": va_acc}, config.BEST_CHECKPOINT)
            print(f"  ✓ new best model saved (val_acc={va_acc:.4f})")

    plot_loss_curve(train_losses, val_losses,
                    os.path.join(config.BASE_DIR, "loss_curve.png"))
    plot_accuracy_curve(train_accs, val_accs,
                        os.path.join(config.BASE_DIR, "accuracy_curve.png"))
    print(f"\nTraining complete. Best val acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    train()
