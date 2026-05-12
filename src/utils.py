import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend so plots save without a display
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

import config


def plot_loss_curve(train_losses: list[float],
                    val_losses: list[float],
                    save_path: str = "loss_curve.png") -> None:
    epochs = range(1, len(train_losses) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, label="Train loss")
    ax.plot(epochs, val_losses,   label="Val loss", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training / Validation Loss")
    ax.legend()
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Loss curve saved → {save_path}")


def plot_accuracy_curve(train_accs: list[float],
                        val_accs: list[float],
                        save_path: str = "accuracy_curve.png") -> None:
    epochs = range(1, len(train_accs) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_accs, label="Train acc")
    ax.plot(epochs, val_accs,   label="Val acc", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Training / Validation Accuracy")
    ax.legend()
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Accuracy curve saved → {save_path}")


def save_confusion_matrix(cm: np.ndarray,
                           class_names: list[str],
                           save_path: str = "confusion_matrix.png") -> None:
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved → {save_path}")


def ensure_dirs(*paths: str) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)
