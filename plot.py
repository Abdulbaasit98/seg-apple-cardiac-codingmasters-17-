"""(v) Learning curves: loss, mIoU, PA (train va validation).

plot_history: bitta model uchun 3 ta grafik.
plot_compare: bir datasetdagi bir nechta modelning val mIoU / val loss egri chiziqlari.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_history(hist, title, save_path):
    epochs = range(1, len(hist["tr_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, key, name in zip(axes, ["loss", "miou", "pa"], ["Loss", "mIoU", "Pixel Accuracy"]):
        ax.plot(epochs, hist[f"tr_{key}"], label=f"Train {name}")
        ax.plot(epochs, hist[f"val_{key}"], label=f"Validation {name}")
        ax.set_title(f"{name} Learning Curve")
        ax.set_xlabel("Epochs")
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=110)
    plt.close()


def plot_compare(dataset_dir, model_names, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for m in model_names:
        p = os.path.join(dataset_dir, m, "history.json")
        if not os.path.exists(p):
            continue
        hist = json.load(open(p))
        ep = range(1, len(hist["val_loss"]) + 1)
        axes[0].plot(ep, hist["val_loss"], label=m)
        axes[1].plot(ep, hist["val_miou"], label=m)
        axes[2].plot(ep, hist["val_pa"], label=m)
    for ax, name in zip(axes, ["Validation Loss", "Validation mIoU", "Validation PA"]):
        ax.set_title(name)
        ax.set_xlabel("Epochs")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"Modellar taqqoslovi: {os.path.basename(dataset_dir.rstrip('/'))}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=110)
    plt.close()
