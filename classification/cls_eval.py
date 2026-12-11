"""Test inference va natijalar tahlili: accuracy, macro F1, confusion matrix, namunalar, grafiklar."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cls_data import MEAN, STD


@torch.no_grad()
def predict(model, dl):
    device = next(model.parameters()).device
    model.eval()
    ys, ps = [], []
    for x, y in dl:
        ps.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def metrics(y, p, n_cls):
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, q in zip(y, p):
        cm[t, q] += 1
    f1s = []
    for c in range(n_cls):
        tp, fp, fn = cm[c, c], cm[:, c].sum() - cm[c, c], cm[c, :].sum() - cm[c, c]
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return {"test_acc": float((y == p).mean()), "macro_f1": float(np.mean(f1s)),
            "f1_per_class": [float(f) for f in f1s], "confusion": cm.tolist()}


def plot_confusion(cm, classes, path, title):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(1.0 * len(classes) + 3, 1.0 * len(classes) + 2))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Bashorat")
    ax.set_ylabel("Haqiqiy")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close()


def plot_curves(hist, path, title):
    ep = range(1, len(hist["tr_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, k, name in zip(axes, ["loss", "acc"], ["Loss", "Accuracy"]):
        ax.plot(ep, hist[f"tr_{k}"], label=f"Train {name}")
        ax.plot(ep, hist[f"val_{k}"], label=f"Validation {name}")
        ax.set_title(f"{name} Learning Curve")
        ax.set_xlabel("Epochs")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close()


@torch.no_grad()
def plot_samples(model, dl, classes, path, n=12):
    """Test rasmlari: sarlavhada haqiqiy va bashorat. Yashil = to'g'ri, qizil = xato."""
    device = next(model.parameters()).device
    model.eval()
    x, y = next(iter(dl))
    x, y = x[:n], y[:n]
    p = model(x.to(device)).argmax(1).cpu()
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    cols = 6
    fig, axes = plt.subplots((len(x) + cols - 1) // cols, cols, figsize=(2.6 * cols, 3 * ((len(x) + cols - 1) // cols)))
    for ax, im, t, q in zip(np.ravel(axes), x, y, p):
        ax.imshow((im * std + mean).clamp(0, 1).permute(1, 2, 0).numpy())
        ax.set_title(f"GT: {classes[t]}\nPred: {classes[q]}", fontsize=8, color="green" if t == q else "red")
        ax.axis("off")
    for ax in np.ravel(axes)[len(x):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close()


def plot_compare(ds_dir, exps, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for e in exps:
        p = os.path.join(ds_dir, e, "history.json")
        if not os.path.exists(p):
            continue
        h = json.load(open(p))
        axes[0].plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], label=e)
        axes[1].plot(range(1, len(h["val_acc"]) + 1), h["val_acc"], label=e)
    for ax, t in zip(axes, ["Validation Loss", "Validation Accuracy"]):
        ax.set_title(t)
        ax.set_xlabel("Epochs")
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close()
