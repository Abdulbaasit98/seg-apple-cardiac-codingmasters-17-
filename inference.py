"""(vi) Inference va (vii) performance analysis.

evaluate:        test to'plamida loss, PA, mIoU, har class IoU va tezlik (ms/rasm).
visualize:       bitta model uchun Original | Ground Truth | Predicted.
compare_models:  bir xil rasmlarda bir nechta model yonma-yon:
                 Input | GT | model1 | model2 | ...   (ustoz feedback'idagi format)
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config as cfg
from metrics import SegMetrics


def denorm(img_t):
    """Normalize qilingan tensorni [H, W, 3] uint8 rasmga qaytarish."""
    mean = torch.tensor(cfg.MEAN).view(3, 1, 1)
    std = torch.tensor(cfg.STD).view(3, 1, 1)
    img = (img_t.cpu() * std + mean).clamp(0, 1)
    return (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


@torch.no_grad()
def evaluate(model, dl, device=cfg.DEVICE, n_cls=cfg.NUM_CLASSES):
    model.eval().to(device)
    metrics = SegMetrics(n_cls)
    loss_fn = torch.nn.CrossEntropyLoss()
    total_loss, n, t_model = 0.0, 0, 0.0
    for ims, gts in dl:
        ims, gts = ims.to(device), gts.to(device).long()
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        logits = model(ims)
        if device == "cuda":
            torch.cuda.synchronize()  # GPU asinxron ishlaydi: vaqtni to'g'ri o'lchash uchun
        t_model += time.time() - t0
        total_loss += loss_fn(logits, gts).item() * ims.size(0)
        n += ims.size(0)
        metrics.update(logits, gts)
    return {
        "test_loss": total_loss / max(n, 1),
        "test_pa": metrics.pa(),
        "test_miou": metrics.miou(),
        "test_iou_per_class": metrics.iou_per_class(),
        "ms_per_image": 1000 * t_model / max(n, 1),
        "n_test": n,
    }


def _first_n(dl, n):
    ims, gts = [], []
    for x, y in dl:
        ims.append(x)
        gts.append(y)
        if sum(len(b) for b in ims) >= n:
            break
    return torch.cat(ims)[:n], torch.cat(gts)[:n]


@torch.no_grad()
def compare_models(models, dl, save_path, n=5, device=cfg.DEVICE):
    """models: {"nom": model}. Har satr bitta rasm: Input | GT | har bir model bashorati."""
    ims, gts = _first_n(dl, n)
    n = len(ims)  # test to'plami n tadan kichik bo'lsa
    preds = {}
    for name, m in models.items():
        m.eval().to(device)
        preds[name] = m(ims.to(device)).argmax(1).cpu()

    cols = 2 + len(models)
    fig, axes = plt.subplots(n, cols, figsize=(3 * cols, 3 * n))
    axes = np.atleast_2d(axes)
    for i in range(n):
        panels = [("Input Image", denorm(ims[i]), None), ("GT Mask", gts[i].numpy(), "gray")]
        for name in models:
            inter = ((preds[name][i] == 1) & (gts[i] == 1)).sum().item()
            union = ((preds[name][i] == 1) | (gts[i] == 1)).sum().item()
            iou = inter / union if union else 1.0
            panels.append((f"{name}\nIoU={iou:.3f}", preds[name][i].numpy(), "gray"))
        for j, (title, im, cmap) in enumerate(panels):
            axes[i, j].imshow(im, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
            axes[i, j].set_title(title, fontsize=9)
            axes[i, j].axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()


def visualize(model, dl, save_path, name="model", n=5, device=cfg.DEVICE):
    """Bitta model: Original Image | Ground Truth | Predicted Mask."""
    compare_models({name: model}, dl, save_path, n=n, device=device)
