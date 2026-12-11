"""(ii) train / validation / test split va DataLoader'lar.

Muhim nuqtalar:
1. Split seed bilan qilinadi -> har safar bir xil rasmlar testga tushadi.
   Shunda train paytida va keyingi inference paytida test to'plami bir xil bo'ladi.
2. Train qismiga augmentatsiya, val/test qismiga esa yo'q.
   Buning uchun datasetni ikki marta yaratamiz (ikki xil transform bilan)
   va bir xil indekslar bo'yicha Subset olamiz.
"""
import torch
from torch.utils.data import DataLoader, Subset

import config as cfg
from dataset import SegDataset, get_transforms


def split_indices(n, split=cfg.SPLIT, seed=cfg.SEED):
    assert abs(sum(split) - 1.0) < 1e-6, "Split yig'indisi 1 bo'lishi kerak"
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    n_tr = int(n * split[0])
    n_val = int(n * split[1])
    return perm[:n_tr], perm[n_tr:n_tr + n_val], perm[n_tr + n_val:]


def get_loaders(dataset_name, batch_size=cfg.BATCH_SIZE, subset=1.0):
    """subset < 1.0 bo'lsa, datasetning bir qismi olinadi (tez sinov uchun)."""
    root = cfg.DATASETS[dataset_name]
    train_ds = SegDataset(root, transform=get_transforms(train=True))
    eval_ds = SegDataset(root, transform=get_transforms(train=False))

    n = int(len(train_ds) * subset)
    tr_idx, val_idx, te_idx = split_indices(len(train_ds))
    tr_idx, val_idx, te_idx = [idx[: max(1, int(len(idx) * subset))] for idx in (tr_idx, val_idx, te_idx)]
    print(f"{dataset_name}: jami {n} | train {len(tr_idx)} | val {len(val_idx)} | test {len(te_idx)}")

    kw = dict(num_workers=cfg.NUM_WORKERS, pin_memory=torch.cuda.is_available())
    tr_dl = DataLoader(Subset(train_ds, tr_idx), batch_size=batch_size, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(Subset(eval_ds, val_idx), batch_size=batch_size, shuffle=False, **kw)
    te_dl = DataLoader(Subset(eval_ds, te_idx), batch_size=batch_size, shuffle=False, **kw)
    return tr_dl, val_dl, te_dl
