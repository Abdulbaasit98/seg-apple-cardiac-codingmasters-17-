"""(iv) Train loop: har epoch = train qismi + validation qismi.

- Eng yaxshi model (val mIoU eng yuqori bo'lgan epoch) saqlanadi.
- EarlyStopping: val mIoU PATIENCE epoch davomida oshmasa, train to'xtaydi.
- GPU'da mixed precision (AMP) ishlatiladi: T4'da ~2 barobar tezroq, xotira kamroq.
"""
import json
import os
import time

import torch
from tqdm import tqdm

import config as cfg
from metrics import SegMetrics


class Trainer:
    def __init__(self, model, tr_dl, val_dl, out_dir, lr=cfg.LR, device=cfg.DEVICE,
                 n_cls=cfg.NUM_CLASSES, patience=cfg.PATIENCE):
        self.model = model.to(device)
        self.tr_dl, self.val_dl = tr_dl, val_dl
        self.device = device
        self.n_cls = n_cls
        self.patience = patience
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

        self.loss_fn = torch.nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        self.use_amp = device == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def _run_epoch(self, dl, train):
        self.model.train(train)
        metrics = SegMetrics(self.n_cls)
        total_loss, n = 0.0, 0
        desc = "train" if train else "val"
        for ims, gts in tqdm(dl, desc=desc, leave=False):
            ims, gts = ims.to(self.device), gts.to(self.device).long()
            with torch.set_grad_enabled(train), torch.autocast(self.device, enabled=self.use_amp):
                logits = self.model(ims)
                loss = self.loss_fn(logits, gts)
            if train:
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            total_loss += loss.item() * ims.size(0)
            n += ims.size(0)
            metrics.update(logits.float(), gts)
        return {"loss": total_loss / max(n, 1), "pa": metrics.pa(), "miou": metrics.miou()}

    def fit(self, epochs=cfg.EPOCHS):
        hist = {k: [] for k in ["tr_loss", "tr_pa", "tr_miou", "val_loss", "val_pa", "val_miou", "sec"]}
        best_miou, bad_epochs = -1.0, 0
        ckpt = os.path.join(self.out_dir, "best_model.pt")

        for ep in range(1, epochs + 1):
            t0 = time.time()
            tr = self._run_epoch(self.tr_dl, train=True)
            with torch.no_grad():
                va = self._run_epoch(self.val_dl, train=False)
            sec = time.time() - t0

            for split, m in (("tr", tr), ("val", va)):
                for k, v in m.items():
                    hist[f"{split}_{k}"].append(v)
            hist["sec"].append(sec)
            print(f"[{ep:02d}/{epochs}] train loss {tr['loss']:.4f} PA {tr['pa']:.4f} mIoU {tr['miou']:.4f} | "
                  f"val loss {va['loss']:.4f} PA {va['pa']:.4f} mIoU {va['miou']:.4f} | {sec:.0f}s")

            if va["miou"] > best_miou:
                best_miou, bad_epochs = va["miou"], 0
                torch.save(self.model.state_dict(), ckpt)
                print(f"   -> eng yaxshi model saqlandi (val mIoU {best_miou:.4f})")
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    print(f"   EarlyStopping: {self.patience} epoch davomida val mIoU oshmadi.")
                    break

        hist["best_val_miou"] = best_miou
        hist["best_epoch"] = int(max(range(len(hist["val_miou"])), key=lambda i: hist["val_miou"][i])) + 1
        with open(os.path.join(self.out_dir, "history.json"), "w") as f:
            json.dump(hist, f, indent=2)
        return hist
