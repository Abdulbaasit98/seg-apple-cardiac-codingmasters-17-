"""1-qism (b): training loop va natijani yaxshilash vositalari.

Har bir vosita alohida yoqib-o'chiriladi, shunda qaysi biri qancha foyda berganini ko'ramiz:
- optimizer: Adam yoki AdamW (weight decay bilan)
- label_smoothing: modelni haddan tashqari ishonchli bo'lishdan saqlaydi
- scheduler: cosine (lr asta-sekin kamayadi) + warmup
- EarlyStopping: val accuracy PATIENCE epoch oshmasa to'xtaydi
- AMP: GPU'da tezroq
"""
import json
import math
import os
import time

import torch
from tqdm import tqdm


class Trainer:
    def __init__(self, model, tr_dl, val_dl, out_dir, lr=1e-3, optimizer="adam", weight_decay=0.0,
                 label_smoothing=0.0, scheduler="none", epochs=20, patience=5, warmup_epochs=1):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device)
        self.tr_dl, self.val_dl, self.out_dir = tr_dl, val_dl, out_dir
        self.epochs, self.patience = epochs, patience
        os.makedirs(out_dir, exist_ok=True)

        self.loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        opt_cls = torch.optim.AdamW if optimizer == "adamw" else torch.optim.Adam
        self.opt = opt_cls(model.parameters(), lr=lr, weight_decay=weight_decay)

        steps = epochs * len(tr_dl)
        warm = warmup_epochs * len(tr_dl)
        if scheduler == "cosine":
            f = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
            self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, f)
        else:
            self.sched = None
        self.amp = self.device == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)

    def _epoch(self, dl, train):
        self.model.train(train)
        tot_loss, correct, n = 0.0, 0, 0
        for x, y in tqdm(dl, desc="train" if train else "val", leave=False):
            x, y = x.to(self.device), y.to(self.device)
            with torch.set_grad_enabled(train), torch.autocast(self.device, enabled=self.amp):
                out = self.model(x)
                loss = self.loss_fn(out, y)
            if train:
                self.opt.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.step(self.opt)
                self.scaler.update()
                if self.sched:
                    self.sched.step()
            tot_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
        return tot_loss / n, correct / n

    def fit(self):
        hist = {k: [] for k in ["tr_loss", "tr_acc", "val_loss", "val_acc", "lr", "sec"]}
        best, bad = -1.0, 0
        for ep in range(1, self.epochs + 1):
            t0 = time.time()
            tl, ta = self._epoch(self.tr_dl, True)
            with torch.no_grad():
                vl, va = self._epoch(self.val_dl, False)
            for k, v in zip(hist, [tl, ta, vl, va, self.opt.param_groups[0]["lr"], time.time() - t0]):
                hist[k].append(v)
            print(f"[{ep:02d}/{self.epochs}] train loss {tl:.4f} acc {ta:.4f} | val loss {vl:.4f} acc {va:.4f} "
                  f"| {hist['sec'][-1]:.0f}s")
            if va > best:
                best, bad = va, 0
                torch.save(self.model.state_dict(), os.path.join(self.out_dir, "best_model.pt"))
            else:
                bad += 1
                if bad >= self.patience:
                    print(f"   EarlyStopping: {self.patience} epoch davomida val accuracy oshmadi.")
                    break
        hist["best_val_acc"] = best
        hist["best_epoch"] = hist["val_acc"].index(best) + 1
        json.dump(hist, open(os.path.join(self.out_dir, "history.json"), "w"), indent=2)
        return hist
