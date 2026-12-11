"""PA (Pixel Accuracy) va mIoU (mean Intersection over Union).

Metrikalar butun epoch bo'yicha yig'ib hisoblanadi (har batch'ni alohida o'rtachalab emas):
har class uchun intersection va union piksellar sonini qo'shib boramiz, oxirida bo'lamiz.
Sabab: batch'lardagi IoU'ni o'rtachalash kichik obyektli batch'larga ortiqcha vazn beradi.
"""
import torch


class SegMetrics:
    def __init__(self, n_cls):
        self.n_cls = n_cls
        self.reset()

    def reset(self):
        self.inter = torch.zeros(self.n_cls, dtype=torch.float64)
        self.union = torch.zeros(self.n_cls, dtype=torch.float64)
        self.correct = 0
        self.total = 0

    @torch.no_grad()
    def update(self, logits, gt):
        """logits: [B, C, H, W], gt: [B, H, W] (0..C-1)."""
        pred = logits.argmax(dim=1)
        self.correct += (pred == gt).sum().item()
        self.total += gt.numel()
        for c in range(self.n_cls):
            p, g = pred == c, gt == c
            self.inter[c] += (p & g).sum().item()
            self.union[c] += (p | g).sum().item()

    def pa(self):
        return self.correct / max(self.total, 1)

    def iou_per_class(self):
        # union = 0 bo'lsa (class umuman yo'q), u class hisobga olinmaydi
        return [(self.inter[c] / self.union[c]).item() if self.union[c] > 0 else float("nan")
                for c in range(self.n_cls)]

    def miou(self):
        vals = [v for v in self.iou_per_class() if v == v]  # NaN'larni tashlab
        return sum(vals) / len(vals) if vals else 0.0
