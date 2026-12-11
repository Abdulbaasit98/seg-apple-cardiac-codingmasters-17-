"""(i) CustomDataset, augmentatsiya va datani chizib ko'rsatish.

Rasmlar: root/images, maskalar: root/labels.
"""
import glob
import os

import albumentations as A
import matplotlib.pyplot as plt
import numpy as np
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

import config as cfg


class SegDataset(Dataset):
    def __init__(self, root, transform=None):
        # sorted() shart: rasm[i] <-> mask[i] juft bo'lishi kerak
        self.img_paths = sorted(glob.glob(os.path.join(root, "images", "*")))
        self.mask_paths = sorted(glob.glob(os.path.join(root, "labels", "*")))
        assert len(self.img_paths) > 0, f"Rasm topilmadi: {root}/images"
        assert len(self.img_paths) == len(self.mask_paths), "Rasm va mask soni teng emas!"

        # Juftlar nomi bo'yicha mosligini tekshirish (kengaytmasiz)
        stem = lambda p: os.path.splitext(os.path.basename(p))[0]
        for ip, mp in zip(self.img_paths, self.mask_paths):
            assert stem(ip) == stem(mp), f"Juft mos emas: {ip} <-> {mp}"
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        # apple mask: mode "1" -> convert("L") -> 0/255; cardiac mask: 0/255
        mask = Image.open(self.mask_paths[idx]).convert("L")
        # Ba'zi juftlarda mask o'lchami rasmnikidan farq qiladi -> maskani rasm o'lchamiga keltiramiz.
        # NEAREST: piksel qiymatlari aralashmaydi, mask 0/255 holicha qoladi.
        if mask.size != img.size:
            mask = mask.resize(img.size, Image.NEAREST)
        img = np.array(img)
        mask = (np.array(mask) > 127).astype(np.int64)  # 0 = fon, 1 = obyekt

        if self.transform is not None:
            # albumentations: rasm va mask BIRGA o'zgaradi
            out = self.transform(image=img, mask=mask)
            img, mask = out["image"], out["mask"]
        return img, mask


def get_transforms(train):
    """Train uchun augmentatsiya bor, val/test uchun yo'q (faqat resize + normalize)."""
    tfs = [A.Resize(cfg.IMG_SIZE, cfg.IMG_SIZE)]
    if train:
        tfs += [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
        ]
    tfs += [A.Normalize(mean=cfg.MEAN, std=cfg.STD), ToTensorV2()]
    return A.Compose(tfs)


def show_samples(ds, n=6, save_path=None):
    """Har satrda 2 juft: Original Image | GT Mask (transformsiz dataset kerak)."""
    rows = n // 2
    fig, axes = plt.subplots(rows, 4, figsize=(12, 3 * rows))
    for i, ax in enumerate(axes.reshape(-1, 2)):
        img, mask = ds[i]
        ax[0].imshow(img)
        ax[0].set_title("Original Image")
        ax[1].imshow(mask, cmap="gray")
        ax[1].set_title("GT Mask")
        for a in ax:
            a.axis("off")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100)
    plt.show()


if __name__ == "__main__":
    for name, root in cfg.DATASETS.items():
        ds = SegDataset(root)
        print(f"{name}: {len(ds)} ta juft")
        show_samples(ds, save_path=f"samples_{name}.png")
