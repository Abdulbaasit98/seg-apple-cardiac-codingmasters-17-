"""(i) CustomDataset + datani chizib ko'rsatish.

Rasmlar: root/images, maskalar: root/labels.
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class SegDataset(Dataset):
    def __init__(self, root, transform=None):
        # root/images/*  -> rasmlar (apple: .jpg, cardiac: .png)
        # root/labels/*  -> maskalar (.png)
        # sorted() shart: rasm[i] <-> mask[i] juft bo'lishi kerak.
        self.img_paths = sorted(glob.glob(os.path.join(root, "images", "*")))
        self.mask_paths = sorted(glob.glob(os.path.join(root, "labels", "*")))
        assert len(self.img_paths) == len(self.mask_paths), "Rasm va mask soni teng emas!"

        # Juftlar nomi bo'yicha mosligini tekshirish (kengaytmasiz)
        stem = lambda p: os.path.splitext(os.path.basename(p))[0]
        for ip, mp in zip(self.img_paths, self.mask_paths):
            assert stem(ip) == stem(mp), f"Juft mos emas: {ip} <-> {mp}"
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = np.array(Image.open(self.img_paths[idx]).convert("RGB"))
        mask = np.array(Image.open(self.mask_paths[idx]).convert("L"))

        # apple_disease mask: mode "1" (False/True) -> convert("L") -> 0/255
        # cardiac mask: mode "L", 0/255
        # Ikkalasi uchun ham: 0 = fon, 1 = obyekt (kasallik / yurak)
        mask = (mask > 127).astype(np.int64)

        if self.transform is not None:
            # albumentations: rasm va mask BIRGA o'zgaradi
            out = self.transform(image=img, mask=mask)
            img, mask = out["image"], out["mask"]
        return img, mask


def show_samples(ds, n=6, save_path=None):
    """PDF'dagi namunadek: har satrda 2 juft (Original Image | GT Mask)."""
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
        plt.savefig(save_path)
    plt.show()


if __name__ == "__main__":
    for name in ["apple_disease", "cardiac"]:
        ds = SegDataset(f"datasetlar/{name}/{name}")
        print(f"{name}: {len(ds)} ta juft")
        show_samples(ds, save_path=f"samples_{name}.png")
