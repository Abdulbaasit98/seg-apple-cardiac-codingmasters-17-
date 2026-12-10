"""(i) CustomDataset + datani chizib ko'rsatish.

Siz to'ldirasiz: TODO belgilangan joylar.
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class SegDataset(Dataset):
    def __init__(self, root, transform=None):
        # TODO 1: dataset papkasini ko'rib chiqing (rasmlar va maskalar qayerda?)
        # va ikkala ro'yxatni tuzing. sorted() shart: rasm[i] <-> mask[i] juft bo'lishi kerak.
        self.img_paths = sorted(glob.glob(os.path.join(root, "TODO", "*")))
        self.mask_paths = sorted(glob.glob(os.path.join(root, "TODO", "*")))
        assert len(self.img_paths) == len(self.mask_paths), "Rasm va mask soni teng emas!"
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = np.array(Image.open(self.img_paths[idx]).convert("RGB"))
        mask = np.array(Image.open(self.mask_paths[idx]).convert("L"))

        # TODO 2: maskadagi unikal qiymatlarni tekshiring (np.unique(mask)).
        # apple_disease uchun: 0/255 -> 0/1. cardiac uchun ham shunday ekanini tekshiring.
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
    ds = SegDataset("datasetlar/apple_disease")
    print("Rasmlar soni:", len(ds))
    show_samples(ds)
