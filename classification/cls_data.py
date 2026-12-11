"""1-qism (a): Imagenette va Flickr8k datasetlari torchvision orqali.

Imagenette: torchvision.datasets.Imagenette o'zi yuklab oladi (10 class, ImageNet'ning kichik qismi).
    Rasmiy 'val' qismi TEST sifatida ishlatiladi, 'train' qismi train/val ga bo'linadi.

Flickr8k: bu classification dataseti EMAS, har rasmga 5 ta matnli izoh (caption) berilgan.
    1) Kaggle'dagi captions.txt -> torchvision.datasets.Flickr8k kutgan HTML formatiga aylantiriladi.
    2) Class'lar izohlardagi kalit so'zlardan olinadi (pseudo-labelling):
       dog / child / adult. Agar bir guruh 5 izohdan kamida 3 tasida uchrasa va boshqa guruh
       3 tadan kam uchrasa, rasm shu class'ni oladi. Aks holda (noaniq) rasm tashlab yuboriladi.
"""
import csv
import html
import os
import re
from collections import defaultdict

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets
from torchvision import transforms as T

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SEED = 42


# ---------------------------------------------------------------- transforms
def get_transforms(train, img_size=160, aug="basic"):
    """aug: 'none' (faqat resize), 'basic' (crop+flip), 'strong' (+ rang, aylantirish, erasing)."""
    if not train or aug == "none":
        return T.Compose([T.Resize(int(img_size * 1.14)), T.CenterCrop(img_size),
                          T.ToTensor(), T.Normalize(MEAN, STD)])
    tfs = [T.RandomResizedCrop(img_size, scale=(0.35, 1.0)), T.RandomHorizontalFlip()]
    if aug == "strong":
        tfs += [T.TrivialAugmentWide()]
    tfs += [T.ToTensor(), T.Normalize(MEAN, STD)]
    if aug == "strong":
        tfs += [T.RandomErasing(p=0.25)]
    return T.Compose(tfs)


def _split(n, val_frac, seed=SEED):
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    n_val = int(n * val_frac)
    return perm[n_val:], perm[:n_val]


def _loaders(train_ds, eval_ds, test_ds, tr_idx, val_idx, batch_size, num_workers):
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return (DataLoader(Subset(train_ds, tr_idx), shuffle=True, drop_last=True, **kw),
            DataLoader(Subset(eval_ds, val_idx), shuffle=False, **kw),
            DataLoader(test_ds, shuffle=False, **kw))


# ---------------------------------------------------------------- Imagenette
def get_imagenette(root, img_size=160, aug="basic", batch_size=64, num_workers=2, val_frac=0.1):
    size = "160px" if img_size <= 160 else "320px"
    download = not os.path.isdir(os.path.join(root, f"imagenette2-{size[:3]}"))
    train_ds = datasets.Imagenette(root, split="train", size=size, download=download,
                                   transform=get_transforms(True, img_size, aug))
    eval_ds = datasets.Imagenette(root, split="train", size=size,
                                  transform=get_transforms(False, img_size))
    test_ds = datasets.Imagenette(root, split="val", size=size,
                                  transform=get_transforms(False, img_size))
    classes = [c[0] for c in train_ds.classes]
    tr_idx, val_idx = _split(len(train_ds), val_frac)
    print(f"Imagenette: train {len(tr_idx)} | val {len(val_idx)} | test {len(test_ds)} | {len(classes)} class")
    return (*_loaders(train_ds, eval_ds, test_ds, tr_idx, val_idx, batch_size, num_workers), classes)


# ---------------------------------------------------------------- Flickr8k
FLICKR_CLASSES = ["dog", "child", "adult"]
KEYWORDS = {
    "dog": {"dog", "dogs", "puppy", "puppies"},
    "child": {"boy", "boys", "girl", "girls", "child", "children", "kid", "kids", "toddler", "baby"},
    "adult": {"man", "men", "woman", "women", "guy", "guys", "lady", "ladies"},
}


def captions_csv_to_html(captions_csv, out_html):
    """Kaggle captions.txt (image,caption) -> torchvision.datasets.Flickr8k kutgan HTML.

    torchvision parser'i <a> ichidagi havoladan rasm raqamini oladi (".../<id>/")
    va root/<id>_*.jpg faylini qidiradi; <li> ichidagi matnlar esa izohlar bo'ladi.
    """
    caps = defaultdict(list)
    with open(captions_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            caps[row["image"]].append(row["caption"])
    with open(out_html, "w", encoding="utf-8") as f:
        f.write("<html><body><table>\n")
        for img, cs in caps.items():
            img_id = img.split("_")[0]
            f.write(f"<tr><td><a href='x'>http://flickr/{img_id}/</a></td><td><ul>")
            f.write("".join(f"<li>{html.escape(c)}</li>" for c in cs))
            f.write("</ul></td></tr>\n")
        f.write("</table></body></html>\n")
    return len(caps)


def caption_label(captions, min_votes=3):
    """5 ta izohdan class (pseudo-label). Noaniq bo'lsa None."""
    votes = {k: 0 for k in KEYWORDS}
    for c in captions:
        words = set(re.findall(r"[a-z]+", c.lower()))
        for k, kws in KEYWORDS.items():
            votes[k] += bool(words & kws)
    strong = [k for k, v in votes.items() if v >= min_votes]
    return FLICKR_CLASSES.index(strong[0]) if len(strong) == 1 else None


class FlickrCls(Dataset):
    """torchvision Flickr8k ustida: faqat aniq class olgan rasmlar, (rasm, label) qaytaradi."""

    def __init__(self, base, indices, labels, transform):
        self.base, self.indices, self.labels, self.transform = base, indices, labels, transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img = self.base.loader(self.base.ids[self.indices[i]])
        return self.transform(img), self.labels[i]


def get_flickr8k(img_dir, captions_csv, img_size=160, aug="basic", batch_size=64, num_workers=2,
                 split=(0.8, 0.1, 0.1)):
    ann_html = os.path.join(os.path.dirname(captions_csv), "Flickr8k_captions.html")
    if not os.path.exists(ann_html):
        captions_csv_to_html(captions_csv, ann_html)
    base = datasets.Flickr8k(root=img_dir, ann_file=ann_html)  # torchvision orqali

    keep, labels = [], []
    for i, img_id in enumerate(base.ids):
        y = caption_label(base.annotations[img_id])
        if y is not None:
            keep.append(i)
            labels.append(y)
    counts = {c: labels.count(k) for k, c in enumerate(FLICKR_CLASSES)}
    print(f"Flickr8k: jami {len(base)} rasm -> {len(keep)} ta aniq label | {counts}")

    perm = torch.randperm(len(keep), generator=torch.Generator().manual_seed(SEED)).tolist()
    n_tr, n_val = int(len(perm) * split[0]), int(len(perm) * split[1])
    parts = [perm[:n_tr], perm[n_tr:n_tr + n_val], perm[n_tr + n_val:]]
    mk = lambda idx, tf: FlickrCls(base, [keep[j] for j in idx], [labels[j] for j in idx], tf)
    tr_ds = mk(parts[0], get_transforms(True, img_size, aug))
    val_ds = mk(parts[1], get_transforms(False, img_size))
    te_ds = mk(parts[2], get_transforms(False, img_size))
    print(f"   train {len(tr_ds)} | val {len(val_ds)} | test {len(te_ds)}")
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return (DataLoader(tr_ds, shuffle=True, drop_last=True, **kw),
            DataLoader(val_ds, shuffle=False, **kw),
            DataLoader(te_ds, shuffle=False, **kw), FLICKR_CLASSES)
