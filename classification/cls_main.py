"""1-qism: Imagenette va Flickr8k classification.

Tajribalar (--exp), har biri oldingisiga bitta-ikkita yaxshilanish qo'shadi:
    baseline     : SimpleCNN, augmentatsiyasiz, Adam, scheduler yo'q   (oldingi darslardagi training loop)
    improved     : ResNet18 0 dan + kuchli augmentatsiya + AdamW + cosine lr + label smoothing
    pretrained   : ResNet18 ImageNet og'irliklari bilan fine-tuning (+ improved'dagi hamma narsa)

Misollar:
    python classification/cls_main.py --dataset imagenette --exp baseline
    python classification/cls_main.py --dataset flickr8k --exp pretrained \
        --flickr_dir datasetlar/flickr8k/Images --flickr_captions datasetlar/flickr8k/captions.txt
    python classification/cls_main.py --dataset imagenette --compare baseline improved pretrained
"""
import argparse
import json
import os

import torch

from cls_data import get_flickr8k, get_imagenette
from cls_eval import metrics, plot_compare, plot_confusion, plot_curves, plot_samples, predict
from cls_models import count_params, get_model
from cls_train import Trainer

EXPS = {
    "baseline": dict(model="simple_cnn", pretrained=False, aug="none", optimizer="adam", lr=1e-3,
                     weight_decay=0.0, label_smoothing=0.0, scheduler="none"),
    "improved": dict(model="resnet18", pretrained=False, aug="strong", optimizer="adamw", lr=2e-3,
                     weight_decay=0.05, label_smoothing=0.1, scheduler="cosine"),
    "pretrained": dict(model="resnet18", pretrained=True, aug="basic", optimizer="adamw", lr=3e-4,
                       weight_decay=0.05, label_smoothing=0.1, scheduler="cosine"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["imagenette", "flickr8k"])
    ap.add_argument("--exp", choices=list(EXPS))
    ap.add_argument("--compare", nargs="+", choices=list(EXPS))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--img_size", type=int, default=160)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--data_root", default="datasetlar")
    ap.add_argument("--flickr_dir", default="datasetlar/flickr8k/Images")
    ap.add_argument("--flickr_captions", default="datasetlar/flickr8k/captions.txt")
    ap.add_argument("--out_dir", default="outputs/cls")
    args = ap.parse_args()

    ds_dir = os.path.join(args.out_dir, args.dataset)
    if args.compare:
        os.makedirs(ds_dir, exist_ok=True)
        plot_compare(ds_dir, args.compare, os.path.join(ds_dir, "compare_curves.png"))
        print("Saqlandi:", os.path.join(ds_dir, "compare_curves.png"))
        return

    assert args.exp, "--exp yoki --compare kerak"
    cfg = EXPS[args.exp]
    torch.manual_seed(42)
    common = dict(img_size=args.img_size, aug=cfg["aug"], batch_size=args.batch_size, num_workers=args.num_workers)
    if args.dataset == "imagenette":
        tr_dl, val_dl, te_dl, classes = get_imagenette(args.data_root, **common)
    else:
        tr_dl, val_dl, te_dl, classes = get_flickr8k(args.flickr_dir, args.flickr_captions, **common)

    out = os.path.join(ds_dir, args.exp)
    model = get_model(cfg["model"], len(classes), cfg["pretrained"])
    print(f"Tajriba: {args.exp} | {cfg} | parametrlar: {count_params(model):,}")

    hist = Trainer(
        model, tr_dl, val_dl, out, lr=cfg["lr"], optimizer=cfg["optimizer"], weight_decay=cfg["weight_decay"],
        label_smoothing=cfg["label_smoothing"], scheduler=cfg["scheduler"], epochs=args.epochs,
        patience=args.patience).fit()
    plot_curves(hist, os.path.join(out, "curves.png"), f"{args.exp} | {args.dataset}")

    model.load_state_dict(torch.load(os.path.join(out, "best_model.pt"), map_location=next(model.parameters()).device))
    y, p = predict(model, te_dl)
    res = metrics(y, p, len(classes))
    res.update(dataset=args.dataset, exp=args.exp, classes=classes, n_test=int(len(y)), params=count_params(model),
               best_epoch=hist["best_epoch"], best_val_acc=hist["best_val_acc"], epochs_run=len(hist["tr_loss"]),
               config=cfg)
    json.dump(res, open(os.path.join(out, "test_metrics.json"), "w"), indent=2)
    plot_confusion(res["confusion"], classes, os.path.join(out, "confusion.png"),
                   f"{args.exp} | test acc {res['test_acc']:.3f}")
    plot_samples(model, te_dl, classes, os.path.join(out, "samples.png"))
    print(f"TEST: acc {res['test_acc']:.4f} | macro F1 {res['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
