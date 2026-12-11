"""Bitta buyruq bilan: train -> grafiklar -> test inference.

Misollar:
    python main.py --dataset apple_disease --model unet_scratch
    python main.py --dataset cardiac --model segformer --epochs 15
    python main.py --dataset cardiac --compare unet_scratch segformer   # train qilingan modellarni taqqoslash

Natijalar: {out_dir}/{dataset}/{model}/
    best_model.pt, history.json, curves.png, inference.png, test_metrics.json
"""
import argparse
import json
import os

import torch

import config as cfg
from inference import compare_models, evaluate, visualize
from loaders import get_loaders
from models import MODEL_NAMES, count_params, get_model
from plot import plot_compare, plot_history
from train import Trainer


def load_trained(name, ds_dir):
    model = get_model(name, pretrained=False)  # og'irliklar checkpoint'dan keladi
    ckpt = os.path.join(ds_dir, name, "best_model.pt")
    model.load_state_dict(torch.load(ckpt, map_location=cfg.DEVICE))
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(cfg.DATASETS))
    ap.add_argument("--model", choices=MODEL_NAMES)
    ap.add_argument("--compare", nargs="+", choices=MODEL_NAMES, help="train qilingan modellarni taqqoslash")
    ap.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    ap.add_argument("--batch_size", type=int, default=cfg.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=cfg.LR)
    ap.add_argument("--subset", type=float, default=1.0, help="datasetning qismi (tez sinov uchun, masalan 0.1)")
    ap.add_argument("--out_dir", default=cfg.OUT_DIR)
    ap.add_argument("--no_pretrained", action="store_true", help="smp encoderini 0 dan o'qitish")
    args = ap.parse_args()

    torch.manual_seed(cfg.SEED)
    ds_dir = os.path.join(args.out_dir, args.dataset)
    tr_dl, val_dl, te_dl = get_loaders(args.dataset, batch_size=args.batch_size, subset=args.subset)

    if args.compare:
        models = {m: load_trained(m, ds_dir) for m in args.compare}
        compare_models(models, te_dl, os.path.join(ds_dir, "compare_inference.png"), n=5)
        plot_compare(ds_dir, args.compare, os.path.join(ds_dir, "compare_curves.png"))
        print("Taqqoslash rasmlari saqlandi:", ds_dir)
        return

    assert args.model, "--model yoki --compare berilishi kerak"
    out = os.path.join(ds_dir, args.model)
    model = get_model(args.model, pretrained=not args.no_pretrained)
    print(f"Model: {args.model} | parametrlar: {count_params(model):,} | device: {cfg.DEVICE}")

    hist = Trainer(model, tr_dl, val_dl, out_dir=out, lr=args.lr).fit(epochs=args.epochs)
    plot_history(hist, f"{args.model} | {args.dataset}", os.path.join(out, "curves.png"))

    # Test: eng yaxshi checkpoint bilan
    model.load_state_dict(torch.load(os.path.join(out, "best_model.pt"), map_location=cfg.DEVICE))
    res = evaluate(model, te_dl)
    res.update(model=args.model, dataset=args.dataset, params=count_params(model),
               best_epoch=hist["best_epoch"], best_val_miou=hist["best_val_miou"],
               epochs_run=len(hist["tr_loss"]), img_size=cfg.IMG_SIZE, device=cfg.DEVICE)
    json.dump(res, open(os.path.join(out, "test_metrics.json"), "w"), indent=2)
    visualize(model, te_dl, os.path.join(out, "inference.png"), name=args.model)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
