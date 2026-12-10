"""Upsample mode'larini solishtirish: parametrlar soni va 100 ta rasm vaqti (oldingi dars a - d)."""
import time

import torch

from unet import UNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

modes = ["bilinear", "nearest", "tr_conv"]
dummy_input = torch.rand(1, 3, 224, 224).to(device)

print(f"{'Mode':<10} | {'Parametrlar':<15} | {'Vaqt (100 rasm)':<15}")
print("-" * 50)

for m in modes:
    model = UNet(in_chs=3, ch_list=[64, 128], up_method=m).to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    model.eval()
    start_time = time.time()
    with torch.no_grad():
        for _ in range(100):
            _ = model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize()
    duration = time.time() - start_time

    print(f"{m:<10} | {params:<15,} | {duration:.4f} sekund")
