"""(iii) Modellar: from-scratch UNet va segmentation_models_pytorch (smp) modellari.

Hamma modellar bir xil chiqish beradi: logits [B, NUM_CLASSES, H, W].
"""
import segmentation_models_pytorch as smp

import config as cfg
from unet import UNet

MODEL_NAMES = ["unet_scratch", "smp_unet", "segformer", "deeplabv3plus", "fpn"]


def get_model(name, n_cls=cfg.NUM_CLASSES, pretrained=True):
    """pretrained=True: smp encoderi ImageNet og'irliklari bilan yuklanadi."""
    weights = "imagenet" if pretrained else None
    if name == "unet_scratch":
        # Oldingi darsda o'zimiz yozgan UNet (4 down, 4 up), og'irliklar 0 dan
        return UNet(in_chs=3, ch_list=(64, 128, 256, 512), n_cls=n_cls, up_method="tr_conv")
    if name == "smp_unet":
        return smp.Unet(encoder_name="resnet34", encoder_weights=weights, classes=n_cls)
    if name == "segformer":
        return smp.Segformer(encoder_name="resnet34", encoder_weights=weights, classes=n_cls)
    if name == "deeplabv3plus":
        return smp.DeepLabV3Plus(encoder_name="resnet34", encoder_weights=weights, classes=n_cls)
    if name == "fpn":
        return smp.FPN(encoder_name="resnet34", encoder_weights=weights, classes=n_cls)
    raise ValueError(f"Noma'lum model: {name}. Tanlang: {MODEL_NAMES}")


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
