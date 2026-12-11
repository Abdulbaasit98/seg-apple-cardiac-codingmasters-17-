"""Barcha sozlamalar bir joyda.

Dataset va model buyruq qatoridan tanlanadi (main.py --dataset ... --model ...),
qolgan hamma narsa shu yerda.
"""
import torch

# Datasetlar: nomi -> papka (images/ va labels/ shu papka ichida)
DATASETS = {
    "apple_disease": "datasetlar/apple_disease/apple_disease",
    "cardiac": "datasetlar/cardiac/cardiac",
}
NUM_CLASSES = 2  # 0 = fon, 1 = obyekt (kasallik / yurak)

# Rasm o'lchami: 512x512 o'rniga 256x256 -> 4 barobar kam hisob, Colab T4 uchun mos
IMG_SIZE = 256
# ImageNet normalizatsiyasi: pretrained encoderlar shu qiymatlar bilan o'qitilgan
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# Split: train / validation / test
SPLIT = (0.8, 0.1, 0.1)
SEED = 42  # split har safar bir xil chiqishi uchun

# Training
BATCH_SIZE = 16
NUM_WORKERS = 2
EPOCHS = 20
LR = 3e-4
PATIENCE = 5  # EarlyStopping: val mIoU shuncha epoch oshmasa, to'xtaymiz

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = "outputs"  # Colab'da: /content/drive/MyDrive/cm17_outputs
