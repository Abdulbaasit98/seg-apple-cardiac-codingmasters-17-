# Semantic Segmentation: Apple Disease & Cardiac

CodingMasters-6 (TeachAI-UZ), 17-topshiriq.

## Vazifa
1. **Image classification**: Flickr8k va Imagenette (torchvision), oldingi natijani yaxshilash.
2. **Semantic segmentation**: `apple_disease` va `cardiac` datasetlari:
   - CustomDataset + vizualizatsiya
   - train / validation / test split va DataLoader'lar
   - Modellar: from-scratch UNet va `segmentation_models_pytorch` modellari
   - Train + validation loop
   - Learning curves (loss, mIoU, PA) bo'yicha solishtirish
   - Inference va performance analysis

## Fayllar
| Fayl | Vazifasi | Holat |
|---|---|---|
| `dataset_yuklab_olish.py` | Kaggle'dan datasetlarni yuklash | tayyor |
| `unet.py` | From-scratch UNet | tayyor (softmax TODO) |
| `unet_benchmark.py` | Upsample mode'larini solishtirish | tayyor |
| `dataset.py` | CustomDataset + chizish | jarayonda |
| `loaders.py` | Split + DataLoader | rejada |
| `metrics.py` | PA, mIoU | rejada |
| `train.py` | Train + validation loop | rejada |
| `inference.py` | Inference + vizualizatsiya | rejada |
| `classification.py` | 1-qism | rejada |

## Natijalar
Hali o'lchanmagan. Train qilingandan keyin to'ldiriladi.

## Ishga tushirish
```bash
pip install -r requirements.txt
# Kaggle API kaliti: ~/.kaggle/kaggle.json (repo'ga qo'shilmaydi)
python dataset_yuklab_olish.py
python dataset.py
```
