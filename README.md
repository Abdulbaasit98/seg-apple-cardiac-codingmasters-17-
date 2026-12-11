# Semantic Segmentation: Apple Disease & Cardiac

CodingMasters-6 (TeachAI-UZ), 17-topshiriq.

Ikki dataset uchun bitta umumiy kod. From-scratch UNet va `segmentation_models_pytorch` modellari
(UNet, SegFormer, DeepLabV3+, FPN) bir xil sharoitda o'qitilib, solishtiriladi.

## Datasetlar
| | apple_disease | cardiac |
|---|---|---|
| Juftlar soni | 11,297 | 1,717 |
| Rasm | 512×512 RGB `.jpg` | 512×512 kulrang `.png` |
| Class'lar | 2 (fon, kasallik) | 2 (fon, yurak) |

## Kod tuzilishi
| Fayl | Vazifasi |
|---|---|
| `config.py` | barcha sozlamalar |
| `dataset_yuklab_olish.py` | Kaggle'dan datasetlarni yuklash |
| `dataset.py` | (i) `SegDataset`, augmentatsiya, chizish |
| `loaders.py` | (ii) seed bilan 80/10/10 split, DataLoader'lar |
| `unet.py`, `models.py` | (iii) from-scratch UNet va smp modellari |
| `metrics.py` | PA, mIoU (butun epoch bo'yicha yig'ib hisoblanadi) |
| `train.py` | (iv) train + validation, eng yaxshi modelni saqlash, EarlyStopping, AMP |
| `plot.py` | (v) learning curves va modellar taqqoslovi |
| `inference.py` | (vi, vii) test metrikalari, vizualizatsiya, yonma-yon taqqoslash |
| `main.py` | hammasini ishga tushiradi |
| `17_topshiriq_segmentation.ipynb` | Colab notebook, har qadam o'zbekcha izohlangan |

## Ishga tushirish
```bash
pip install -r requirements.txt
# Kaggle kaliti: ~/.kaggle/kaggle.json (repo'ga qo'shilmaydi)
python dataset_yuklab_olish.py

python main.py --dataset cardiac --model unet_scratch
python main.py --dataset cardiac --model segformer
python main.py --dataset cardiac --compare unet_scratch segformer   # yonma-yon taqqoslash
```
Natijalar: `outputs/{dataset}/{model}/` (`curves.png`, `inference.png`, `test_metrics.json`, `best_model.pt`).

## 1-qism: Image Classification (`classification/`)
Imagenette va Flickr8k, ikkalasi ham `torchvision.datasets` orqali.
Flickr8k'da class yo'q (faqat izohlar), shuning uchun class'lar izohlardagi kalit so'zlardan olinadi:
`dog` / `child` / `adult` (5 izohdan kamida 3 tasida uchrasa; noaniq rasmlar tashlanadi).

| Tajriba | Model | Nima qo'shilgan |
|---|---|---|
| `baseline` | SimpleCNN, 0 dan | oldingi darslardagi training loop |
| `improved` | ResNet18, 0 dan | kuchli augmentatsiya, AdamW, cosine lr, label smoothing |
| `pretrained` | ResNet18, ImageNet | fine-tuning |

```bash
python classification/cls_main.py --dataset imagenette --exp baseline
python classification/cls_main.py --dataset flickr8k --exp pretrained
python classification/cls_main.py --dataset imagenette --compare baseline improved pretrained
```
Notebook: `17_topshiriq_classification.ipynb`.

## Natijalar
Hali o'lchanmagan. Colab'da train qilingandan keyin shu yerga test natijalari jadvali va grafiklar qo'shiladi.
