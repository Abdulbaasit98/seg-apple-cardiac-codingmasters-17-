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

## Segmentation natijalari

Test to'plamida (train paytida ko'rilmagan rasmlar), eng yaxshi val mIoU checkpoint'i bilan.
Rasm o'lchami 256×256, split 80/10/10 (seed=42), Colab GPU. Tezlik: batch 16, FP32, bitta rasmga o'rtacha vaqt.

| Dataset | Model | Parametrlar | Epochs (best) | Test mIoU | Obyekt IoU | Test PA | ms/rasm |
|---|---|---:|---:|---:|---:|---:|---:|
| cardiac | unet_scratch | 6.4M | 20 (20) | 0.9076 | 0.8457 | 0.9739 | 12.29 |
| cardiac | smp_unet (ResNet34) | 24.4M | 14 (9) | 0.9501 | 0.9161 | 0.9865 | 4.56 |
| cardiac | **segformer (ResNet34)** | 21.9M | 20 (20) | **0.9528** | **0.9205** | 0.9872 | 4.55 |
| apple_disease | unet_scratch | 6.4M | 15 (15) | 0.7941 | 0.6020 | 0.9864 | 11.20 |
| apple_disease | smp_unet (ResNet34) | 24.4M | 15 (14) | 0.8573 | 0.7245 | 0.9904 | 4.27 |
| apple_disease | **segformer (ResNet34)** | 21.9M | 15 (15) | **0.8609** | **0.7315** | 0.9906 | 4.59 |

Test to'plami: cardiac 173 ta rasm, apple_disease 339 ta rasm.
⚠️ apple_disease natijalari datasetning 30% qismida (`--subset 0.3`, 3,389 juft) va 15 epochda olingan.
Barcha raqamlar: [`assets/test_metrics_all.json`](assets/test_metrics_all.json).

### Bir xil test rasmlarida modellar yonma-yon (Input | GT | UNet | smp_unet | SegFormer)
**cardiac**

![cardiac compare](assets/cardiac/compare_inference.png)

**apple_disease**

![apple compare](assets/apple_disease/compare_inference.png)

### Validation egri chiziqlari (barcha modellar)
![cardiac curves](assets/cardiac/compare_curves.png)
![apple curves](assets/apple_disease/compare_curves.png)

<details>
<summary>Har bir model uchun train/val learning curves (loss, mIoU, PA)</summary>

**cardiac**

![](assets/cardiac/curves_unet_scratch.png)
![](assets/cardiac/curves_smp_unet.png)
![](assets/cardiac/curves_segformer.png)

**apple_disease**

![](assets/apple_disease/curves_unet_scratch.png)
![](assets/apple_disease/curves_smp_unet.png)
![](assets/apple_disease/curves_segformer.png)
</details>

## Xulosa
_(muallif tomonidan yoziladi)_

## Classification natijalari
Hali o'lchanmagan.
