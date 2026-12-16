# Semantic Segmentation: Apple Disease & Cardiac

CodingMasters-6 (TeachAI-UZ), 17-topshiriq.

Ikki dataset uchun bitta umumiy kod. From-scratch UNet va `segmentation_models_pytorch` modellari
(UNet, SegFormer) bir xil sharoitda o'qitilib, solishtirildi. Kodda DeepLabV3+ va FPN ham bor,
lekin ular hali o'qitilmagan (pastdagi "Keyingi qadamlar" bo'limiga qarang).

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
Rasm o'lchami 256×256, split 80/10/10 (seed=42), Colab T4 GPU. Tezlik: batch 16, FP32, bitta rasmga o'rtacha vaqt.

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

## Segmentation xulosasi

1. **Eng yaxshi model:** ikkala datasetda ham SegFormer (cardiac mIoU 0.9528, apple 0.8609). smp_unet undan juda kam farq qiladi (0.9501 va 0.8573). Pretrained modellar from-scratch UNet'dan cardiac'da ~0.045, apple'da ~0.067 mIoU yuqori. Sababi: ResNet34 encoder ImageNet'da qirra, tekstura va shakllarni oldindan o'rgangan, from-scratch UNet esa hammasini noldan o'rganadi.
2. **Qiyinroq dataset: apple_disease.** Obyekt IoU cardiac'da 0.85–0.92, apple'da 0.60–0.73. Bargdagi kasallik dog'lari mayda va tarqoq; mayda obyektda bir necha piksel xato ham IoU'ni keskin tushiradi. Yurak esa bitta katta, aniq chegarali obyekt.
3. **PA aldaydi:** apple'da UNet PA = 0.9864, lekin obyekt IoU atigi 0.60. Piksellarning aksariyati fon, shuning uchun PA doim yuqori. Asosiy metrika sifatida mIoU / obyekt IoU olinishi kerak.
4. **Train holati:** 6 ta modeldan 4 tasida eng yaxshi epoch oxirgi epoch bo'ldi, ya'ni modellar hali yaxshilanmoqda. cardiac smp_unet esa 9-epochda eng yaxshi natijaga chiqdi va EarlyStopping 14-epochda to'xtatdi. Ko'proq epoch (ayniqsa from-scratch UNet uchun) natijani yana oshirishi mumkin.
5. **Tezlik:** UNet'da parametr 4 barobar kam (6.4M vs 22–24M), lekin u 2.5 barobar sekin (11–12 ms vs 4.5 ms). UNet 256×256 to'liq o'lchamda 64 kanal bilan ishlaydi (FLOPs ko'p), ResNet encoder esa rasmni boshidan kichraytiradi. Parametrlar soni tezlikni belgilamaydi. Amaliyot uchun SegFormer yoki smp_unet ham aniqroq, ham tezroq.

**Cheklovlar:** apple_disease natijalari datasetning 30% qismida (`--subset 0.3`) va 15 epochda olingan. Tezlik T4 GPU'da, batch 16, FP32 rejimida o'lchangan.

### Keyingi qadamlar (mentor feedback'i bo'yicha)
- **DeepLabV3+ va FPN'ni o'qitish.** `models.py` da tayyor, faqat yurgizish kerak:
  ```bash
  python main.py --dataset cardiac --model deeplabv3plus
  python main.py --dataset cardiac --model fpn
  python main.py --dataset cardiac --compare unet_scratch smp_unet segformer deeplabv3plus fpn
  ```
- **apple_disease'ni to'liq datasetda o'qitish** (`--subset` siz, 11,297 juft). Hozirgi natijalar 30% qismda olingan.

## Classification natijalari

Test to'plamida, eng yaxshi val accuracy checkpoint'i bilan. Rasm o'lchami 160×160, Colab GPU.
Imagenette: rasmiy `val` qismi test (3,925 rasm). Flickr8k: label olgan rasmlarning 10% i test (570 rasm).

| Dataset | Tajriba | Model | Pretrained | Epochs (best) | Test acc | Macro F1 |
|---|---|---|---|---:|---:|---:|
| imagenette | baseline | SimpleCNN (0.39M) | yo'q | 14 (9) | 0.7256 | 0.7254 |
| imagenette | improved | ResNet18 (11.2M) | yo'q | 30 (30) | 0.8711 | 0.8706 |
| imagenette | pretrained | ResNet18 (11.2M) | ImageNet | 20 (15) | **0.9605** | **0.9605** |
| flickr8k | baseline | SimpleCNN (0.39M) | yo'q | 18 (13) | 0.5947 | 0.5701 |
| flickr8k | improved | ResNet18 (11.2M) | yo'q | 30 (26) | 0.6614 | 0.6626 |
| flickr8k | pretrained | ResNet18 (11.2M) | ImageNet | 15 (10) | **0.8263** | **0.8297** |

Barcha raqamlar: [`assets/cls/test_metrics_all.json`](assets/cls/test_metrics_all.json).

### Validation egri chiziqlari
**Imagenette**

![](assets/cls/imagenette/compare_curves.png)

**Flickr8k**

![](assets/cls/flickr8k/compare_curves.png)

### Confusion matrix
| | baseline | improved | pretrained |
|---|---|---|---|
| Imagenette | ![](assets/cls/imagenette/confusion_baseline.png) | ![](assets/cls/imagenette/confusion_improved.png) | ![](assets/cls/imagenette/confusion_pretrained.png) |
| Flickr8k | ![](assets/cls/flickr8k/confusion_baseline.png) | ![](assets/cls/flickr8k/confusion_improved.png) | ![](assets/cls/flickr8k/confusion_pretrained.png) |

<details>
<summary>Test namunalari (yashil = to'g'ri, qizil = xato)</summary>

**Imagenette**: baseline, improved, pretrained

![](assets/cls/imagenette/samples_baseline.png)
![](assets/cls/imagenette/samples_improved.png)
![](assets/cls/imagenette/samples_pretrained.png)

**Flickr8k**: baseline, improved, pretrained

![](assets/cls/flickr8k/samples_baseline.png)
![](assets/cls/flickr8k/samples_improved.png)
![](assets/cls/flickr8k/samples_pretrained.png)
</details>

<details>
<summary>Har bir tajriba uchun train/val learning curves</summary>

![](assets/cls/imagenette/curves_baseline.png)
![](assets/cls/imagenette/curves_improved.png)
![](assets/cls/imagenette/curves_pretrained.png)
![](assets/cls/flickr8k/curves_baseline.png)
![](assets/cls/flickr8k/curves_improved.png)
![](assets/cls/flickr8k/curves_pretrained.png)
</details>

### Classification xulosasi

**1. baseline → improved (ikkalasi ham 0 dan o'qitilgan):**
Imagenette'da accuracy 0.726 dan 0.871 ga (+14.6 punkt), Flickr8k'da 0.595 dan 0.661 ga (+6.7 punkt) oshdi.
`improved` da bir vaqtda bir nechta narsa o'zgardi: SimpleCNN → ResNet18, kuchli augmentatsiya
(TrivialAugment, RandomErasing), AdamW + weight decay, cosine lr, label smoothing 0.1.
Shuning uchun har birining alohida hissasini aniq aytib bo'lmaydi; buni bilish uchun ablation
(har bir o'zgarishni alohida yoqib ko'rish) kerak.
Confusion matrix'da baseline ko'p class'larni "gas pump" deb adashtirgan
(church 68 ta, garbage truck 58, French horn 49), ya'ni asosan rang va umumiy shaklga tayangan.
improved'da bu xatolar keskin kamaydi; eng qiyin class "chain saw" bo'lib qoldi.
Baseline'ning val egri chizig'i juda notekis (augmentatsiya yo'q), improved'da esa barqaror o'sadi.

**2. Nima uchun pretrained eng yuqori:**
ResNet18 ImageNet'da oldindan o'qitilgan, shuning uchun qirra, tekstura va obyekt qismlarini allaqachon taniydi.
Flickr8k'da u improved'dan +16.5 punkt yuqori (0.826 vs 0.661): kichik datasetda 0 dan o'qitish yetarli emas.
Imagenette'da bu adolatli solishtiruv emas: Imagenette ImageNet'ning 10 ta class'idan olingan,
ya'ni pretrained model aynan shu class'larni pre-training paytida ko'rgan.
Shuning uchun haqiqiy yaxshilanishni baseline va improved solishtiradi.
Flickr8k'da pretrained modelda overfitting bor: train accuracy ~0.98 ga chiqqan, val esa ~0.81 da qolgan.

**3. Flickr8k: adashtirilgan class'lar va pseudo-label ishonchliligi:**
`dog` eng oson class (pretrained: 178 tadan 168 tasi to'g'ri). Asosiy xato child ↔ adult orasida:
pretrained'da 51 ta adult rasm child deb, 28 ta child rasm adult deb topilgan.
baseline esa adult rasmlarning ko'pini child deb bergan (199 tadan 141 tasi).
Xatolarning bir qismi label'ning o'zida: label'lar izohlardagi kalit so'zlardan olingan va
"girl" so'zi yosh ayollar uchun ham ishlatiladi; namunalarda ikki yosh ayol `child` deb belgilangan.
Ya'ni pseudo-label'lar `dog` uchun ishonchli, lekin child/adult chegarasida shovqinli,
bu esa erishish mumkin bo'lgan eng yuqori accuracy'ni ham cheklaydi.

**4. EarlyStopping:**
- Imagenette: baseline 14-epochda to'xtadi (eng yaxshisi 9-epoch), pretrained 20-epochda (eng yaxshisi 15).
- Flickr8k: baseline 18-epochda (eng yaxshisi 13), pretrained 15-epochda (eng yaxshisi 10).
- improved ikkala datasetda ham 30 epochgacha bordi (eng yaxshisi 30 va 26), ya'ni hali o'sib bormoqda:
  ko'proq epoch berilsa natija yana oshishi mumkin.
