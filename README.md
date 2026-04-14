# 🔬 Mammogram — Breast Cancer Detection

**Advanced DIP / IEEE MTech Project**  
Multi-model ensemble with Focal Loss, CBAM Attention, Grad-CAM++, LIME, and multi-page Streamlit demo.

---

## 📁 Full Project Structure

```
breast_cancer_detection/
│
├── configs/
│   └── config.yaml                ← Master config (model, training, data)
│
├── data/
│   ├── raw/                       ← Place downloaded .pgm + Info.txt here
│   ├── normal/                    ← Auto-populated by setup_data.py
│   ├── benign/
│   └── malignant/
│
├── src/
│   ├── models/
│   │   ├── efficientnet.py        ← EfficientNet-B0 + CBAM Attention
│   │   ├── resnet.py              ← ResNet-50 with custom head
│   │   ├── densenet.py            ← DenseNet-121 with custom head
│   │   └── ensemble.py            ← Weighted soft-voting ensemble
│   │
│   ├── data/
│   │   ├── augmentations.py       ← Albumentations train/val pipelines
│   │   ├── preprocessing.py       ← CLAHE, ROI extraction, patch analysis
│   │   └── dataset.py             ← MIASDataset, stratified split, WeightedSampler
│   │
│   ├── training/
│   │   ├── trainer.py             ← Full engine: warmup, AMP, early stopping, TensorBoard
│   │   ├── losses.py              ← FocalLoss, CombinedLoss, CrossEntropy
│   │   └── metrics.py             ← Accuracy, AUC, F1, Sensitivity, Specificity
│   │
│   ├── explainability/
│   │   ├── gradcam.py             ← Grad-CAM + Grad-CAM++
│   │   └── lime_explainer.py      ← LIME superpixel explainer
│   │
│   └── utils/
│       ├── logger.py              ← Structured file + console logging
│       └── helpers.py             ← Config loader, seed, plot utilities
│
├── app/
│   ├── main.py                    ← Streamlit homepage
│   └── pages/
│       ├── 1_Analyze.py           ← Single image analysis + Grad-CAM
│       ├── 2_Batch_Analysis.py    ← Bulk screening + CSV export
│       └── 3_Model_Performance.py ← Training curves, ROC, confusion matrix
│
├── scripts/
│   ├── train.py                   ← Main training entry point
│   ├── predict.py                 ← Single image / batch inference CLI
│   ├── evaluate.py                ← Full test set evaluation
│   └── setup_data.py              ← Dataset download & organization
│
├── notebooks/
│   └── EDA.ipynb                  ← Exploratory data analysis
│
├── checkpoints/                   ← Saved model weights
├── logs/                          ← Training logs + TensorBoard
├── reports/                       ← Generated plots (ROC, CM, history)
│
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get the dataset
- Download Mini-MIAS from [Kaggle](https://www.kaggle.com/datasets/kmader/mias-mammography)
- Place `.pgm` files and `Info.txt` in `./data/raw/`
```bash
python scripts/setup_data.py
```

### 3. Train
```bash
# EfficientNet (default)
python scripts/train.py

# ResNet-50
python scripts/train.py --backbone resnet50

# Full ensemble (3 models)
python scripts/train.py --backbone ensemble --epochs 50
```

### 4. Run the demo
```bash
python -m streamlit run app/main.py
```

### 5. Batch predict (CLI)
```bash
python scripts/predict.py --folder ./data/test_images --output reports/results.csv
```

### 6. View TensorBoard
```bash
tensorboard --logdir logs/tensorboard
```

---

## 🧠 Architecture

```
Input (224×224×3)
        ↓
  EfficientNet-B0 Features
        ↓
  CBAM Attention (Channel + Spatial)
        ↓
  Global Average Pool
        ↓
  Dropout → Linear(1280→256) → BN → ReLU → Dropout → Linear(256→3)
        ↓
  Focal Loss (γ=2, class-weighted)
```

### Ensemble Mode
Three models vote together:
```
EfficientNet-B0 (40%) + ResNet-50 (30%) + DenseNet-121 (30%)
         → Weighted soft-voting → Final prediction
```

---

## 📊 Key Features

| Feature | Detail |
|---|---|
| **CBAM Attention** | Channel + Spatial attention on feature maps |
| **Focal Loss** | Handles class imbalance (Normal >> Malignant) |
| **Weighted Sampler** | Balanced batches during training |
| **Mixed Precision** | AMP for faster GPU training |
| **Warmup + Cosine LR** | Stable convergence |
| **Grad-CAM++** | Better localization than standard Grad-CAM |
| **LIME** | Superpixel-based explanations |
| **Stratified Split** | Prevents data leakage across classes |
| **ROI Extraction** | Removes dark background from mammograms |
| **Patch Analysis** | High-res mammogram support |

---

## 📈 Expected Results (Mini-MIAS)

| Metric | EfficientNet | Ensemble |
|---|---|---|
| Test Accuracy | ~78–84% | ~82–88% |
| AUC (macro) | ~0.87–0.92 | ~0.90–0.95 |

---

## 🎓 IEEE Paper References

1. Tan & Le, "EfficientNet: Rethinking Model Scaling for CNNs", ICML 2019  
2. Selvaraju et al., "Grad-CAM: Visual Explanations from DNNs", ICCV 2017  
3. Chattopadhay et al., "Grad-CAM++", WACV 2018  
4. Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018  
5. Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017  
6. Ribeiro et al., "Why Should I Trust You? LIME", KDD 2016  
7. Suckling et al., "The Mini-MIAS Database of Mammograms", 1994
