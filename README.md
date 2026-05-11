# Glaucoma Detection using Deep Learning with HPO

Untuk baca paper, lihat [Paper.pdf](pdfs/Paper.pdf).

> **Status: DISCONTINUED** — Proyek ini di-scrap karena kontribusi metodologis yang kurang kuat. Lihat bagian [Alasan Discontinue](#alasan-discontinue) untuk detail lengkap.

Proyek ini merupakan sistem deteksi glaukoma berbasis *deep learning* menggunakan citra fundus retina. Sistem ini mengimplementasikan berbagai teknik *preprocessing* gambar dan optimasi hyperparameter menggunakan **Optuna** untuk meningkatkan performa model **EfficientNetB0**.

## Deskripsi Project

Proyek ini bertujuan untuk mengembangkan model klasifikasi biner untuk mendeteksi glaukoma dari gambar fundus retina. Alur kerja utama terdiri dari:

1. **Preprocessing Dataset** - Berbagai teknik preprocessing diterapkan pada dataset:
   - No Preprocessing (gambar asli)
   - CLAHE (Contrast Limited Adaptive Histogram Equalization)
   - Ben Graham Normalization
   - Ben Graham Hard (dengan parameter lebih agresif)
   - Hybrid Ben Graham + CLAHE

2. **Dataset Balancing** - Menyeimbangkan jumlah sampel antara kelas Glaucoma dan Non-Glaucoma

3. **Hyperparameter Optimization (HPO)** - Menggunakan Optuna untuk mencari konfigurasi terbaik:
   - Learning rate
   - Dropout rate
   - Dense layer size
   - Fine-tuning cutoff

4. **Model Comparison** - Membandingkan performa semua model pada:
   - Internal test set
   - External test set (Drishti dataset)

### Struktur Project

```
Project_RSBP/
├── Glaucoma-datasets/           # Dataset gambar fundus
│   ├── combined/                # Dataset gabungan
│   │   ├── original/            # Gambar asli
│   │   └── Drishti_combined/    # Dataset eksternal
│   └── combined_split/          # Dataset yang sudah di-split (train/val/test)
├── preprocessor/                # Script preprocessing
│   ├── fixed/                   # Script preprocessing final
│   │   ├── p_hpo_bengraham.py
│   │   ├── p_hpo_bengraham_hard.py
│   │   ├── p_hpo_bg_clahe.py
│   │   ├── p_hpo_clahe.py
│   │   └── p_hpo_normal.py
├── hpo_training/                # Notebook HPO training
│   ├── cnn_tuned_hpo_*.ipynb    # Training untuk setiap preprocessing
│   ├── compare_*/               # Folder hasil model terbaik
│   └── model_compare_merged.ipynb  # Perbandingan semua model
├── ZZZ_diupload/                # File untuk di-upload/share
│   ├── balancer.py              # Script balancing dataset
│   └── preprocessor/            # Preprocessor scripts
├── requirements.txt             # Dependencies Python
└── README.md                    # File ini
```

---

## Instalasi

### Prasyarat
- Python 3.10+
- GPU dengan CUDA support (direkomendasikan)
- RAM minimal 16GB

### Langkah Instalasi

1. **Clone repository**
   ```bash
   git clone <repository-url>
   cd Project_RSBP
   ```

2. **Buat virtual environment**
   ```bash
   python -m venv venv
   ```

3. **Aktifkan virtual environment**
   
   **Windows:**
   ```bash
   venv\Scripts\activate
   ```
   
   **Linux/Mac:**
   ```bash
   source venv/bin/activate
   ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Dependencies Utama

| Package | Kegunaan |
|---------|----------|
| `tensorflow>=2.10` | Deep learning framework |
| `optuna` | Hyperparameter optimization |
| `opencv-python` | Image preprocessing |
| `scikit-learn` | Metrics evaluation |
| `pandas` | Data manipulation |
| `matplotlib` | Visualization |
| `seaborn` | Statistical visualization |

---

## Cara Menjalankan

### Alur Kerja (Workflow)

```mermaid
graph LR
    A[Dataset Asli] --> B[Balancing]
    B --> C[Preprocessing]
    C --> D[Split Train/Val/Test]
    D --> E[HPO Training]
    E --> F[Model Comparison]
```

---

### 1. Dataset Balancing

Sebelum preprocessing, seimbangkan dataset agar jumlah kelas Glaucoma dan Non-Glaucoma sama.

```bash
cd ZZZ_diupload
python balancer.py
```

**Konfigurasi dalam `balancer.py`:**
```python
SEED = 752817  # Seed untuk reproducibility
DATASET_DIR = Path("Glaucoma-datasets/combined/original")
```

---

### 2. Preprocessing

Pilih salah satu atau semua preprocessing sesuai kebutuhan:

| Preprocessing | Script | Deskripsi |
|---------------|--------|-----------|
| No Preprocess | `p_hpo_normal.py` | Hanya resize ke 256x256 |
| CLAHE | `p_hpo_clahe.py` | Contrast enhancement |
| Ben Graham | `p_hpo_bengraham.py` | Local contrast normalization (sigma=16, alpha=5) |
| Ben Graham Hard | `p_hpo_bengraham_hard.py` | Aggressive normalization (sigma=24, alpha=6) |
| Hybrid BG+CLAHE | `p_hpo_bg_clahe.py` | Kombinasi kedua teknik |

**Contoh menjalankan Ben Graham preprocessing:**
```bash
cd preprocessor/fixed
python p_hpo_bengraham_hard.py
```

**Konfigurasi dalam script:**
```python
INPUT_ROOT  = Path(r"E:\Project_RSBP\Glaucoma-datasets\combined\original")
BASE_OUTPUT = Path(r"E:\Project_RSBP\Glaucoma-datasets\combined\hpo_bengraham_hard")
OUTPUT_SIZE = 256           # Resize target
SIGMA       = 24            # Gaussian blur radius
ALPHA       = 6.0           # Contrast gain
NUM_WORKERS = 8             # Jumlah CPU cores
```

---

### 3. HPO Training

Setelah preprocessing, jalankan HPO training menggunakan Jupyter Notebook:

```bash
jupyter notebook hpo_training/cnn_tuned_hpo_bg_clahe.ipynb
```

**Notebook yang tersedia:**

| Notebook | Preprocessing |
|----------|---------------|
| `cnn_tuned_hpo_nopreprocess.ipynb` | No preprocessing |
| `cnn_tuned_hpo_clahe.ipynb` | CLAHE |
| `cnn_tuned_hpo_bg.ipynb` | Ben Graham |
| `cnn_tuned_hpo_bg_hard.ipynb` | Ben Graham Hard |
| `cnn_tuned_hpo_bg_clahe.ipynb` | Hybrid BG+CLAHE |

**Hyperparameters yang dioptimasi:**
```python
hparams = {
    "lr": trial.suggest_float("lr", 1e-5, 1e-3, log=True),
    "dropout": trial.suggest_float("dropout", 0.1, 0.5),
    "dense_units": trial.suggest_categorical("dense_units", [128, 256, 512]),
}
```

**Output:**
- Model terbaik disimpan di folder `compare_*/best_cnn_HPO.keras`
- Log Optuna untuk analisis

---

### 4. Model Comparison

Setelah semua model ditraining, bandingkan performanya:

```bash
jupyter notebook hpo_training/model_compare_merged.ipynb
```

**Metrics yang dievaluasi:**
- AUC (Area Under Curve)
- Accuracy
- F1-Score (macro)
- Precision & Recall
- Confusion Matrix

---

## Contoh Penggunaan

### Contoh 1: Pipeline Lengkap

```python
# 1. Balance dataset
from pathlib import Path
import random
import os

SEED = 752817
random.seed(SEED)
DATASET_DIR = Path("Glaucoma-datasets/combined/original")

# ... (lihat balancer.py untuk implementasi lengkap)

# 2. Preprocessing
from preprocessor.fixed.p_hpo_bengraham_hard import process_tree

INPUT_ROOT = Path("Glaucoma-datasets/combined/original")
OUTPUT_ROOT = Path("Glaucoma-datasets/combined/hpo_bengraham_hard")
process_tree(INPUT_ROOT, OUTPUT_ROOT)
```

### Contoh 2: Load Model dan Prediksi

```python
import tensorflow as tf
import numpy as np

# Load model
model = tf.keras.models.load_model(
    "hpo_training/compare_bg_clahe/best_cnn_HPO.keras",
    compile=False
)

# Prediksi single image
def predict_glaucoma(image_path):
    img = tf.keras.utils.load_img(image_path, target_size=(256, 256))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    
    prediction = model.predict(img_array)[0][0]
    label = "Glaucoma" if prediction >= 0.5 else "Non-Glaucoma"
    
    return {
        "label": label,
        "confidence": float(prediction if prediction >= 0.5 else 1 - prediction)
    }

# Contoh penggunaan
result = predict_glaucoma("path/to/fundus_image.jpg")
print(f"Hasil: {result['label']} (Confidence: {result['confidence']:.2%})")
```

### Contoh 3: Evaluasi Model pada Dataset Baru

```python
import tensorflow as tf
from sklearn.metrics import roc_auc_score, accuracy_score

# Load dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    "path/to/test/dataset",
    label_mode="binary",
    image_size=(256, 256),
    batch_size=32,
    shuffle=False
)

# Load model
model = tf.keras.models.load_model("hpo_training/compare_bg_clahe/best_cnn_HPO.keras")

# Evaluasi
y_true, y_prob = [], []
for X, y in test_ds:
    p = model.predict(X, verbose=0).ravel()
    y_true.extend(y.numpy().astype(int))
    y_prob.extend(p)

y_pred = [1 if p >= 0.5 else 0 for p in y_prob]

print(f"AUC: {roc_auc_score(y_true, y_prob):.4f}")
print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
```

---

## Hasil Eksperimen

### Internal Test Set

| Preprocessing | AUC | Accuracy | F1 (macro) |
|---------------|-----|----------|------------|
| No Preprocessing | 0.8858 | 77.73% | 0.7771 |
| CLAHE | 0.8823 | 78.64% | 0.7863 |
| BenGraham | 0.8827 | 78.18% | 0.7807 |
| BenGraham-Hard | 0.8758 | 71.59% | 0.6988 |
| **Hybrid-BG+CLAHE** | **0.8886** | **80.23%** | **0.8022** |

### External Test Set (Drishti)

| Preprocessing | AUC | Accuracy | F1 (macro) |
|---------------|-----|----------|------------|
| No Preprocessing | 0.6779 | 50.50% | 0.5045 |
| CLAHE | 0.7894 | 59.41% | 0.5861 |
| BenGraham | 0.8060 | 63.37% | 0.6284 |
| BenGraham-Hard | 0.7912 | **79.21%** | **0.7534** |
| **Hybrid-BG+CLAHE** | **0.8364** | 71.29% | 0.6957 |

---

## Alasan Discontinue

Proyek ini di-discontinue karena beberapa kelemahan fundamental yang membuat kontribusi riset tidak cukup kuat:

### 1. Kurang Banyak Metode yang Dibandingkan

Hanya 2-3 teknik preprocessing inti yang diuji (CLAHE, Ben Graham, Hybrid), padahal paper sendiri meng-cite metode lain yang relevan tapi tidak diimplementasi:

| Metode yang tidak diuji | Relevansi |
|---|---|
| Retinex-based normalization | Di-cite dari Song et al. 2021, terbukti efektif, tapi tidak diuji |
| Harikrishnan preprocessing | Disebut di related work (Minarno et al.) tapi tidak dicoba |
| Usuyama preprocessing | Juga disebut di related work tapi tidak diimplementasi |
| Color normalization (Reinhard, Macenko) | Standar di medical imaging |
| Learned preprocessing (neural) | Disebutkan di future work sendiri |

Untuk klaim "effectiveness analysis comparison," benchmark yang hanya membandingkan 2-3 metode terlalu sempit.

### 2. Terlalu General, Kurang Spesifik

- Tidak ada metode atau arsitektur baru yang diusulkan — semua komponen off-the-shelf (EfficientNet-B0, CLAHE standar, Ben Graham dari Kaggle)
- Hybrid approach hanya sequential combination tanpa modifikasi atau novelty
- Lebih terasa seperti ablation study preprocessing daripada paper dengan kontribusi metodologis yang jelas

### 3. Hanya 1 Arsitektur CNN

Eksperimen hanya menggunakan EfficientNet-B0. Tanpa pengujian pada arsitektur lain (ResNet, VGG, Vision Transformer, dll.), tidak bisa di-generalize apakah temuan preprocessing ini berlaku secara universal atau hanya spesifik untuk EfficientNet-B0.

### 4. Hasil Tidak Cukup Impresif

- Accuracy internal terbaik hanya ~80% — rendah untuk binary classification
- AUC terbaik 0.89 (internal) dan 0.84 (external) — decent tapi bukan state-of-the-art
- Gap antar metode kecil (~2-5% accuracy) — sulit berargumen bahwa preprocessing choice punya significant impact

### 5. Limitasi yang Diakui Sendiri

Paper secara eksplisit menyebutkan keterbatasan:
- Hanya satu arsitektur backbone
- External dataset (Drishti-GS) terlalu kecil untuk kesimpulan cross-domain yang kuat
- Tidak ada segmentasi optic disc/cup yang bisa meningkatkan fokus pada region diagnostik
- Tidak ada domain adaptation

---

## Referensi

- Ben Graham Preprocessing: [Kaggle Diabetic Retinopathy Competition](https://www.kaggle.com/c/diabetic-retinopathy-detection/discussion/15801)
- EfficientNet: [Tan & Le, 2019](https://arxiv.org/abs/1905.11946)
- Optuna: [Akiba et al., 2019](https://arxiv.org/abs/1907.10902)

---

## Lisensi

Project ini dibuat untuk keperluan penelitian akademis.
