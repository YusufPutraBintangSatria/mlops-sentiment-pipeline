# 🚀 ML Pipeline: Sentiment Analysis Ulasan Game Mobile

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![TFX](https://img.shields.io/badge/TFX-1.15.0-orange?logo=tensorflow)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?logo=tensorflow)
![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED?logo=docker)
![Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen)

> End-to-end Machine Learning Pipeline untuk klasifikasi sentimen ulasan game mobile menggunakan **TensorFlow Extended (TFX)** dan deployment dengan **TensorFlow Serving**.

---

## 📋 Daftar Isi

- [Tentang Proyek](#tentang-proyek)
- [Dataset](#dataset)
- [Arsitektur Pipeline](#arsitektur-pipeline)
- [Tech Stack](#tech-stack)
- [Struktur Proyek](#struktur-proyek)
- [Cara Menjalankan](#cara-menjalankan)
- [Hasil Model](#hasil-model)
- [API Prediction](#api-prediction)

---

## 📌 Tentang Proyek

Proyek ini membangun **production-ready ML pipeline** untuk menganalisis sentimen ulasan game mobile secara otomatis. Pipeline mencakup seluruh tahapan MLOps mulai dari data ingestion, validasi, preprocessing, training, evaluasi, hingga deployment model.

**Masalah yang diselesaikan:** Developer game membutuhkan cara otomatis untuk memahami sentimen pemain dari ribuan ulasan yang masuk setiap harinya — apakah positif, negatif, atau netral — agar bisa mengambil keputusan pengembangan yang tepat dan cepat.

**Solusi:** Pipeline ML otomatis yang dapat memproses ulasan teks secara end-to-end dengan komponen yang modular, reproducible, dan siap di-deploy ke production.

---

## 📊 Dataset

| Info | Detail |
|---|---|
| Sumber | Dataset ulasan game mobile (Bahasa Indonesia) |
| Jumlah data | 3.468 baris |
| Fitur | `content` (teks ulasan), `sentiment` (label) |
| Label | `positif` (1.937), `negatif` (1.531), `netral` |
| Missing values | Tidak ada |

---

## 🏗️ Arsitektur Pipeline

```
Data CSV
   │
   ▼
┌─────────────────┐
│  ExampleGen     │  ← Memuat dan membagi dataset (train/eval)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ StatisticsGen   │  ← Menghitung statistik dataset
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   SchemaGen     │  ← Membuat skema data otomatis
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ExampleValidator │  ← Validasi data terhadap skema
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Transform     │  ← Preprocessing: lowercase, label encoding
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Trainer      │  ← Training model neural network
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Resolver     │  ← Mencari model terbaik sebelumnya
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Evaluator     │  ← Evaluasi & validasi performa model
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│     Pusher      │  ← Deploy model ke serving directory
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  TF Serving     │  ← REST API untuk prediction request
│  (Docker)       │
└─────────────────┘
```

---

## 🧠 Arsitektur Model

```
Input (string teks)
   │
   ▼
Hashing Layer (10.000 bins)
   │
   ▼
Embedding Layer (dim=16)
   │
   ▼
Global Average Pooling 1D
   │
   ▼
Dense (64, ReLU)
   │
   ▼
Dropout (0.3)
   │
   ▼
Dense (3, Softmax)  ← Output: [negatif, positif, netral]
```

**Metrik Evaluasi:** SparseCategoricalAccuracy dengan threshold minimum 0.5

---

## 🛠️ Tech Stack

| Teknologi | Versi | Kegunaan |
|---|---|---|
| Python | 3.10 | Bahasa pemrograman utama |
| TensorFlow Extended (TFX) | 1.15.0 | ML Pipeline framework |
| TensorFlow | 2.15.0 | Model training |
| Apache Beam | 2.53.0 | Distributed data processing |
| TensorFlow Serving | Latest | Model deployment |
| Docker | Latest | Containerization |
| Jupyter Notebook | 6.5.6 | Development environment |

---

## 📁 Struktur Proyek

```
proyek-mlops/
├── ypbintangs-pipeline/          # Artifacts hasil pipeline TFX
│   ├── CsvExampleGen/
│   ├── StatisticsGen/
│   ├── SchemaGen/
│   ├── ExampleValidator/
│   ├── Transform/
│   ├── Trainer/
│   ├── Evaluator/
│   ├── Pusher/
│   └── serving_model/            # Model siap serving
├── modules/
│   ├── trainer.py                # Module training
│   └── transform.py              # Module preprocessing
├── image/
│   └── Screenshot TF Serving.jpg # Bukti TF Serving berjalan
├── serving_model_dir/            # Directory serving model
├── ypbintangs-pipeline.ipynb     # Notebook pipeline utama
├── ypbintangs-testing.ipynb      # Notebook testing & prediction
├── Dockerfile                    # Docker config untuk TF Serving
├── README.md
└── requirements.txt
```

---

## ▶️ Cara Menjalankan

### Prerequisites
- Docker Desktop terinstall dan berjalan
- Git

### 1. Clone repository
```bash
git clone https://github.com/ypbintangs/mlops-sentiment-pipeline.git
cd mlops-sentiment-pipeline
```

### 2. Jalankan Jupyter via Docker
```bash
docker run -it --rm -p 8888:8888 \
  -v $(pwd):/workspace \
  --entrypoint bash \
  tensorflow/tfx:1.15.0
```

Di dalam container:
```bash
jupyter notebook --ip=0.0.0.0 --port=8888 --allow-root \
  --no-browser --notebook-dir=/workspace \
  --NotebookApp.token='' --NotebookApp.password=''
```

Buka browser: `http://localhost:8888`

### 3. Jalankan Pipeline
Buka `ypbintangs-pipeline.ipynb` dan jalankan semua cell.

### 4. Deploy dengan TF Serving
```bash
docker run -d --name tfserving -p 8501:8501 \
  -v "$(pwd)/ypbintangs-pipeline/serving_model:/models/sentiment" \
  -e MODEL_NAME=sentiment \
  tensorflow/serving
```

---

## 📈 Hasil Model

| Metrik | Train | Validation |
|---|---|---|
| Loss | 1.0752 | 1.0601 |
| Accuracy | 65.56% | **71.43%** |

Model berhasil mencapai validasi akurasi **71.43%** dengan training hanya 100 steps menggunakan arsitektur ringan berbasis hashing + embedding.

---

## 🔌 API Prediction

Setelah TF Serving berjalan, kirim prediction request via REST API:

```bash
curl -X POST http://localhost:8501/v1/models/sentiment:predict \
  -H "Content-Type: application/json" \
  -d '{
    "signature_name": "serving_default",
    "inputs": {
      "content_xf": [["game ini sangat bagus dan menyenangkan"]]
    }
  }'
```

**Response:**
```json
{
  "outputs": [[0.346, 0.327, 0.327]]
}
```

Label mapping: `index 0 = negatif`, `index 1 = positif`, `index 2 = netral`

---

## 🏆 Pencapaian

- ✅ Submission diterima Dicoding dengan nilai **⭐⭐⭐⭐ (4/5 bintang)**
- ✅ Menerapkan TF Serving deployment dengan Docker
- ✅ Membuat testing notebook untuk prediction request
- ✅ Pipeline reproducible dan production-ready

---

## 👤 Author

**Yusuf Putra Bintang Satria**
- Dicoding: [ypbintangs](https://www.dicoding.com/users/ypbintangs)
- LinkedIn: [linkedin.com/in/ypbintangs](https://www.linkedin.com/in/bintang-satria-data/)
- GitHub: [github.com/ypbintangs](https://github.com/YusufPutraBintangSatria/)

---

*Proyek ini dibuat sebagai bagian dari kelas Machine Learning Operations (MLOps) di Dicoding Indonesia.*
