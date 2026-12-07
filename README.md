# 🫁 RadiologyAssistant: Multimodal Deep Learning & Vector-Indexed Retrieval (CSE465)

[![Live Web App](https://img.shields.io/badge/Live_Demo-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://cse465.vercel.app)
[![Database](https://img.shields.io/badge/Vector_DB-Supabase_pgvector-3ECF8E?style=for-the-badge&logo=supabase&logoColor=white)](https://supabase.com)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch_ResNet50-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle_IU_CXR-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university)

> **RadiologyAssistant** is an end-to-end multimodal deep learning pipeline that unifies Computer Vision (PyTorch ResNet50), Natural Language Processing (LSTM with Bahdanau Spatial Attention), and High-Dimensional Vector Search (Supabase `pgvector` with HNSW indexing) for real-time Chest X-Ray diagnostic report generation and similar case retrieval.

---

## 👥 Academic Information
- **Course**: CSE465 — Neural Networks & Deep Learning (Section 4)
- **Institution**: North South University (Dept. of Electrical & Computer Engineering)
- **Supervised By**: **Dr. Mohammad Ashrafuzzaman Khan**
- **Developed By**:
  1. **Tanushree Das**
  2. **Asif Ahmed**

---

## 🌟 Key Features & Pipeline Overview

```
               ┌─────────────────────────────────────────────────────────────┐
               │                     QUERY CHEST X-RAY                       │
               └──────────────────────────────┬──────────────────────────────┘
                                              │
                     [256x256 Bilinear Resize + 224x224 Center Crop]
                                              │
                                              ▼
               ┌─────────────────────────────────────────────────────────────┐
               │         DEEP FEATURE ENCODER (ResNet50 Backbone)            │
               │         - 2048-D Bottleneck -> Linear Projection Head       │
               │         - Extracts 512-D L2-Normalized Feature Vector       │
               └──────────────────────────────┬──────────────────────────────┘
                                              │
                      ┌───────────────────────┴───────────────────────┐
                      ▼                                               ▼
     ┌──────────────────────────────────┐            ┌──────────────────────────────────┐
     │    LSTM + ATTENTION DECODER      │            │     SUPABASE VECTOR DATABASE     │
     │  - Bahdanau Spatial Attention    │            │  - pgvector HNSW Cosine Index    │
     │  - Autoregressive Generation     │            │  - 7,426 Cases (halfvec(512))    │
     │  - Synthesizes Findings/Report   │            │  - Sub-15ms Nearest Neighbors    │
     └────────────────┬─────────────────┘            └────────────────┬─────────────────┘
                      │                                               │
                      └───────────────────────┬───────────────────────┘
                                              ▼
               ┌─────────────────────────────────────────────────────────────┐
               │                 FASTAPI & VERCEL INTERFACE                  │
               │  - Classification Badge (Normal vs Abnormal: 94.91% Acc)   │
               │  - AI Diagnostic Caption + Top-8 Similar Historical Cases   │
               └─────────────────────────────────────────────────────────────┘
```

---

## 📊 Empirical Results & Metrics

| Domain | Metric | Measured Score | Clinical Context |
| :--- | :--- | :---: | :--- |
| **Classification** | Test Accuracy | **94.91%** | Robust separation of Normal vs Abnormal manifolds |
| **Vector Retrieval** | Precision@1 | **89.83%** | First retrieved historical case is diagnostically aligned |
| **Vector Retrieval** | Precision@10 | **89.76%** | High consistency across Top-10 retrieved cases |
| **Vector Retrieval** | Mean Average Precision (mAP@10) | **91.34%** | Optimal ranking quality in high-dimensional space |
| **System Latency** | End-to-End Query | **< 150 ms** | Real-time clinical decision-support speed |

---

## 📁 Repository Structure

```
.
├── api/
│   ├── __init__.py
│   └── search.py                     # FastAPI serverless inference & Supabase pgvector RPC
├── artifacts/
│   ├── confusion_matrix.png          # Empirical confusion matrix
│   ├── training_history.png          # Model loss & accuracy curves
│   ├── umap_baseline.png             # Untrained ImageNet representation
│   ├── umap_finetuned.png            # Fine-tuned 512-D latent space manifold
│   ├── retrieval_metrics.png         # Precision@K & mAP comparison chart
│   ├── metrics.json                  # Quantitative benchmark output
│   ├── labels.json                   # Class mapping
│   ├── preprocessing.json            # Normalization & image crop parameters
│   └── vocab.json                    # Medical vocabulary token space
├── caption_generation/
│   └── train_caption_decoder.py      # LSTM + Bahdanau Attention training notebook
├── feature_extraction/
│   └── train_feature_extractor.py    # PyTorch ResNet50 training & embedding generation
├── vector_indexing/
│   ├── export_and_index.py           # ONNX model export & artifact packaging
│   └── upload_to_supabase.py         # Batch vector & metadata ingestion into pgvector
├── supabase/
│   └── schema.sql                    # SQL DDL for xray_cases table, HNSW index & RPC
├── .env.example                      # Template for Supabase credentials
├── index.html                        # Modern Tailwind CSS web application
├── main.py                           # Vercel entrypoint (re-exports `app`)
├── CSE465_Academic_Presentation_InDepth.pptx # Comprehensive presentation slide deck
├── pyproject.toml                    # Serverless Python build specification
├── requirements.txt                  # Runtime dependencies (Vercel)
├── requirements-kaggle.txt           # Training dependencies (Kaggle)
├── .python-version                   # Python 3.12 on Vercel
├── vercel.json                       # Vercel project config
├── DEPLOY.md                         # Step-by-step Vercel deployment guide
└── README.md                         # Project documentation
```

---

## 🚀 Quickstart & Local Setup

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/YOUR_USERNAME/radiology-assistant.git
cd radiology-assistant
pip install -r requirements.txt          # runtime / Vercel dependencies
# For the Kaggle training notebooks: pip install -r requirements-kaggle.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `supabase/.env` and supply your Supabase project keys:
```bash
SUPABASE_URL="https://your-project.supabase.co"
SUPABASE_SERVICE_KEY="your-service-role-key"
```

### 3. Run Vector Database Setup
In your Supabase SQL Editor, execute `supabase/schema.sql` to initialize the `vector` extension, table schemas, and HNSW similarity function:
```sql
CREATE EXTENSION IF NOT EXISTS vector;
-- Run PART A from supabase/schema.sql
```

### 4. Launch Local Development Server
```bash
uvicorn api.search:app --reload --port 8000
```
Open `http://localhost:8000` in your browser.

> **Deploying to Vercel:** see `DEPLOY.md`. The Vercel entrypoint is `main.py` (`main:app`), which re-exports the FastAPI `app` from `api/search.py`.

---

## 🎓 Academic Defense Slide Deck
The complete PowerPoint presentation with mathematical derivations, architecture diagrams, and empirical figures is available in:
📁 **`CSE465_Academic_Presentation_InDepth.pptx`**

---

## ⚠️ Academic Disclaimer
*This project is built for educational and research purposes as part of the CSE465 curriculum using public, de-identified Indiana University CXR data. It is not a certified medical device and should not be used as a substitute for professional clinical diagnosis.*
