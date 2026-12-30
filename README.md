<div align="center">
  <img src="frontend/assets/mailguard-logo.png" alt="MailGuard Logo" width="96" />

  <h1>MailGuard – Intelligent Phishing Email Detection System</h1>

  <p><strong>"An ML-powered email security platform designed to identify phishing threats and protect users from malicious emails."</strong></p>

  <p>
    <img alt="Python" src="https://img.shields.io/badge/Python-3.10.11-3776AB?logo=python&logoColor=white" />
    <img alt="Django" src="https://img.shields.io/badge/Django-5.2.20-092E20?logo=django&logoColor=white" />
    <img alt="DRF" src="https://img.shields.io/badge/DRF-3.18.3-A30000" />
    <img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow-2.10.1-FF6F00?logo=tensorflow&logoColor=white" />
    <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.11.0%2Bcu128-EE4C2C?logo=pytorch&logoColor=white" />
    <img alt="Transformers" src="https://img.shields.io/badge/Transformers-5.20.2-FFD21E?logo=huggingface&logoColor=black" />
    <img alt="Status" src="https://img.shields.io/badge/Status-Academic%20Research%20Prototype-blue" />
  </p>
</div>

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Technology Stack](#2-technology-stack)
3. [Dataset Information](#3-dataset-information)
4. [Data Preprocessing and Feature Extraction](#4-data-preprocessing-and-feature-extraction)
5. [Machine Learning Models](#5-machine-learning-models)
6. [Super-Ensemble Model](#6-super-ensemble-model)
7. [Model Evaluation](#7-model-evaluation)
8. [Email Classification System](#8-email-classification-system)
9. [System Architecture](#9-system-architecture)
10. [Frontend Features](#10-frontend-features)
11. [Backend and API Documentation](#11-backend-and-api-documentation)
12. [Project Directory Structure](#12-project-directory-structure)
13. [Installation and Setup](#13-installation-and-setup)
14. [How to Use MailGuard](#14-how-to-use-mailguard)
15. [Results and Performance](#15-results-and-performance)
16. [Security Features](#16-security-features)
17. [Limitations and Future Scope](#17-limitations-and-future-scope)
18. [Contribution and License](#18-contribution-and-license)

---

## 1. Project Overview

**MailGuard** is an end-to-end machine learning and cybersecurity platform that analyzes email content, raw RFC 5322 headers, URLs, and sender domain attributes to classify messages as **Legitimate**, **Suspicious**, or **Phishing**.

### Main Objective
To combine deep learning NLP models (CNNs, RNNs, Attention-BiLSTM, BERT, and RoBERTa) with structured security feature engineering inside a clean web application backed by a modular **Django REST Framework** API.

### Problem Statement
Phishing emails mimic legitimate services, IT departments, banks, and colleagues to steal credentials, money, or sensitive data. Simple keyword blocklists fail against reworded attacks, spoofed headers, and obfuscated links.

### Proposed Solution
MailGuard provides:
- **Multi-track ML & Deep Learning pipeline** spanning 16 trained artifacts (text-only Keras baselines, soft voting & stacking ensembles, URL/extended-21 multimodal networks, fine-tuned BERT, fine-tuned RoBERTa, and Hybrid RoBERTa).
- **7-Model Super-Ensemble** combining 5 Keras neural architectures (`CNN`, `BiLSTM`, `GRU`, `BiGRU`, `Attention BiLSTM`) with fine-tuned `BERT` and `RoBERTa` transformers.
- **Complete 21-Feature Security Extractor (Table 3.4)** parsing real `.eml` files (`From`, `Reply-To`, `Return-Path`, `Received` hops, `Authentication-Results`, `SPF`, `DKIM`, `Message-ID`, `X-Mailer`), URL anomalies, and sender domain characteristics.
- **Production-style SaaS Web Interface** (pure HTML/CSS/JavaScript with Dark & Light modes) served through a **Django REST API** with JWT authentication, private scan history, live database analytics, forensics, Swagger docs, and downloadable PDF reports.

### Key Features
- Analyze pasted email text, raw RFC 5322 headers, or uploaded `.eml` / `.txt` files (≤ 5 MB).
- Switch live between **Super-Ensemble (All 7 Models)**, **Extended 21-Feature CNN+BiLSTM**, **Keras Soft Voting (5 Models)**, **BERT**, and **RoBERTa**.
- Percentage-based 3-tier classification: **Legitimate (`< 40%`)**, **Suspicious (`40% – 60%`)**, **Phishing (`> 60%`)**.
- Per-model probability & vote breakdown table plus rule-based security risk flags.
- Email Forensics panel displaying strict `Passed` / `Failed` / `Not available` / `Not verified` statuses for SPF, DKIM, and DMARC.
- JWT authentication, owner-scoped Scan History, live DB Dashboard Analytics, JSON/CSV/PDF report exports, and Swagger/OpenAPI documentation (`/api/docs/`).

### Real-World Applications
- Academic cybersecurity and NLP research benchmarking.
- SOC analyst email triage and header forensics training.
- Interactive phishing awareness demonstrations.

### How MailGuard Identifies Phishing Emails
1. **Text Cleaning & Tokenization:** HTML stripping, URL/email placeholder normalization (`URLTOKEN`, `EMAILTOKEN`), Keras integer tokenization (`MAX_LEN=256`) for deep learning tracks, and Hugging Face subword tokenization (`max_length=256`) for BERT/RoBERTa.
2. **Security Feature Extraction:** Parses email headers, links (including HTML `<a href>`), and sender domains into structured numerical indicators (`src/extended_features.py`).
3. **Parallel Inference:** Executes PyTorch transformers (`bert_env`, CUDA when available) and a persistent Keras subprocess worker (`venv`, CPU) without dependency conflicts.
4. **Ensemble Aggregation:** Computes the weighted phishing probability (`60% Keras Soft Voting + 25% BERT + 15% RoBERTa`) and maps it through the `< 40%` / `40%–60%` / `> 60%` classification rules.

---

## 2. Technology Stack

All versions below are verified directly from the project's `requirements.txt` and installed virtual environments (`venv` and `bert_env`).

### Dual-Environment ML Isolation
Because TensorFlow `2.10.1` requires `numpy==1.23.5` while PyTorch `2.11.0+cu128` uses `numpy==2.2.6`, MailGuard cleanly separates them across two Python `3.10.11` environments bridged by `src/keras_ensemble_worker.py` over JSON-lines stdin/stdout:

| Category | Technology | Verified Version | Environment / Usage |
|---|---|---|---|
| **Programming Languages** | Python | `3.10.11` | ML, feature extraction, Django API, Streamlit |
| | HTML5 / CSS3 / JavaScript (ES6+) | Vanilla | Production frontend (`frontend/`) |
| **Frontend** | Custom SaaS Dashboard UI | Vanilla HTML/CSS/JS | Dark & Light theme, inline SVG charts (`frontend/`) |
| | Streamlit | `1.19.0` (`venv`) / `1.65.0` (`bert_env`) | Legacy/alternative UI (`app.py`) |
| | Altair | `4.2.2` (`venv`) | Streamlit chart support |
| **Backend & API** | Django | `5.2.20` | Primary backend framework (`mailguard_backend/`) |
| | Django REST Framework | `3.18.3` | REST API layer |
| | djangorestframework-simplejwt | `5.5.1` | JWT auth + refresh token blacklisting |
| | django-cors-headers | `4.9.0` | CORS configuration |
| | drf-spectacular | `0.30.0` | OpenAPI 3 schema & Swagger UI (`/api/docs/`) |
| | python-dotenv | `1.2.5` | `.env` configuration loading |
| | ReportLab | `5.1.0` | Downloadable PDF security reports |
| | Starlette / Uvicorn | Installed in `bert_env` | Legacy lightweight server (`web_server.py`) |
| **Database** | SQLite3 | Built-in | Development database (`mailguard_backend/db.sqlite3`) |
| | PostgreSQL | Configurable via `.env` | Production-ready config in `config/settings.py` (requires `psycopg[binary]`) |
| **Deep Learning (Keras Track)** | TensorFlow | `2.10.1` | `venv` (CPU in this environment) |
| | Keras | `2.10.0` | CNN, LSTM, GRU, BiLSTM, BiGRU, Attention BiLSTM, Multimodal |
| | Protobuf / h5py | `3.19.6` / `3.16.0` | TF 2.10 compatibility & HDF5 `.keras` storage |
| **Deep Learning (Transformer Track)** | PyTorch | `2.11.0+cu128` | `bert_env` (CUDA on NVIDIA GeForce RTX 3050 Laptop GPU) |
| | Hugging Face Transformers | `5.20.2` | `bert-base-uncased` & `roberta-base` fine-tuning & inference |
| | Accelerate | `1.15.0` | Installed in `bert_env` |
| **Data & Classical ML** | NumPy | `1.23.5` (`venv`) / `2.2.6` (`bert_env`) | Array processing |
| | Pandas | `2.3.3` | Dataset cleaning, feature tables, CSV I/O |
| | Scikit-learn | `1.7.2` | Stratified splitting, `StandardScaler`, `LabelEncoder`, `LogisticRegression`, `RandomForestClassifier`, metrics |
| | SciPy / Joblib | `1.15.3` / `1.6.0` | Scientific ops & scaler/model serialization |
| | Hugging Face Datasets | `5.2.0` | Downloading source dataset |
| **Visualization** | Matplotlib / Seaborn | `3.10.9` / `0.13.2` | EDA plots, accuracy curves, confusion matrices |
| **Standard Library Parsing** | `email` (`BytesParser`/`Parser`), `re`, `urllib.parse`, `ipaddress` | Python 3.10 stdlib | RFC 5322 `.eml` header, MIME, URL & IP extraction |

---

## 3. Dataset Information

### Primary Training & Evaluation Dataset
- **Dataset:** [Phishing Email Dataset – Hugging Face (`zefang-liu/phishing-email-dataset`)](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset)
- **Local Raw File:** `dataset/raw/Phishing_Email.csv`
- **Target Column:** `Email Type` (`Safe Email` vs. `Phishing Email`)
- **Input Columns:** `Email Text` (raw body text; no RFC 5322 email header columns)

#### Cleaning & Validation Funnel (Verified Directly From Disk)

| Stage | File | Records | Details |
|---|---|---:|---|
| Raw dataset | `dataset/raw/Phishing_Email.csv` | `18,650` | `16` missing `Email Text`, `1,112` duplicate texts |
| Conflicting-label removal | `dataset/processed/conflicting_emails.csv` | `533` rows removed | **1 unique text:** literally `'empty'` (`335` Phishing, `198` Safe) |
| Cleaned dataset | `dataset/processed/clean_phishing_emails.csv` | `17,513` | After null, empty, conflict, and duplicate removal |
| Corrupted outlier removal | `dataset/processed/excluded_corrupted_emails.csv` | `1` row removed | `Safe Email`, `17,036,692` chars (Jupyter notebook JSON markers) |
| **Final validated dataset** | `dataset/processed/validated_emails.csv` | **`17,512`** | Ready for stratified train/test splitting |

#### Final Class Distribution & Train/Test Split (`80:20`, Stratified, `random_state=42`)

| Category | Total Records | Share (%) | Training Split (`80%`) | Validation Slice (last `10%` of train) | Testing Split (`20%`) |
|---|---:|---:|---:|---:|---:|
| **Safe Email** | `10,976` | `62.68%` | `8,780` | `865` | `2,196` |
| **Phishing Email** | `6,536` | `37.32%` | `5,229` | `536` | `1,307` |
| **Total** | **`17,512`** | **`100.00%`** | **`14,009`** | **`1,401`** | **`3,503`** |

> **Label Encoding Note:** Keras tracks (A, B, C, E) encode `Phishing Email = 0`, `Safe Email = 1` (via `LabelEncoder`). Transformer tracks (`bert_processed/`, `roberta_processed/`, `hybrid_processed/`) encode **`Safe Email = 0`, `Phishing Email = 1`**. Both `ml_integration/model_adapter.py` and this README normalize all metrics to treat **Phishing** as the positive class.

#### URL Coverage in Validated Dataset (`dataset/processed/emails_with_url_features.csv`)
- **Total extracted URLs:** `13,405` (`2` invalid URLs)
- **Emails with ≥ 1 URL:** `4,073` (`23.26%`) — **no URL:** `13,439` (`76.74%`)
- **Safe emails with ≥ 1 URL:** `3,326 / 10,976` (**`30.30%`**)
- **Phishing emails with ≥ 1 URL:** `747 / 6,536` (**`11.43%`**)

*(Because legitimate emails in this corpus are ~2.65× more likely to contain URLs than phishing emails, URL-only features carry an inverted shortcut — documented further in [Section 15](#15-results-and-performance).)*

### External Synthetic Validation Set (Out-of-Distribution Testing)
- **File:** `dataset/external_validation/Phishing_validation_emails_v4.csv`
- **Metadata:** `dataset/external_validation/phishing_v4_metadata.csv`
- **Records:** `2,000` (`1,000` Phishing across 18 intents / `1,000` Safe across 18 intents)
- **URL presence:** `1,174` with URL (`58.7%`), `826` without URL (`41.3%`)
- **Usage:** Evaluation-only out-of-distribution stress test (never used for training).

### Additional Preprocessed Feature Datasets Present in `dataset/`
| Directory | Model / Features | Samples |
|---|---|---:|
| `dataset/bert_processed/` | `google-bert/bert-base-uncased` tokenized tensors (`max_length=256`) | `14,009` train / `3,503` test |
| `dataset/roberta_processed/` | `FacebookAI/roberta-base` tokenized tensors (`max_length=256`) | `14,009` train / `3,503` test |
| `dataset/hybrid_processed/` | RoBERTa tokens + `18` engineered text/URL/urgency/money/punctuation features | `14,009` train / `3,503` test |
| `dataset/processed/multimodal/` | Keras tokens + `14` URL features (`url_scaler.pkl`) | `14,009` train / `3,503` test |
| `dataset/processed/extended21/` | `21` Table 3.4 features (`extended_scaler.pkl`, `feature_coverage.json`) | `14,009` train / `3,503` test |

#### Dataset Visualizations
| Class Distribution | Email Length (Log Scale) | Word Count (Log Scale) |
|---|---|---|
| ![Class Distribution](results/class_distribution.png) | ![Email Length Log](results/email_length_log.png) | ![Word Count Log](results/word_count_log.png) |

---

## 4. Data Preprocessing and Feature Extraction

Only techniques actually implemented in the source code are listed below (stopword removal, stemming, lemmatization, and TF-IDF are **not** used).

### 4.1 Cleaning & Validation (`src/clean_dataset.py`, `src/validate_dataset.py`)
1. Drop unused `Unnamed: 0` index column.
2. Drop rows with missing (`NaN`) or empty whitespace-only `Email Text`.
3. Collapse repeated whitespace via `re.sub(r"\s+", " ", ...)`.
4. Detect and remove conflicting-label duplicate texts (saved to `conflicting_emails.csv` — all 533 rows are `'empty'`).
5. Remove exact duplicate emails (`drop_duplicates(subset=["Email Text"])`).
6. Filter corrupted notebook-contaminated records (`len > 1,000,000` and ≥ 2 markers from `"nbformat"`, `"cell_type"`, `"execution_count"`, `"df1.to_csv"`).

### 4.2 Text Normalization & Tokenization (`src/preprocess.py`, `src/prepare_multimodal_data.py`)
- Convert text to lowercase.
- Strip HTML tags: `re.sub(r"<[^>]+>", " ", text)`.
- Replace URLs with `URLTOKEN`: `re.sub(r"https?://\S+|www\.\S+", " URLTOKEN ", text)`.
- Replace email addresses with `EMAILTOKEN`:
  - Track A (`src/preprocess.py`, `src/keras_ensemble_worker.py`): `r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b"`
  - Track C (`src/prepare_multimodal_data.py`): `r"\S+@\S+"`
- Normalize whitespace again and `.strip()`.
- **Keras Tokenization:** `Tokenizer(num_words=30000, oov_token="<OOV>", filters="")` fitted **only on training text**, followed by post-padding/truncation to `MAX_LEN = 256`.
- **Transformer Tokenization:** Pretrained WordPiece (`bert-base-uncased`) and Byte-Level BPE (`roberta-base`) with `padding="max_length"`, `truncation=True`, `max_length=256`.

### 4.3 Label Encoding & Feature Scaling
- **Keras Tracks:** `LabelEncoder()` (`Phishing Email = 0`, `Safe Email = 1`).
- **Transformer Tracks:** Dictionary map (`Safe Email = 0`, `Phishing Email = 1`).
- **Scaling:** `StandardScaler()` fitted **only on training splits** for the 14 URL features (`url_scaler.pkl`), 18 hybrid features (`scaler_config.json`), and 21 extended features (`extended_scaler.pkl`). Features in `train_hybrid_roberta.py` and `extract_extended_features.py` are clipped to `[-10, 10]` to guard against extreme outliers (e.g., `http_count` z-score `1543.75` found in `test_hybrid.pt`).

### 4.4 Numerical Feature Sets

#### A. Original 14 URL Features (`src/extract_url_features.py`)
`url_count`, `max_url_length`, `avg_url_length`, `https_count`, `ip_url_count`, `dot_count`, `subdomain_count`, `hyphen_count`, `digit_count`, `special_char_count`, `shortened_url_count`, `suspicious_keyword_count`, `at_symbol_count`, `invalid_url_count`.

#### B. 18 Hybrid Features (`dataset/hybrid_processed/feature_names.json`)
`email_length`, `word_count`, `average_word_length`, `url_count`, `email_address_count`, `https_count`, `http_count`, `ip_url_count`, `suspicious_keyword_count`, `urgency_keyword_count`, `money_keyword_count`, `exclamation_count`, `question_mark_count`, `uppercase_count`, `digit_count`, `special_character_count`, `uppercase_ratio`, `digit_ratio`.

#### C. Complete 21 Extended Security Features — Table 3.4 (`src/extended_features.py`)

| Category | Count | Features Implemented | Validated Dataset Non-Zero Coverage |
|---|---:|---|---|
| **Email Header** | `8` | `sender_domain_mismatch`, `reply_to_mismatch`, `received_hops_count`, `has_auth_results`, `spf_result` (`-1/0/1`), `dkim_result` (`-1/0/1`), `has_message_id`, `has_x_mailer` | `0.00%` – `0.37%` *(raw RFC headers absent in HF corpus; fully active on uploaded `.eml` files)* |
| **URL Analysis** | `8` | `url_count`, `unique_domain_count`, `ip_url_count`, `suspicious_tld_count` (`.tk`, `.ml`, `.ga`, `.xyz`, …), `avg_url_length`, `at_symbol_url_count`, `excessive_subdomain_url_count` (`>3`), `https_to_http_ratio` | `url_count`/`unique_domain_count`/`avg_url_length`: `23.26%`, `https_to_http_ratio`: `4.21%`, `at_symbol_url_count`: `0.53%`, `ip_url_count`: `0.50%`, `suspicious_tld_count`: `0.07%`, `excessive_subdomain_url_count`: `0.01%` |
| **Domain Reputation** | `5` | `sender_domain_length`, `sender_domain_dot_count`, `sender_domain_has_digits`, `sender_domain_suspicious_kw_count`, `is_known_email_provider` | `sender_domain_length`: `2.34%`, `sender_domain_dot_count`: `1.57%`, `sender_domain_has_digits`: `0.75%`, `is_known_email_provider`: `0.03%`, `suspicious_kw`: `0.00%` |

---

## 5. Machine Learning Models

All **16 trained models/artifacts** are stored inside `models/`. Every metric below comes strictly from saved evaluation files, confusion matrices in `results/`, and verified test-set predictions (`N = 3,503`: `1,307` Phishing / `2,196` Safe, threshold `0.50`, unless noted otherwise).

### 5.1 Complete Model Comparison Table (In-Domain Test Set, `N = 3,503`, `thr = 0.50`)

> *Note:* For Track A baselines (`CNN`, `LSTM`, `GRU`, `BiLSTM`, `BiGRU`, `Attention BiLSTM`), the **original saved confusion matrix PNG** metrics are shown verbatim because per-model `.npy` arrays were not persisted when those plots were originally generated; AUC values are marked `Not Available` for those PNG-only artifacts. Current saved-run accuracies from re-training into `models/` are also listed where available.

| Model | Track | Test Accuracy | Precision (Phish) | Recall (Phish) | F1-Score (Phish) | ROC-AUC | Confusion Matrix `[[TP, FN], [FP, TN]]` |
|---|---|---:|---:|---:|---:|---:|---|
| **Super-Ensemble (60/25/15)** | Ensemble | **98.94%** | 98.55% | 98.62% | **98.59%** | **99.93%** | `[[1289, 18], [19, 2177]]` |
| **Soft Voting Ensemble (5 Keras)** | Track B | 98.86% | 98.10% | **98.85%** | 98.48% | 99.88% | `[[1292, 15], [25, 2171]]` |
| **Stacking Ensemble (3-fold OOF)** | Track B | 98.72% | 97.73% | **98.85%** | 98.29% | 99.89% | `[[1292, 15], [30, 2166]]` |
| **Hybrid RoBERTa (+18 features)** | Track D | 98.66% | 98.46% | 97.93% | 98.20% | 99.89% | `[[1280, 27], [20, 2176]]` |
| **RoBERTa (`roberta-base`)** | Track D | 98.34% | **98.67%** | 96.86% | 97.76% | 99.85% | `[[1266, 41], [17, 2179]]` |
| **CNN** *(orig saved CM)* | Track A | 98.34% | 97.27% | 98.32% | 97.79% | Not Available | `[[1285, 22], [36, 2160]]` |
| **BERT (`bert-base-uncased`)** | Track D | 98.29% | 98.45% | 96.94% | 97.69% | 99.86% | `[[1267, 40], [20, 2176]]` |
| **Multimodal CNN+BiLSTM** *(thr=`0.40`)* | Track C | 98.14% | 98.07% | 96.94% | 97.50% | 99.84% | `[[1267, 40], [25, 2171]]` |
| **Multimodal CNN+BiLSTM** *(thr=`0.50`)* | Track C | 98.09% | 98.29% | 96.56% | 97.41% | 99.84% | `[[1262, 45], [22, 2174]]` |
| **Extended 21-Feat CNN+BiLSTM** | Track E | 97.92% | 97.61% | 96.79% | 97.20% | 99.83% | `[[1265, 42], [31, 2165]]` |
| **Attention BiLSTM** *(orig saved CM)* | Track A | 97.74% | 97.23% | 96.71% | 96.97% | Not Available | `[[1264, 43], [36, 2160]]` |
| **BiLSTM** *(orig saved CM)* | Track A | 97.72% | 97.67% | 96.17% | 96.92% | Not Available | `[[1257, 50], [30, 2166]]` |
| **Text-only CNN+BiLSTM** *(CSV)* | Track C | 97.54% | 95.39% | 98.16% | 96.76% | Not Available | Not Available |
| **GRU** *(orig saved CM)* | Track A | 97.49% | 96.35% | 96.94% | 96.64% | Not Available | `[[1267, 40], [48, 2148]]` |
| **BiGRU** *(orig saved CM)* | Track A | 97.43% | 95.99% | 97.17% | 96.58% | Not Available | `[[1270, 37], [53, 2143]]` |
| **LSTM** *(orig saved CM, unmasked)* | Track A | 89.58% | 87.03% | 84.70% | 85.85% | Not Available | `[[1107, 200], [165, 2031]]` |
| **URL-only Dense Network** *(CSV)* | Track C | 63.43% | 79.55% | 2.68% | 5.18% | Not Available | Not Available |
| **21-Feature RandomForest** *(balanced)* | Track E | 54.38% | 44.76% | 95.03% | 60.85% | 64.68% | `[[1242, 65], [1533, 663]]` |

### 5.2 Individual Model Details

| # | Model | Type / Architecture | Script & Saved File | Why It Is Used | Input Features | Training Setup |
|---|---|---|---|---|---|---|
| 1 | **CNN** | `Embedding(30k,128)` → `Conv1D(128,5,ReLU)` → `GlobalMaxPool1D` → `Dense(64)` → `Dropout(0.5)` → `Sigmoid` | `src/train_cnn.py` · `models/cnn_phishing_model.keras` | Captures local phishing n-grams/phrases very quickly | `256` token IDs | Adam, BCE, 5 epochs, batch 32, `val_split=0.1` |
| 2 | **LSTM** | `Embedding(30k,128)` → `LSTM(64)` → `Dropout(0.5)` → `Dense(32)` → `Sigmoid` | `src/train_lstm.py` · `models/lstm_phishing_model.keras` | Sequential baseline (unstable without masking over 256 tokens) | `256` token IDs | Adam, BCE, 5 epochs, batch 32, `val_split=0.1` |
| 3 | **GRU** | `Embedding(30k,128)` → `GRU(64)` → `Dropout(0.5)` → `Dense(32)` → `Dropout(0.3)` → `Sigmoid` | `src/train_gru.py` · `models/gru_phishing_model.keras` | Faster gated recurrent alternative to LSTM | `256` token IDs | Adam, BCE, max 10 epochs, `EarlyStopping(patience=2)` |
| 4 | **BiLSTM** | `Embedding(30k,128)` → `Bidirectional(LSTM(64))` → `Dropout(0.5)` → `Dense(32)` → `Dropout(0.3)` → `Sigmoid` | `src/train_bilstm.py` · `models/bilstm_phishing_model.keras` | Captures forward and backward email context | `256` token IDs | Adam, BCE, max 10 epochs, `EarlyStopping(patience=2)` |
| 5 | **BiGRU** | `Embedding(30k,128)` → `Bidirectional(GRU(64))` → `Dropout(0.5)` → `Dense(32)` → `Dropout(0.3)` → `Sigmoid` | `src/train_bigru.py` · `models/bigru_phishing_model.keras` | Bidirectional sequence modeling with fewer gates | `256` token IDs | Adam, BCE, max 10 epochs, `EarlyStopping(patience=2)` |
| 6 | **Attention BiLSTM** | `Embedding(mask_zero=True)` → `BiLSTM(64, return_sequences=True)` → custom `Attention` → `Dropout(0.5)` → `Dense(32)` → `Dropout(0.3)` → `Sigmoid` | `src/train_attention.py` · `models/attention_bilstm_model.keras` | Focuses pooling weight on suspicious tokens instead of fixed last state | `256` token IDs | Adam, BCE, max 10 epochs, `EarlyStopping(patience=2)` |
| 7 | **Text-only CNN+BiLSTM** | `Embedding(mask_zero=True)` → `Conv1D(128,5,same)` → `BiLSTM(64)` → `GlobalMaxPool1D` → `Dense(64)` → `Dropout(0.4)` → `Sigmoid` | `src/compare_modalities.py` · `models/text_only_comparison_model.keras` | Ablation baseline isolating text contribution | `256` token IDs | Adam, BCE, max 10 epochs, `EarlyStopping(patience=2)` |
| 8 | **URL-only Dense** | `Dense(64)` → `Dropout(0.3)` → `Dense(32)` → `Dropout(0.2)` → `Sigmoid` | `src/compare_modalities.py` · `models/url_only_model.keras` | Ablation baseline isolating 14 URL features | `14` scaled URL features | Adam, BCE, max 10 epochs, `EarlyStopping(patience=2)` |
| 9 | **Multimodal CNN+BiLSTM** | Text branch + URL MLP (`64→32`) → `Concatenate(160)` → `Dense(64)` → `Dropout(0.4)` → `Sigmoid` (`4,034,273` params) | `src/train_multimodal.py` · `models/multimodal_cnn_bilstm_model.keras` | Early multimodal fusion baseline | `256` tokens + `14` URL features | Adam, BCE, max 10 epochs, `EarlyStopping(patience=2)` |
| 10 | **Extended 21-Feat CNN+BiLSTM** | Text branch (fixed: no `mask_zero` before `Conv1D`) + 21-feature MLP (`64→32`) → `Concatenate` → `Dense(64)` → `Dropout(0.4)` → `Sigmoid` | `src/train_extended_multimodal.py` · `models/extended21_cnn_bilstm_model.keras` | Integrates all 21 Table 3.4 features directly | `256` tokens + `21` scaled Table 3.4 features | Seed `42`, Adam, BCE, stopped at epoch 5 (`327.1s`) |
| 11 | **21-Feature RandomForest** | `RandomForestClassifier(n_estimators=200, class_weight="balanced")` | `src/train_extended_multimodal.py` · `models/extended21_tabular_rf.pkl` | Non-neural tabular baseline over 21 features | `21` scaled Table 3.4 features | Stratified train split, `random_state=42` |
| 12 | **Soft Voting Ensemble** | Equal-weight probability mean of `CNN`, `BiLSTM`, `GRU`, `BiGRU`, `Attention BiLSTM` | `src/ensemble_soft_voting.py` · `results/ensemble_probabilities.npy` | Smooths variance across 5 diverse Keras architectures | `256` token IDs | No extra fitting (mean probability) |
| 13 | **Stacking Ensemble** | 3-fold `StratifiedKFold` OOF (`CNN`, `BiLSTM`, `GRU`) → `LogisticRegression(max_iter=1000)` | `src/ensemble_stacking.py` · `models/stacking_meta_model.pkl` | Learns optimal weights across base models (`CNN=4.558`, `BiLSTM=3.474`, `GRU=2.336`, `int=-4.918`) | 3 OOF base probabilities | 3-fold CV × 5 epochs per model + LogReg |
| 14 | **BERT** | `google-bert/bert-base-uncased` sequence classifier (`2` labels) | `src/train_bert.py` · `models/bert_phishing_model/` | Deep contextual NLP understanding | `256` WordPiece tokens | CUDA `fp16`, eff. batch `32`, `lr=2e-5`, 3 epochs, best **ep 3** (`val_acc=99.14%`, `val_f1=98.85%`, `val_auc=99.94%`, `784.5s`) |
| 15 | **RoBERTa** | `FacebookAI/roberta-base` sequence classifier (`2` labels) | `src/train_roberta.py` · `models/roberta_phishing_model/` | Strongest out-of-distribution semantic ranking | `256` BPE tokens | CUDA `fp16`, eff. batch `32`, `lr=2e-5`, 3 epochs, best **ep 2** (`val_acc=98.93%`, `val_f1=98.56%`, `val_auc=99.94%`, `794.0s`) |
| 16 | **Hybrid RoBERTa** | `FacebookAI/roberta-base` CLS (`768`) + 18-feat MLP (`LayerNorm→GELU→32`) → `Linear(800→128→2)` | `src/train_hybrid_roberta.py` · `models/hybrid_roberta_model.pt` | Highest in-domain single-model score | `256` BPE tokens + `18` clipped features | CUDA `fp16`, eff. batch `32`, `lr=2e-5` / head `1e-4`, 3 epochs, best **ep 3** (`val_acc=98.64%`, `val_f1=98.19%`, `val_auc=99.93%`, `796.1s`) |

*Note on validation vs. test:* Transformer `val_*` metrics above come from the 10% stratified validation split (`N = 1,401`); test metrics come strictly from the held-out `20%` test set (`N = 3,503`).

---

## 6. Super-Ensemble Model

The default live decision engine in MailGuard (`mode="super_ensemble"`) is a **7-Model Weighted Soft-Voting Super-Ensemble** uniting two distinct ML paradigms:

### Participating Models & Weights
| Component | Weight | Effective Per-Model Weight | Runtime |
|---|---:|---:|---|
| **CNN** | `12%` | `0.12` | Keras worker (`venv`, CPU) |
| **BiLSTM** | `12%` | `0.12` | Keras worker (`venv`, CPU) |
| **GRU** | `12%` | `0.12` | Keras worker (`venv`, CPU) |
| **BiGRU** | `12%` | `0.12` | Keras worker (`venv`, CPU) |
| **Attention BiLSTM** | `12%` | `0.12` | Keras worker (`venv`, CPU) |
| **BERT (`bert-base-uncased`)** | `25%` | `0.25` | PyTorch (`bert_env`, CUDA/CPU) |
| **RoBERTa (`roberta-base`)** | `15%` | `0.15` | PyTorch (`bert_env`, CUDA/CPU) |

### Voting & Aggregation Formula (Soft Voting)
$$P_{\text{super}}(\text{Phishing}) = 0.60 \cdot P_{\text{Keras-SV}}(\text{Phishing}) + 0.25 \cdot P_{\text{BERT}}(\text{Phishing}) + 0.15 \cdot P_{\text{RoBERTa}}(\text{Phishing})$$

where:
$$P_{\text{Keras-SV}}(\text{Phishing}) = \frac{1}{5} \sum_{m \in \{\text{CNN, BiLSTM, GRU, BiGRU, Attn-BiLSTM}\}} \bigl(1 - P_m(\text{Safe})\bigr)$$

### Super-Ensemble vs. Participating Members (Test Set, `N = 3,503`, `thr = 0.50`)

| Model | Accuracy | Precision (Phish) | Recall (Phish) | F1-Score (Phish) | ROC-AUC | FPR | FNR | Confusion Matrix |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Super-Ensemble (All 7)** | **98.94%** | 98.55% | 98.62% | **98.59%** | **99.93%** | 0.87% | 1.38% | `[[1289, 18], [19, 2177]]` |
| Soft Voting (5 Keras) | 98.86% | 98.10% | **98.85%** | 98.48% | 99.88% | 1.14% | **1.15%** | `[[1292, 15], [25, 2171]]` |
| RoBERTa (`roberta-base`) | 98.34% | **98.67%** | 96.86% | 97.76% | 99.85% | **0.77%** | 3.14% | `[[1266, 41], [17, 2179]]` |
| BERT (`bert-base-uncased`) | 98.29% | 98.45% | 96.94% | 97.69% | 99.86% | 0.91% | 3.06% | `[[1267, 40], [20, 2176]]` |

*(The Super-Ensemble outperforms every individual participating model and both sub-ensembles on **in-domain** Accuracy, F1-Score, and ROC-AUC. On the out-of-distribution `v4` set at threshold `0.50`, Soft Voting leads in raw accuracy `77.45%` vs. Super-Ensemble `75.85%`, while RoBERTa leads in ranking AUC `91.55%` vs. Super-Ensemble `88.70%`.)*

---

## 7. Model Evaluation

### Evaluation Metrics in Phishing Detection
- **Accuracy:** Overall percentage of correctly classified emails. Can be misleading under class imbalance (`62.68%` Safe vs. `37.32%` Phishing).
- **Precision (Phishing):** Of emails flagged as phishing, how many were truly phishing (minimizes false alarms on legitimate mail).
- **Recall (Phishing):** Of all actual phishing emails, how many were caught (minimizes missed attacks).
- **F1-Score (Phishing):** Harmonic mean of precision and recall; primary optimization metric used in threshold selection (`src/optimize_threshold.py`).
- **ROC-AUC:** Measures threshold-independent ranking quality across all thresholds.
- **False Positive Rate (FPR):** $\text{FP} / (\text{FP} + \text{TN})$ — legitimate emails wrongly flagged as phishing.
- **False Negative Rate (FNR):** $\text{FN} / (\text{FN} + \text{TP})$ — phishing emails missed and delivered as safe.

### Confusion Matrices (Saved Project Artifacts)
| Soft Voting Ensemble | Stacking Ensemble | Multimodal CNN+BiLSTM (14 URL) | Extended 21-Feat CNN+BiLSTM |
|---|---|---|---|
| ![Soft Voting CM](results/ensemble_confusion_matrix.png) | ![Stacking CM](results/stacking_confusion_matrix.png) | ![Multimodal CM](results/multimodal_confusion_matrix.png) | ![Extended 21 CM](results/extended21_confusion_matrix.png) |

| CNN | BiLSTM | Attention BiLSTM | GRU | BiGRU | LSTM |
|---|---|---|---|---|---|
| ![CNN CM](results/cnn_confusion_matrix.png) | ![BiLSTM CM](results/bilstm_confusion_matrix.png) | ![Attention BiLSTM CM](results/attention_bilstm_confusion_matrix.png) | ![GRU CM](results/gru_confusion_matrix.png) | ![BiGRU CM](results/bigru_confusion_matrix.png) | ![LSTM CM](results/lstm_confusion_matrix.png) |

### Saved Training Curves
| Multimodal Accuracy | CNN Accuracy | BiLSTM Accuracy | Attention BiLSTM Accuracy |
|---|---|---|---|
| ![Multimodal Acc](results/multimodal_accuracy.png) | ![CNN Acc](results/cnn_accuracy.png) | ![BiLSTM Acc](results/bilstm_accuracy.png) | ![Attention Acc](results/attention_bilstm_accuracy.png) |

> *Note:* Dedicated ROC curve PNG plots are **Not Available** in `results/`; ROC-AUC scores are computed directly from saved probability arrays (`.npy`).

---

## 8. Email Classification System

MailGuard applies consistent percentage-based classification rules across both the Django backend (`mailguard_backend/scanner/services/detection_service.py`) and the frontend (`frontend/app.js`) using the model's actual phishing probability output (validated to be finite and within `[0, 100]`):

| Model Phishing Probability | Classification | Label | Frontend Color |
|---|---|---|---|
| **Below `40%`** | `LEGITIMATE` *(DB code: `SAFE`)* | **Legitimate** | **Green** |
| **`40%` to `60%` (inclusive)** | `SUSPICIOUS` | **Suspicious** | **Amber** |
| **Above `60%`** | `PHISHING` | **Phishing** | **Red** |

### Important Distinction: Probability vs. Calibration vs. Risk Score
- **`phishing_percentage` / `phishing_pct`:** The exact raw probability output from the selected ML model (multiplied by `100` and rounded to 2 decimal places).
- **`risk_score`:** Integer mirror `round(phishing_pct)` (`0–100`) returned by the API for UI gauge rendering — it is **not** a separate heuristic score.
- **Calibration Notice:** Post-hoc probability calibration (such as Platt scaling or temperature scaling) has **not** been applied to the trained models. As shown in Section 15, transformer probabilities are notably sharp/overconfident on short synthetic out-of-distribution emails.

---

## 9. System Architecture

```mermaid
flowchart TD
    User["User (Browser)"] --> FE["MailGuard Frontend<br/>frontend/ (HTML / CSS / JS, Dark & Light Mode)"]
    FE -->|"REST JSON / Multipart .eml + Optional JWT"| API["Django REST API (mailguard_backend/)<br/>accounts · scanner · history · analytics · reports"]
    API --> Parser["Email Parser & 21-Feature Extractor<br/>email_parser.py + src/extended_features.py"]
    API --> Adapter["Read-Only ML Adapter<br/>ml_integration/model_adapter.py"]

    Adapter -->|"PyTorch (bert_env, CUDA/CPU)"| Trans["BERT & RoBERTa<br/>models/bert_phishing_model/<br/>models/roberta_phishing_model/"]
    Adapter -->|"JSON-lines stdin/stdout (venv, CPU)"| Worker["Keras Worker<br/>src/keras_ensemble_worker.py<br/>5 Soft Voting + Extended 21-Feat CNN+BiLSTM"]

    Trans --> Ens["Super-Ensemble Aggregation<br/>60% Keras SV + 25% BERT + 15% RoBERTa"]
    Worker --> Ens

    Ens --> Rules["Percentage Classification<br/><40% Legitimate · 40-60% Suspicious · >60% Phishing"]
    Rules --> DB[("SQLite / PostgreSQL<br/>EmailScan & DetectionResult")]
    DB --> Results["Detection Results, Forensics,<br/>Scan History, Analytics & PDF Reports"]
    Results --> FE
```

---

## 10. Frontend Features

Located in `frontend/` (`index.html`, `styles.css`, `app.js`, `assets/`), built with pure HTML5, CSS3, and vanilla JavaScript (no external CDN dependencies):

- **Overview Dashboard:** Live system operational badge (`GET /api/health`), 4 KPI cards (`Total Emails Analyzed`, `Legitimate Detected`, `Phishing Detected`, `Suspicious Identified`) with inline SVG sparklines, Threat Distribution donut chart, 7-day Detection Activity line chart, and Recent Security Alerts.
- **Email Scanner:** Segmented **Manual Input** / **Upload `.EML` File** toggle, optional `From` & `Subject` fields, drag-and-drop `.eml`/`.txt` uploader, live model selector dropdown, and phishing/safe example loaders.
- **Detection Results:** Color-coded verdict banner with circular `% PHISHING` gauge, Sender Analysis (`From`, domain status, `SPF`, `DKIM`, `Auth-Results`), Key Indicators, Security Recommendations, Model Group Comparison bars, and full 8-model breakdown table.
- **Email Forensics:** Header Info summary, URL Analysis, Authentication Checks, Security Recommendation, and the complete **Table 3.4 21-Feature Matrix** (8 Header + 8 URL + 5 Domain).
- **Scan History:** Searchable (`Ctrl + K` global search), filterable (`All` / `Phishing` / `Suspicious` / `Legitimate`), paginated table with inspect & delete controls.
- **Threat Analytics:** Detection Trends chart, Threat Severity donut, Top Triggered Risk Indicators, and verified model benchmark table fetched live from `/api/health`.
- **Reports:** Download full **JSON**, export spreadsheet **CSV**, or **Print / Save PDF** summary.
- **Settings:** **Dark / Light / System** theme toggle (persisted in `localStorage`), display name, default ML model selector, read-only backend status panel, and Clear Local History control.
- **Custom Branding:** Official transparent MailGuard shield logo integrated in sidebar, dashboard hero, and browser favicon (`frontend/assets/mailguard-logo.png`, `mailguard-favicon-32.png`, `mailguard-favicon-64.png`).
- **Responsive Design:** Adapts cleanly across desktop, laptop, tablet, and mobile screens with a slide-in sidebar drawer.

*(Note: While the Django backend implements full JWT registration/login/logout endpoints, the current static frontend operates without requiring a login wall and stores browser-local scan history in `localStorage`; if a JWT token is stored under `mailguard_jwt_access`, it is attached automatically to scan requests.)*

---

## 11. Backend and API Documentation

Implemented in `mailguard_backend/` using **Django 5.2.20** and **Django REST Framework 3.18.3**.

- **Interactive Swagger UI:** `http://localhost:8000/api/docs/`
- **OpenAPI 3 Schema:** `http://localhost:8000/api/schema/`
- **Django Admin:** `http://localhost:8000/admin/`

### API Endpoint Reference

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| `GET` | `/api/health` *(or `/api/health/`)* | Public | Backend status, GPU/CPU device, loaded status, model modes & benchmarks |
| `POST` | `/api/auth/register/` | Public | Create account and return JWT `access` + `refresh` tokens |
| `POST` | `/api/auth/login/` | Public | Authenticate via username or email and return JWT pair |
| `POST` | `/api/auth/refresh/` | Public | Rotate refresh token and issue new access token |
| `POST` | `/api/auth/logout/` | Bearer JWT | Blacklist refresh token |
| `GET / PATCH` | `/api/auth/profile/` | Bearer JWT | Retrieve or update authenticated user profile |
| `POST` | `/api/auth/change-password/` | Bearer JWT | Verify current password and set a validated new password |
| `POST` | `/api/scanner/analyze/` | Optional (throttled) | Analyze pasted email text / raw headers using existing ML models |
| `POST` | `/api/scanner/upload/` | Optional (throttled) | Validate & safely parse `.eml`/`.txt` (≤ 5 MB) and analyze |
| `POST` | `/api/scanner/forensics/` | Optional (throttled) | Extract RFC 5322 headers and strict SPF/DKIM/DMARC statuses |
| `POST` | `/api/analyze` | Optional (throttled) | Backwards-compatible alias for `/api/scanner/analyze/` |
| `GET` | `/api/history/` | Bearer JWT | Paginated private scan history (`?search=`, `?classification=`, `?date_from=`, `?date_to=`) |
| `GET / DELETE` | `/api/history/{scan_id}/` | Bearer JWT (owner) | Retrieve full scan details or delete own scan |
| `GET` | `/api/analytics/dashboard/` | Bearer JWT | Live DB totals, percentage distribution, 7-day trends & recent activity |
| `GET` | `/api/reports/{scan_id}/` | Bearer JWT (owner) | Generate & download branded MailGuard PDF report (`application/pdf`) |

### Example Request & Response (`POST /api/scanner/analyze/`)

**Request:**
```json
{
  "sender": "alert@paypa1-verify-secure.com",
  "subject": "Urgent Account Verification",
  "raw_email": "From: alert@paypa1-verify-secure.com\nReply-To: support@evil.tk\nAuthentication-Results: mx.example; spf=fail; dkim=fail\nSubject: Urgent Account Verification\n\nVerify at http://192.168.10.20/login",
  "mode": "super_ensemble"
}
```

**Response (illustrative structure matching `scanner/services/detection_service.py`):**
```json
{
  "success": true,
  "scan_id": 1,
  "prediction": "Phishing",
  "classification": "PHISHING",
  "classification_rules": {
    "legitimate": "< 40%",
    "suspicious": "40% - 60%",
    "phishing": "> 60%"
  },
  "phishing_percentage": 95.05,
  "safe_percentage": 4.95,
  "risk_score": 95,
  "message": "Phishing email detected (95.05% phishing probability).",
  "sender": "alert@paypa1-verify-secure.com",
  "subject": "Urgent Account Verification",
  "analysis": {
    "indicators": ["Reply-To address differs from From address.", "SPF validation FAILED.", "DKIM verification FAILED."],
    "recommendations": ["Do not click any links, open attachments, or enter credentials."]
  },
  "verdict": "PHISHING",
  "phishing_pct": 95.05,
  "safe_pct": 4.95,
  "phishing_votes": 8,
  "total_models": 8,
  "groups": { "super_ensemble": 95.05, "extended21": 96.50, "keras_soft_voting": 95.10, "bert": 99.12, "roberta": 88.20 },
  "breakdown": [],
  "features": { "header": {}, "url": {}, "domain": {} },
  "metadata": { "had_rfc_headers": true },
  "risk_flags": []
}
```

### Example Forensics Response (`POST /api/scanner/forensics/`)
Returns strict statuses per scheme: **`Passed`**, **`Failed`**, **`Not verified`**, or **`Not available`**, noting explicitly that offline header records are **not** live DNS/cryptographically re-verified.

---

## 12. Project Directory Structure

```text
Phishing-Email-Detection-System-main/
├── README.md                              # Project documentation (this file)
├── PROJECT_ANALYSIS.md                    # Detailed technical audit & benchmark report
├── requirements.txt                       # TensorFlow / Keras environment pins (venv)
├── .gitignore
├── app.py                                 # Alternative Streamlit web interface
├── web_server.py                          # Legacy Starlette + Uvicorn API server
│
├── frontend/                              # Pure HTML / CSS / JS cybersecurity dashboard
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── assets/
│       ├── mailguard-logo.png             # 256×256 optimized transparent logo
│       ├── mailguard-logo-original.png    # Original 1254×1254 uploaded logo
│       ├── mailguard-favicon-64.png
│       └── mailguard-favicon-32.png
│
├── mailguard_backend/                     # Production Django + DRF backend
│   ├── manage.py
│   ├── db.sqlite3                         # SQLite dev database (created via migrate)
│   ├── requirements.txt                   # Django stack dependencies
│   ├── .env.example                       # Environment variable template
│   ├── config/
│   │   ├── settings.py                    # SQLite/PostgreSQL, JWT, CORS, Swagger, throttling
│   │   ├── urls.py                        # Routes + static frontend/assets serving
│   │   ├── asgi.py
│   │   └── wsgi.py
│   ├── ml_integration/
│   │   └── model_adapter.py               # Read-only adapter around existing ML models
│   ├── accounts/                          # Register, login, logout, profile, password change
│   ├── scanner/                           # EmailScan & DetectionResult models, analyze/upload/forensics
│   │   └── services/
│   │       ├── email_parser.py            # Safe .eml validation & strict header parsing
│   │       └── detection_service.py       # <40 / 40-60 / >60 classification & DB persistence
│   ├── history/                           # Owner-scoped scan history (search/filter/date/pagination)
│   ├── analytics/                         # Live ORM dashboard metrics & 7-day trends
│   ├── reports/                           # ReportLab downloadable PDF reports
│   └── tests/
│       └── test_api.py                    # Automated Django REST API test suite (6 tests)
│
├── src/                                   # ML pipeline, training & feature extraction scripts
│   ├── inspect_dataset.py                 # Downloads Hugging Face dataset
│   ├── analyze_dataset.py                 # Schema, null & duplicate analysis
│   ├── clean_dataset.py                   # Deduplication & conflict removal
│   ├── inspect_outliers.py                # Top 10 longest emails audit
│   ├── check_extreme_email.py             # Inspects corrupted outlier record
│   ├── validate_dataset.py                # Removes notebook-contaminated record
│   ├── eda.py                             # Class distribution & boxplot generation
│   ├── split_dataset.py                   # Stratified 80:20 split
│   ├── preprocess.py                      # Cleaning, LabelEncoder, Keras Tokenizer & padding
│   ├── train_cnn.py                       # Text-only 1D CNN baseline
│   ├── train_lstm.py                      # Text-only LSTM baseline
│   ├── train_gru.py                       # Text-only GRU baseline
│   ├── train_bilstm.py                    # Text-only BiLSTM baseline
│   ├── train_bigru.py                     # Text-only BiGRU baseline
│   ├── train_attention.py                 # Text-only Attention BiLSTM baseline
│   ├── ensemble_soft_voting.py            # 5-model Keras Soft Voting ensemble
│   ├── ensemble_stacking.py               # 3-fold OOF Stacking ensemble + LogReg
│   ├── extract_url_features.py            # Original 14 URL features extractor
│   ├── prepare_multimodal_data.py         # Multimodal split, tokenizer & scaler
│   ├── train_multimodal.py                # 14-feature Multimodal CNN+BiLSTM
│   ├── compare_modalities.py              # Text-only vs. URL-only vs. Multimodal
│   ├── evaluate_modalities.py             # Corrected phishing-class evaluation report
│   ├── optimize_threshold.py              # Validation threshold sweep (selected 0.40)
│   ├── predict_email.py                   # CLI inference tool
│   ├── extended_features.py               # Complete 21 Table 3.4 feature extractor
│   ├── test_extended_features.py          # Unit tests for 21 features
│   ├── extract_extended_features.py       # Dataset-wide 21-feature extraction & scaler
│   ├── train_extended_multimodal.py       # Extended 21-feature CNN+BiLSTM + RandomForest
│   ├── train_bert.py                      # GPU fine-tuning for bert-base-uncased
│   ├── train_roberta.py                   # GPU fine-tuning for roberta-base
│   ├── train_hybrid_roberta.py            # GPU fine-tuning for RoBERTa + 18 features
│   └── keras_ensemble_worker.py           # Persistent JSON-lines worker for Keras 5+1 models
│
├── models/                                # Saved trained ML artifacts
│   ├── bert_phishing_model/               # Fine-tuned BERT (~418 MB)
│   ├── roberta_phishing_model/            # Fine-tuned RoBERTa (~479 MB)
│   ├── hybrid_roberta_model.pt            # Hybrid RoBERTa + 18 features (~476 MB)
│   ├── multimodal_cnn_bilstm_model.keras  # 14-feature Multimodal (~46 MB)
│   ├── extended21_cnn_bilstm_model.keras  # 21-feature Multimodal (~46 MB)
│   ├── extended21_tabular_rf.pkl          # 21-feature RandomForest (~9.4 MB)
│   ├── cnn_phishing_model.keras
│   ├── bilstm_phishing_model.keras
│   ├── gru_phishing_model.keras
│   ├── bigru_phishing_model.keras
│   ├── lstm_phishing_model.keras
│   ├── attention_bilstm_model.keras
│   ├── text_only_comparison_model.keras
│   ├── url_only_model.keras
│   ├── stacking_meta_model.pkl
│   └── optimal_threshold.json
│
├── dataset/                               # Raw, cleaned, split, tokenized & external datasets
│   ├── raw/Phishing_Email.csv
│   ├── processed/                         # validated, clean, conflicting, excluded, 14 & 21 feature CSVs
│   │   ├── multimodal/
│   │   └── extended21/
│   ├── splits/
│   ├── bert_processed/
│   ├── roberta_processed/
│   ├── hybrid_processed/
│   └── external_validation/Phishing_validation_emails_v4.csv
│
├── results/                               # Confusion matrices, accuracy curves, CSVs & JSON metrics
├── venv/                                  # Python 3.10.11 TensorFlow/Keras environment
└── bert_env/                              # Python 3.10.11 PyTorch/CUDA + Django environment
```

---

## 13. Installation and Setup

### Prerequisites
- **Python `3.10.11`** (64-bit)
- **Git**
- Optional: **NVIDIA GPU + CUDA 12.8** for accelerated BERT/RoBERTa inference (falls back to CPU automatically)

### Step 1: Clone or Open the Repository
```powershell
git clone <YOUR_REPOSITORY_URL>
cd Phishing-Email-Detection-System-main
```

### Step 2: Set Up the TensorFlow/Keras Environment (`venv`)
```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 3: Set Up the PyTorch + Django Environment (`bert_env`)
```powershell
python -m venv bert_env
.\bert_env\Scripts\python.exe -m pip install torch transformers accelerate datasets scikit-learn pandas numpy
.\bert_env\Scripts\python.exe -m pip install -r mailguard_backend\requirements.txt
```
*(For CUDA GPU support with PyTorch, install the wheel matching your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/).)*

### Step 4: Configure Environment Variables
```powershell
Copy-Item mailguard_backend\.env.example mailguard_backend\.env
# Edit mailguard_backend\.env to set a strong DJANGO_SECRET_KEY (and PostgreSQL vars if desired).
```

### Step 5: Required Model & Preprocessor Files
Ensure the trained model artifacts exist in `models/` (listed in Section 12) and the tokenizers/scalers exist in:
- `dataset/processed/tokenizer.json`
- `dataset/processed/extended21/extended_scaler.pkl`

### Step 6: Run Database Migrations
```powershell
.\bert_env\Scripts\python.exe mailguard_backend\manage.py migrate
```

### Step 7: Start the Full Application (Django + Frontend)
```powershell
.\bert_env\Scripts\python.exe mailguard_backend\manage.py runserver 0.0.0.0:8000 --noreload
```
Open:
- **MailGuard Web App:** `http://localhost:8000`
- **Swagger API Docs:** `http://localhost:8000/api/docs/`

### Step 8: Run Automated Tests
```powershell
.\bert_env\Scripts\python.exe mailguard_backend\manage.py test tests -v 2
.\venv\Scripts\python.exe src\test_extended_features.py
```

*(Alternative legacy launchers kept intact: `.\venv\Scripts\python.exe src\predict_email.py` for CLI, `.\bert_env\Scripts\python.exe -m streamlit run app.py` for Streamlit.)*

---

## 14. How to Use MailGuard

1. **Start the Django server** (`http://localhost:8000`).
2. **Open the Overview Dashboard** to confirm `System Operational` and see the active GPU/CPU device.
3. **Navigate to Email Scanner** in the left sidebar.
4. **Choose your input method:**
   - **Manual Input:** Optionally fill `From` and `Subject`, paste email content or full raw RFC 5322 headers, or click **Load Phishing Example →** / **Load Safe Example →**.
   - **Upload `.EML` File:** Drag and drop or browse a raw `.eml`/`.txt` file (≤ 5 MB) to preserve full headers for SPF/DKIM/DMARC, Reply-To, hops, and X-Mailer analysis.
5. **Select a Detection Model** (`Super-Ensemble (All 7 Models)` is selected by default).
6. **Click Analyze Email** and wait for real ML inference (the first scan lazily loads BERT, RoBERTa, and the Keras worker).
7. **Inspect Detection Results:** Review the color-coded verdict (**Green: Legitimate `< 40%`**, **Amber: Suspicious `40%–60%`**, **Red: Phishing `> 60%`**), risk gauge, Sender Analysis, Key Indicators, Recommendations, and full 8-model breakdown.
8. **Open Email Forensics (21 Features)** to inspect parsed headers, authentication checks, URLs, and all 21 Table 3.4 feature values.
9. **Browse Scan History & Threat Analytics** to search, filter, delete, or analyze past detections.
10. **Export Reports** as JSON, CSV, or printable PDF (and authenticated users can download branded PDFs via `GET /api/reports/{scan_id}/`).

---

## 15. Results and Performance

### 15.1 Out-of-Distribution Generalization (`Phishing_validation_emails_v4.csv`, `N = 2,000`, `thr = 0.50`)

| Model | Test Acc (`N=3,503`) | Ext `v4` Acc | Ext `v4` Phish Prec | Ext `v4` Phish Rec | Ext `v4` Phish F1 | Ext `v4` ROC-AUC | Ext `v4` FPR | Ext `v4` FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Super-Ensemble (60/25/15)** | **98.94%** | 75.85% | 89.47% | 58.60% | 70.82% | 88.70% | 6.90% | 41.40% |
| **Soft Voting (5 Keras)** | 98.86% | **77.45%** | 79.61% | **73.80%** | **76.60%** | 86.32% | 18.90% | **26.20%** |
| **Extended 21-Feat CNN+BiLSTM** | 97.92% | 75.05% | 76.07% | 73.10% | 74.55% | 82.59% | 23.00% | 26.90% |
| **Multimodal 14-Feat CNN+BiLSTM** | 98.09% | 70.85% | 74.39% | 63.60% | 68.57% | 78.84% | 21.90% | 36.40% |
| **BERT (`bert-base-uncased`)** | 98.29% | 69.45% | 90.61% | 43.40% | 58.69% | 90.86% | 4.50% | 56.60% |
| **Hybrid RoBERTa (+18)** | 98.66% | 67.20% | 96.49% | 35.70% | 52.12% | 85.58% | 1.30% | 64.30% |
| **RoBERTa (`roberta-base`)** | 98.34% | 60.05% | **98.09%** | 20.50% | 33.91% | **91.55%** | **0.40%** | 79.50% |
| **21-Feature RandomForest** | 54.38% | 51.25% | 51.21% | 52.80% | 51.99% | 53.20% | 50.30% | 47.20% |

### 15.2 Threshold Optimization on Multimodal 14-Feature Model (`results/threshold_comparison.csv`, Validation Slice `N = 1,401`)

| Threshold `P(Phishing)` | Val Acc (%) | Val Phish Prec (%) | Val Phish Recall (%) | Val Phish F1 (%) |
|---:|---:|---:|---:|---:|
| `0.30` | `98.36` | `97.24` | `98.51` | `97.87` |
| `0.35` | `98.43` | `97.59` | `98.32` | `97.96` |
| **`0.40` *(selected in `optimal_threshold.json`)*** | **`98.57`** | `97.96` | `98.32` | **`98.14`** |
| `0.45` / `0.50` | `98.36` | `98.12` | `97.57` | `97.85` |
| `0.55` | `98.43` | `98.31` | `97.57` | `97.94` |
| `0.60` | `98.43` | `98.49` | `97.39` | `97.94` |
| `0.65` | `98.36` | `98.49` | `97.20` | `97.84` |
| `0.70` | `98.22` | `98.48` | `96.83` | `97.65` |

### 15.3 Key Strengths & Empirical Observations
- **Best In-Domain Performance:** **Super-Ensemble (`98.94%` Acc, `98.59%` F1, `99.93%` AUC)** beats every single model and sub-ensemble on the held-out test set.
- **21-Feature Upgrade Over 14-Feature Multimodal:** Adding Table 3.4 features and fixing `Conv1D` masking improved **external `v4`** accuracy by **`+4.20 pp`** (`70.85% → 75.05%`), phishing recall by **`+9.50 pp`** (`63.60% → 73.10%`), and F1 by **`+5.98 pp`** (`68.57% → 74.55%`).
- **Strongest Out-of-Distribution Ranking:** **RoBERTa (`91.55%` AUC)** and **BERT (`90.86%` AUC)** separate unseen phishing from safe emails better than every Keras model — their lower raw `0.50` accuracy on `v4` stems from severe logit overconfidence toward Safe after 3 epochs.
- **Handcrafted Feature Caveat:** In the Hugging Face training corpus, Safe emails are ~2.65× more likely to include URLs (`30.30%` vs. `11.43%`), explaining why standalone tabular models (`URL-only Dense` `63.43%`, `21-Feature RF` `54.38%`) perform poorly alone and why `Hybrid RoBERTa` trails text-only `RoBERTa` on `v4` AUC (`85.58%` vs. `91.55%`).

---

## 16. Security Features

### Implemented Email Security Checks
- **3-Tier ML Threat Classification:** Legitimate (`<40%`), Suspicious (`40%–60%`), Phishing (`>60%`).
- **Sender & Header Analysis:** Detects `From` vs. `Sender`/`Return-Path` mismatch, `Reply-To` discrepancy, `Received` hop count, `Message-ID` presence, and `X-Mailer`/`User-Agent`.
- **Authentication Header Forensics:** Extracts `SPF`, `DKIM`, and `DMARC` status strictly as `Passed` / `Failed` / `Not verified` / `Not available` without assuming legitimacy from header presence.
- **URL Inspection:** Counts URLs (including HTML `<a href>` links), unique domains, IP-literal URLs, suspicious TLDs (`.tk`, `.ml`, `.ga`, `.xyz`, …), `@` obfuscation, `>3` subdomains, average URL length, and HTTPS:HTTP ratio.
- **Domain Reputation Heuristics:** Sender domain length, dot count, numeric characters, phishing-related keywords, and well-known email provider indicator.
- **Actionable Recommendations:** Context-aware guidance tied to verdict and triggered risk flags.

### Implemented Backend Security Controls
- Environment-based `DJANGO_SECRET_KEY` and PostgreSQL-ready config (`python-dotenv`).
- Password hashing & Django password validators.
- SimpleJWT authentication with refresh token rotation & blacklisting on logout.
- Strict owner-only object permissions (`IsScanOwner`) preventing cross-user scan/report access.
- DRF rate limiting (`scan_anon=30/minute`, `scan_user=120/minute`).
- Safe `.eml`/`.txt` upload validation (extension allowlist, 5 MB limit, no execution of attachments or scripts).
- Django ORM parameterized queries, CSRF middleware, CORS allowlist, `X-Frame-Options: DENY`, and `nosniff`.
- Safe JSON error responses that avoid leaking internal paths or stack traces.

---

## 17. Limitations and Future Scope

### Current Limitations
- **Training Dataset Has No Raw Headers:** `zefang-liu/phishing-email-dataset` lacks RFC 5322 headers (`SPF`, `DKIM`, `DMARC`, `Reply-To`, `Return-Path`), so header-based ML branches receive mostly zeros during training even though live `.eml` parsing works in full.
- **No Live DNS / Cryptographic Verification:** SPF, DKIM, and DMARC checks read header records only; offline analysis cannot cryptographically re-verify signatures or query DNS records.
- **Uncalibrated Probabilities:** BERT and RoBERTa become overconfident after 3 epochs, leading to conservative recall on short synthetic emails at threshold `0.50`.
- **Frontend Auth UI Not Wired Yet:** Django JWT auth endpoints are fully implemented and tested, while the static `frontend/` currently defaults to unauthenticated scanning with `localStorage` history.
- **Academic Prototype:** Does not replace enterprise Secure Email Gateways (SEGs) or sandboxing.

### Proposed Future Improvements
- Combine multiple real header-rich phishing corpora (e.g., Enron, Nazario, SpamAssassin, CEAS) so header features learn real weights.
- Apply **label smoothing** and **temperature scaling** on a clean 3-way split (train / calibration / test) to calibrate transformer probabilities.
- Add live **DNS SPF/DMARC lookup**, domain age (WHOIS/RDAP), and URL reputation API checks.
- Build frontend Login / Register modals wired to `/api/auth/` for multi-user DB-synced Scan History and Analytics.
- Containerize the dual Python environments (`Docker Compose`: Django + PyTorch + Keras worker + PostgreSQL).

---

## 18. Contribution and License

### Contributing
1. Fork the repository and create a feature branch (`git checkout -b feature/my-improvement`).
2. Keep ML scripts (`src/`), trained model weights (`models/`), backend (`mailguard_backend/`), and UI (`frontend/`) cleanly separated.
3. Run verification before opening a pull request:
   ```powershell
   .\bert_env\Scripts\python.exe mailguard_backend\manage.py test tests -v 2
   .\venv\Scripts\python.exe src\test_extended_features.py
   node --check frontend\app.js
   ```
4. Never commit `.env` secrets, large virtual environments, or unvalidated user email data.

### License
No license file is currently specified in this repository. All rights remain with the project author unless a license is explicitly added.

---

<div align="center">
  <sub><strong>Disclaimer:</strong> MailGuard is an academic research prototype. Predictions are ML-based assessments and should not be treated as a guarantee that an email is safe or malicious.</sub>
</div>
