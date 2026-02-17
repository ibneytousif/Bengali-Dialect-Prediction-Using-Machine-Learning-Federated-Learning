# 🗣️ Bengali Dialect Prediction Using Machine Learning & Federated Learning

> **Course:** CSE449 — Distributed, Parallel, and HPC  
> **Institution:** BRAC University, Department of Computer Science  
> **Author:** Ibney Tousif Rupom (ID: 20241003, Section: 1)  
> **Date:** August 2025

---

## 📌 Project Overview

This project builds a machine learning pipeline to **classify Bangla sentences into 12 regional dialects**, combining traditional ML models, deep learning (LSTM), and a privacy-preserving **Federated Learning** approach using the Flower framework.

Dual objectives:
- Automatically identify which regional dialect a Bangla sentence belongs to
- Demonstrate federated learning feasibility for low-resource, privacy-sensitive NLP

---

## 📂 Repository Structure
```
├── data/
│   └── BanglaDialFinal.csv
├── notebooks/
│   └── Proof_of_Concept.ipynb
├── reports/
│   ├── Exploratory_Data_Analysis.pdf
│   ├── Project_Overview.pdf
│   ├── Project_Synthesis.pdf
│   └── Federated_Learning_Report.pdf
├── assets/
│   └── openrefine_screenshots/
└── README.md
```

---

## 📊 Dataset

**Source:** [BanglaDial — Kaggle](https://www.kaggle.com/datasets/farhanarrafi/bangladial-a-dataset-for-bengali-dialect-analysis)

| Property | Value |
|---|---|
| Raw sentences | 63,303 |
| After cleaning | 54,830 |
| Dialects | 12 |
| Mean sentence length | 33.4 chars |
| Min / Max | 3 / 299 chars |

### Dialect Distribution (Post-Cleaning)

| Dialect | Sentences | | Dialect | Sentences |
|---|---|---|---|---|
| Chittagong | 8,195 | | Standard Bangla | 3,894 |
| Kishoreganj | 7,500 | | Tangail | 3,815 |
| Narail | 7,140 | | Barisal | 3,794 |
| Rangpur | 5,434 | | Sylhet | 3,478 |
| Narsingdi | 5,175 | | Mymensingh | 3,070 |
| | | | Noakhali | 2,455 |
| | | | Rajshahi | 880 |

---

## 🧹 Data Cleaning (OpenRefine)

All preprocessing was performed in **OpenRefine** using GREL expressions across 60+ undo/redo operations.

| Step | Action |
|---|---|
| **Symbol removal** | Stripped `<>`, `!`, `?`, `:`, `-` and numerics via `value.replace("<>", "")` |
| **Short sentence filter** | Removed sentences < 10 characters |
| **Deduplication** | Removed duplicates within each dialect group |
| **Cluster & merge** | Key collision (fingerprint, n-gram fingerprint) + Nearest neighbor (Levenshtein, radius 1.0) |
| **Whitespace normalization** | `value.replace(/\s+/, " ").trim()` applied per dialect |
| **Manual corrections** | Individual cell edits for irregular edge cases |

> Raw 63,303 → Cleaned **54,830** sentences · **59,972** unique sentence choices identified

---

## ⚙️ Preprocessing Pipeline (Python)

- **Split:** 80% train / 20% test
- **Class balancing:** SMOTE with `k_neighbors=2`
- **Features:** TF-IDF unigrams + bigrams
- **Tokenization:** Padded/truncated to 128 tokens

---

## 🤖 Models

### Logistic Regression — **73.28% accuracy**
`solver=saga`, `class_weight=balanced`, `max_iter=2000`

### Linear SVM — **79.32% accuracy**
`class_weight=balanced`, `max_iter=10000`

| Dialect | Precision | Recall | F1 |
|---|---|---|---|
| Chittagong | 0.927 | 0.846 | 0.885 |
| Sylhet | 0.801 | 0.803 | 0.802 |
| Barisal | 0.815 | 0.830 | 0.823 |
| Rajshahi | 0.443 | 0.636 | 0.522 |

### LSTM — **85.27% accuracy**
128 units · Dropout 0.3 · Sequence length 80 · 10 epochs

### Federated BiLSTM-Attention — **53.36% accuracy (✅ Full Privacy)**

| Component | Config |
|---|---|
| Embedding | 128-dim |
| BiLSTM | 64 units, bidirectional |
| Attention | tanh + softmax |
| Output | 12-class softmax |
| Parameters | ~1.26M |
| Framework | Flower (FedAvg) |
| Clients | 3 |
| Rounds | 4 |

| Round | Accuracy | Δ |
|---|---|---|
| 0 (baseline) | 6.96% | — |
| 1 | 18.19% | +11.23% |
| 2 | 33.75% | +15.56% |
| 3 | 53.36% | +19.61% |

---

## 📈 Model Comparison

| Model | Accuracy | Privacy |
|---|---|---|
| Centralized BERT | 85–89% | ❌ |
| LSTM (this project) | 85.27% | ❌ |
| Linear SVM | 79.32% | ❌ |
| Logistic Regression | 73.28% | ❌ |
| **Federated BiLSTM-Attention** | **53.36%** | ✅ **Complete** |

---

## 🔭 Future Work

- FedProx / FedNova for non-IID convergence
- BanglaBERT integration with privacy preservation
- Differential privacy via noise injection
- Personalized federated learning per dialect region
- Multi-modal (audio + text) dialect detection
- Cross-linguistic extension to other low-resource languages

---

## 📚 References

1. U. Islam et al., "Bangla Dialect Classification Using Deep Learning," *IJCA*, 2018.
2. B. McMahan et al., "Communication-Efficient Learning from Decentralized Data," *AISTATS*, 2017.
3. S. Faria et al., "Vashantor," *arXiv:2311.05645*, 2023.
4. IndicFed, *ICON*, 2021. [Link](https://aclanthology.org/2021.icon-main.59/)

---

## 🛠️ Tech Stack

`Python` · `OpenRefine` · `scikit-learn` · `TensorFlow/Keras` · `Flower (flwr)` · `imbalanced-learn` · `Pandas` · `Matplotlib`

---

© 2025 Ibney Tousif Rupom · BRAC University · All rights reserved.
