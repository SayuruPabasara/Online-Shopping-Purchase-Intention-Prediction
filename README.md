<div align="center">

# 🛒 Online Shopping Purchase Intention Prediction

**An end-to-end Machine Learning & MLOps pipeline benchmarking 5 supervised and unsupervised models on 12,330 e-commerce sessions - complete with a FastAPI inference server and a Streamlit shopper segmentation app.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/UCI_Dataset-%23468_(12%2C330_rows)-2563EB?style=flat-square&logo=databricks&logoColor=white)](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
[![Open In Colab](https://img.shields.io/badge/Open_in_Colab-Notebook-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/SayuruPabasara/Online-Shopping-Purchase-Intention-Prediction/blob/main/google_colab_notebook.ipynb)

[Overview](#-overview) · [Benchmark Results](#-benchmark-results) · [Tech Stack](#-tech-stack) · [Architecture](#-ml-pipeline--architecture) · [Dataset & EDA](#-dataset--eda) · [Quick Start](#-quick-start--deployment) · [API Reference](#-api-reference) · [Team](#-team--model-navigation)

</div>

---

> [!NOTE]
> **Headline Findings (Held-Out Test Set, N = 2,466):** **Random Forest** leads overall ranking performance with **`0.9320` ROC-AUC** and **`0.7398` PR-AUC**; **Logistic Regression (L1 + SMOTE + threshold tuning)** leads F1 (**`0.6783`**); **Decision Tree** captures up to **`81.94%` Recall**; and **K-Means + PCA (k = 3)** isolates an *Engaged Shoppers* segment converting at **`26.53%`** (nearly **2x** the site average). Full technical write-up in [`FINAL_PROJECT_REPORT.md`](./FINAL_PROJECT_REPORT.md).

---

## 📌 Overview

Predicting whether an active browsing session will convert into a purchase - and segmenting visitors before checkout - is essential for real-time personalization and cart-abandonment recovery. On the UCI Online Shoppers dataset, only **15.47%** of sessions result in a purchase (~5.46 : 1 class imbalance), requiring imbalance-aware pipelines and precision-recall evaluation rather than raw accuracy alone.

This repository delivers a reproducible, leak-free ML workflow spanning **five complementary algorithms** and **two deployable applications**:

- **Supervised Conversion Prediction (4 Models)** - Logistic Regression (L1 + in-fold SMOTE), Random Forest, RBF Support Vector Machine (SVM), and Decision Tree evaluated under a shared **80/20 stratified split** (`random_state=42`) and **5-Fold Stratified Cross-Validation**.
- **Unsupervised Behavioral Segmentation (1 Model)** - K-Means Clustering + PCA discovering 3 actionable shopper personas *without* relying on `PageValues`.
- **Dual Deployment Targets** - A **FastAPI** REST server (`backend/`) for real-time probability inference and evaluation metrics, plus a **Streamlit** interactive app (`deployment/`) for live shopper persona classification.

---

## 📈 Benchmark Results

### Supervised Classification Models (Held-Out Test Set, N = 2,466)

| Model | Optimal Configuration | 5-Fold CV F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | `n_estimators=100, max_depth=12, min_samples_leaf=5, max_features=0.5, class_weight='balanced'` | **0.6837** | **0.8849** | 0.6068 | 0.7513 | 0.6713 | **0.9320** | **0.7398** |
| **Logistic Regression** | `C=0.01, penalty='l1', solver='saga', SMOTE-in-CV` *(threshold = 0.57)* | 0.6739 | - | **0.6113** | 0.7618 | **0.6783** | 0.9205 | 0.6783 |
| **Decision Tree** | `max_depth=3, criterion='entropy', class_weight='balanced'` *(Individual Notebook)* | ~0.6600 | 0.8750 | 0.5710 | **0.8120** | 0.6700 | 0.9080 | - |
| **Support Vector Machine** | `kernel='rbf', C=100.0, gamma=0.001, class_weight='balanced'` | 0.6655 | 0.8747 | 0.5759 | 0.7251 | 0.6419 | 0.8997 | - |
| **Decision Tree (Depth-7)** | `max_depth=7, criterion='gini', class_weight='balanced'` *(Backend Baseline)* | 0.6344 | 0.8500 | 0.5098 | **0.8194** | 0.6285 | 0.8928 | - |

**Key Model Takeaways:**
- **Best Ranking & Calibration:** **Random Forest** dominates ROC-AUC (`0.9320`), PR-AUC (`0.7398`), Accuracy (`88.49%`), and 5-Fold CV F1 (`0.6837`).
- **Best F1 & Precision:** **Logistic Regression** with L1 sparsity, in-fold SMOTE, and probability threshold tuning (`0.57`) reaches `0.6783` Test F1 and `0.6113` Precision.
- **Highest Buyer Sensitivity:** **Decision Tree** captures **81.2%–81.9%** of actual buyers - ideal when missed conversions cost more than promotional offers.
- **Dominant Predictive Signal:** Across Gini importance, Permutation importance, and L1 coefficients, **`PageValues`** is the strongest predictor, followed by **`Month` (November peak)**, **`ProductRelated_Duration`**, and **`ExitRates` / `BounceRates`**.

<details>
<summary><strong>View Supervised Model Evaluation Plots (ROC/PR Curves, Feature Importance, Tree & Confusion Matrices)</strong></summary>

#### Random Forest
| ROC & Precision-Recall Curves (Test Set) | Permutation Feature Importance |
| :---: | :---: |
| ![Random Forest ROC & PR Curves](./reports/figures/rf_roc_pr_curves.png) | ![Random Forest Permutation Importance](./reports/figures/rf_permutation_importance.png) |

#### Logistic Regression
| Confusion Matrix, ROC & PR Curves (Tuned V7) | Final L1 Model Odds Ratios |
| :---: | :---: |
| ![Logistic Regression Evaluation Curves](./reports/figures/lr_evaluation_curves.png) | ![Logistic Regression Odds Ratios](./reports/figures/lr_odds_ratios.png) |

#### Decision Tree
| Decision Tree Structure (Top 3 Levels) | Overfitting Analysis Across `max_depth` |
| :---: | :---: |
| ![Decision Tree Structure](./reports/figures/dt_tree_structure.png) | ![Decision Tree Max Depth Overfitting](./reports/figures/dt_max_depth_overfitting.png) |

#### Support Vector Machine (SVM) & Backend Benchmark
| ROC Curves (`AUC = 0.8997`) | Test Set Confusion Matrices |
| :---: | :---: |
| ![SVM ROC Curves](./reports/figures/14_roc_curves.png) | ![SVM Confusion Matrices](./reports/figures/13_confusion_matrices.png) |

</details>

---

### Unsupervised Behavioral Segmentation - K-Means + PCA (k = 3)

Evaluated across 13 preprocessing variants to segment shoppers *before* checkout. The optimal configuration (**V09: Behavioral features excluding `PageValues`, log-transformed + `StandardScaler`, `k=3`, `k-means++`**) achieved **5-Fold CV Silhouette = `0.400 ± 0.007`**, **Test Silhouette = `0.4090`**, **Davies-Bouldin = `1.0985`**, and **Calinski-Harabasz = `837.00`**:

| Cluster | Shopper Persona | Traffic Share | Purchase Rate | Behavioral Profile & Marketing Action |
| :---: | :--- | :---: | :---: | :--- |
| **Segment 1** | **Quick Exits** | 7.74% | **0.26%** | Leave after 1–2 pages (`BounceRates ≈ 0.18`, `ExitRates ≈ 0.19`). *Action:* Improve landing speed and above-the-fold clarity. |
| **Segment 0** | **Casual Browsers** | 74.19% | **14.36%** | Core traffic (~21 product pages, ~13 min). *Action:* Surface personalized recommendations and urgency prompts. |
| **Segment 2** | **Engaged Shoppers** | 18.08% | **26.53%** | Deep exploration (~85 product pages, ~55 min, minimal bounce; **~2x** average conversion). *Action:* Streamline checkout, offer live chat, and cart recovery. |

| Discovered Shopper Personas & Conversion Rates (k = 3) | 2D PCA Cluster Projection |
| :---: | :---: |
| ![K-Means Segments](./reports/figures/kmeans_step4_segments.png) | ![K-Means PCA Scatter](./reports/figures/kmeans_step5_pca_scatter.png) |

---

## 🛠️ Tech Stack

| Layer | Technologies | Purpose |
| :--- | :--- | :--- |
| **Core ML & Data** | [Python 3.10+](https://www.python.org/), [NumPy >= 2.0](https://numpy.org/), [Pandas >= 2.2](https://pandas.pydata.org/), [SciPy >= 1.13](https://scipy.org/), [scikit-learn >= 1.6.1](https://scikit-learn.org/) | Data wrangling, leak-free `Pipeline` composition, 5-fold CV, classification & clustering |
| **Imbalance & Serialization** | [imbalanced-learn >= 0.12](https://imbalanced-learn.org/) (`SMOTE`), [joblib >= 1.4](https://joblib.readthedocs.io/) | In-fold minority oversampling and deterministic model artifact persistence |
| **Visualization & Notebooks** | [Matplotlib >= 3.9](https://matplotlib.org/), [Seaborn >= 0.13](https://seaborn.pydata.org/), Jupyter, Google Colab | EDA plots, ROC/PR curves, confusion matrices, PCA projections, and walkthrough notebooks |
| **Inference REST API** | [FastAPI >= 0.115](https://fastapi.tiangolo.com/), [Uvicorn >= 0.30](https://www.uvicorn.org/), [Pydantic >= 2.9](https://docs.pydantic.dev/) | Real-time `/api/predict` inference, Swagger/ReDoc docs, metrics & retraining endpoints |
| **Interactive Web App** | [Streamlit >= 1.38](https://streamlit.io/) | *PurchaseSense* real-time K-Means Shopper Segment Finder UI (`deployment/app.py`) |
| **Testing & QA** | [pytest >= 8.0](https://docs.pytest.org/), [httpx >= 0.27](https://www.python-httpx.org/) | Automated unit and API integration tests (`backend/tests/test_backend.py`) |

---

## 🏗️ ML Pipeline & Architecture

```mermaid
flowchart TB
    Raw["UCI Dataset: online_shoppers_intention.csv (12,330 sessions, 18 features)"] --> Split["80/20 Stratified Split (random_state=42)"]
    Split --> Train["Training Set (9,864 sessions)"]
    Split --> Test["Held-Out Test Set (2,466 sessions - Evaluated Once)"]

    subgraph CV["Leak-Free 5-Fold Stratified Cross-Validation"]
        Prep["In-Fold Preprocessing (StandardScaler / OneHotEncoder / Log Transform)"]
        Imb["Imbalance Handling (class_weight='balanced' / In-Fold SMOTE)"]
        Sup["Supervised Classifiers (Random Forest, Logistic Regression, SVM, Decision Tree)"]
        Unsup["Unsupervised Pipeline (K-Means k=3 + PCA)"]
        Prep --> Imb --> Sup
        Prep --> Unsup
    end

    Train --> Prep
    Sup --> Eval["Final Unseen Test Evaluation & MODEL_RESULTS.json"]
    Unsup --> Eval
    Test --> Eval

    subgraph Deploy["Production Artifacts & Applications"]
        API["FastAPI Server (backend/ on :8000 - SVM & DT Inference + Metrics)"]
        UI["Streamlit App (deployment/ on :8501 - K-Means Segment Finder)"]
    end

    Eval --> API
    Eval --> UI
```

### Reproducibility & Leakage Prevention
- **Deterministic Seeding:** All train/test splits, CV folds, and model initializers enforce `random_state=42`.
- **Zero Data Leakage:** `StandardScaler`, `OneHotEncoder`, custom log transformers, and `SMOTE` are fitted strictly inside `sklearn.pipeline.Pipeline` during each CV fold - never on the full dataset.
- **Single-Pass Holdout Evaluation:** The 2,466 held-out test sessions remain untouched until final model selection and benchmarking.
- **Hardware Requirements:** Runs comfortably on standard **CPU** hardware (no GPU required).

---

## 📊 Dataset & EDA

- **Source:** [UCI Machine Learning Repository - Online Shoppers Purchasing Intention Dataset (ID #468)](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) (bundled locally as [`online_shoppers_intention.csv`](./online_shoppers_intention.csv))
- **Dimensions:** `12,330` rows × `18` columns (`0` missing values)
- **Feature Breakdown:** `14` numerical telemetry & engagement attributes (`Administrative`, `Informational`, `ProductRelated`, durations, `BounceRates`, `ExitRates`, `PageValues`, `SpecialDay`, technical IDs), `2` categorical (`Month`, `VisitorType`), and `1` boolean (`Weekend`)
- **Target (`Revenue`):** `False` = `10,422` (`84.53%`) | `True` = `1,908` (`15.47%`)

<details>
<summary><strong>View Exploratory Data Analysis (EDA) Visualizations</strong></summary>

| Target Class Imbalance (84.53% vs 15.47%) | Seasonal Conversion Rates by Month (Nov Peak) |
| :---: | :---: |
| ![Revenue Class Distribution](./reports/figures/01_revenue_class_distribution.png) | ![Revenue by Month](./reports/figures/04_revenue_by_month.png) |
| **`PageValues` Distribution (Dominant Predictor)** | **Pearson Correlation Heatmap (Numerical Features)** |
| ![PageValues Distribution](./reports/figures/08_pagevalues_distribution.png) | ![Correlation Heatmap](./reports/figures/12_correlation_heatmap.png) |

</details>

---

## 🚀 Quick Start & Deployment

### Prerequisites
- **Python `3.10+`** (`3.11`–`3.13` recommended) and **Git**

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/SayuruPabasara/Online-Shopping-Purchase-Intention-Prediction.git
cd Online-Shopping-Purchase-Intention-Prediction
python -m venv .venv
```

Activate the virtual environment and install packages:

```powershell
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Applications

#### Option A - Streamlit Shopper Segment Finder (`deployment/`)
Interactive **PurchaseSense** web UI with preset visitor personas (*Quick Exit*, *Casual Browser*, *Engaged Shopper*) and custom session inputs:

```bash
python -m streamlit run deployment/app.py
```
Open **[http://localhost:8501](http://localhost:8501)**.

#### Option B - FastAPI Prediction & Evaluation Server (`backend/`)
REST API serving dataset statistics, CV metrics, ROC/PR curve data, feature importances, and live `predict_proba()` inference:

```bash
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
- **API Base:** `http://127.0.0.1:8000`
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`

#### Option C - Jupyter & Google Colab Notebooks
- **End-to-End Walkthrough:** [`01_data_understanding.ipynb`](./notebooks/01_data_understanding.ipynb) → [`02_eda.ipynb`](./notebooks/02_eda.ipynb) → [`03_model_training.ipynb`](./notebooks/03_model_training.ipynb) → [`04_model_evaluation.ipynb`](./notebooks/04_model_evaluation.ipynb)
- **Zero-Setup Cloud Run:** Open [`google_colab_notebook.ipynb`](./google_colab_notebook.ipynb) directly in [Google Colab](https://colab.research.google.com/github/SayuruPabasara/Online-Shopping-Purchase-Intention-Prediction/blob/main/google_colab_notebook.ipynb) (auto-fetches the UCI dataset if missing).

### 3. Cloud Deployment (Free Tier)

Both applications deploy independently from `main` with zero infrastructure management:

| Service | Platform | Live URL | Config |
| :--- | :--- | :--- | :--- |
| **Shopper Segment Finder (Streamlit UI)** | [Streamlit Community Cloud](https://share.streamlit.io/) | `https://<your-streamlit-app>.streamlit.app` *(update after deploy)* | `deployment/app.py` + `deployment/requirements.txt` (Python `3.11`) |
| **Prediction & Evaluation API (FastAPI)** | [Render](https://render.com/) | `https://<your-render-service>.onrender.com/docs` *(update after deploy)* | [`render.yaml`](./render.yaml) Blueprint |

#### Deploy FastAPI Backend to Render
1. Sign in to [Render](https://dashboard.render.com/) → **New +** → **Blueprint**.
2. Connect this GitHub repository — Render automatically detects [`render.yaml`](./render.yaml) and configures the Python `3.11` environment, build/start commands, and `/api/health` check.
3. Optional environment variables:
   - `ALLOWED_ORIGINS`: Comma-separated allowed CORS origins (defaults to `*`).
   - `RETRAIN_API_KEY`: Leave unset to keep `POST /api/retrain` disabled on the free tier (`503`), or set a secret key and pass it via the `X-API-Key` header.

#### Deploy Streamlit UI to Streamlit Community Cloud
1. Sign in to [share.streamlit.io](https://share.streamlit.io/) → **Create app** → **Deploy a public app from GitHub**.
2. Select this repository, branch `main`, and set **Main file path** to `deployment/app.py`.
3. Under **Advanced settings**, select **Python `3.11`** (required by `scikit-learn==1.8.0` in `deployment/requirements.txt`) and click **Deploy**.

---

## 🌐 API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health and loaded model readiness check |
| `GET` | `/api/dataset/summary` | Dataset metadata, total rows (`12,330`), and train/test counts |
| `GET` | `/api/dataset/distribution` | Numerical 5-number summaries and categorical value counts |
| `GET` | `/api/dataset/rows` | Paginated, filterable session records |
| `GET` | `/api/models/results` | Full held-out test metrics and 5-fold CV scores |
| `GET` | `/api/models/comparison` | Side-by-side model comparison table |
| `GET` | `/api/evaluation/confusion-matrix` | Test confusion matrices and classification reports |
| `GET` | `/api/evaluation/roc` | ROC curve coordinates (`fpr`, `tpr`) and AUC scores |
| `GET` | `/api/evaluation/precision-recall` | Precision-Recall curve coordinates |
| `GET` | `/api/features/importance` | Permutation and Gini feature importance scores |
| `POST` | `/api/predict` | Single-session purchase prediction and probability score |
| `POST` | `/api/retrain` | Triggers full pipeline retraining via 5-fold Stratified `GridSearchCV` |

<details>
<summary><strong>Example Inference Request (<code>POST /api/predict</code>)</strong></summary>

```bash
curl -X POST "http://127.0.0.1:8000/api/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "SVM",
    "features": {
      "Administrative": 3,
      "Administrative_Duration": 85.0,
      "Informational": 1,
      "Informational_Duration": 20.0,
      "ProductRelated": 35,
      "ProductRelated_Duration": 1450.0,
      "BounceRates": 0.005,
      "ExitRates": 0.018,
      "PageValues": 28.5,
      "SpecialDay": 0.0,
      "Month": "Nov",
      "OperatingSystems": 2,
      "Browser": 2,
      "Region": 1,
      "TrafficType": 2,
      "VisitorType": "Returning_Visitor",
      "Weekend": false
    }
  }'
```

</details>

---

## 🧪 Running Tests

Verify dataset loading, preprocessing pipelines, serialized model artifacts, metrics integrity, and FastAPI endpoints:

```bash
python -m pytest backend/tests/test_backend.py -v
```

---

## 📂 Project Structure

<details>
<summary>Click to expand repository tree</summary>

```text
Online-Shopping-Purchase-Intention-Prediction/
├── README.md                                  # Project overview, benchmarks & setup guide
├── FINAL_PROJECT_REPORT.md                    # Comprehensive report covering all 5 models
├── MODEL_RESULTS.json                         # Consolidated CV & held-out test metrics
├── online_shoppers_intention.csv              # Canonical UCI dataset (12,330 sessions, 18 columns)
├── google_colab_notebook.ipynb                # Self-contained Google Colab notebook
├── requirements.txt                           # Root Python dependencies
│
├── notebooks/                                 # Consolidated End-to-End Walkthrough Notebooks
│   ├── 01_data_understanding.ipynb            # Schema audit, missing values & class balance
│   ├── 02_eda.ipynb                           # Univariate/bivariate analysis & correlations
│   ├── 03_model_training.ipynb                # Leak-free pipelines & 5-fold Stratified GridSearchCV
│   └── 04_model_evaluation.ipynb              # Held-out test evaluation, ROC/PR & importance
│
├── reports/
│   └── figures/                               # Generated EDA & model evaluation plots (PNG)
│
├── individual_models/                         # Individual Model Notebooks, Pipelines & CSV Results
│   ├── IT25100737_Logistic_Regression/
│   ├── IT25100153_Random_Forest/
│   ├── IT25101477_SVM/
│   ├── IT25102733_Decision_Tree/
│   └── IT25102287_KMeans_Clustering/
│
├── backend/                                   # FastAPI Inference & Evaluation Server
│   ├── app/                                   # Routes, ML services, schemas & preprocessing
│   ├── artifacts/                             # Serialized evaluation metrics & plots
│   ├── models/                                # Trained joblib pipelines (SVM & Decision Tree)
│   └── tests/                                 # Automated pytest suite (test_backend.py)
│
└── deployment/                                # Streamlit Shopper Segment Finder App
    ├── app.py                                 # PurchaseSense interactive UI
    ├── predict.py                             # Real-time cluster assignment logic
    ├── kmeans_prep.py                         # Custom log/capping/scaling transformer
    ├── kmeans_segmentation_pipeline.joblib    # Trained K-Means pipeline (k=3)
    └── segment_info.json                      # Cluster personas & marketing recommendations
```

</details>

---

## ⚖️ Ethical Considerations & Responsible AI

- **Data Privacy:** The UCI dataset contains anonymous session telemetry with zero Personally Identifiable Information (PII). Production deployments must enforce GDPR/ePrivacy consent and opt-out controls.
- **Fairness & Non-Discrimination:** Technical and geographic proxies (`Region`, `Browser`, `OperatingSystems`) must never be used for discriminatory pricing or service throttling.
- **Imbalance Mitigation:** Applying `class_weight='balanced'` and in-fold `SMOTE` prevents minority-class buyers from being statistically ignored.
- **Human-in-the-Loop:** Predicted probabilities (`predict_proba`) and persona clusters are decision-support signals meant to complement human merchandising judgment.

---

## 👥 Team & Model Navigation

Developed for **IT2011 - Artificial Intelligence and Machine Learning (SLIIT)**. All consolidated deliverables reside on `main`, with each member's individual model artifacts available both in [`individual_models/`](./individual_models/) and on their dedicated Git branch:

| Member | Assigned Model | Paradigm | Artifacts on `main` | Dedicated Branch |
| :--- | :--- | :--- | :--- | :--- |
| **IT25100153 - Hayas MLM** | **Random Forest** | Supervised (Ensemble) | [`IT25100153_Random_Forest/`](./individual_models/IT25100153_Random_Forest/) | `IT25100153-Random-Forest` |
| **IT25100737 - Rukshan PKR** | **Logistic Regression** | Supervised (Linear Baseline) | [`IT25100737_Logistic_Regression/`](./individual_models/IT25100737_Logistic_Regression/) | `IT25100737-Logistic-Regression` |
| **IT25101477 - Ahamed MJS** | **Support Vector Machine (SVM)** | Supervised (Kernel Margin) | [`IT25101477_SVM/`](./individual_models/IT25101477_SVM/) | `IT25101477-SVM` |
| **IT25102733 - Fernando WMMPD** | **Decision Tree** | Supervised (Rule-Based Tree) | [`IT25102733_Decision_Tree/`](./individual_models/IT25102733_Decision_Tree/) | `IT25102733-Fernando-WMMPD` |
| **IT25102287 - Eragoda WMSP** | **K-Means Clustering (+PCA)** | Unsupervised (Segmentation) | [`IT25102287_KMeans_Clustering/`](./individual_models/IT25102287_KMeans_Clustering/) | `IT25102287_Eragoda-WMSP` |

---

<p align="center">
  <a href="#-online-shopping-purchase-intention-prediction">⬆ Back to top</a>
</p>
