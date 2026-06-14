# Customer Churn Prediction — ML Classification Pipeline

Supervised binary classification pipeline comparing **Logistic Regression, Random Forest, Gradient Boosting, and SVM** on a 1,000-customer telecom churn dataset.

---

## 📁 Project Structure

```
churn-classification/
├── churn_classification_notebook.py   # Main ML pipeline (data → models → plots)
├── generate_report.py                 # Generates the PDF report from saved plots
├── churn_task_document.docx           # Full task document (this file)
├── churn_classification_report.pdf    # Auto-generated PDF summary report
├── README.md                          # This file
└── outputs/
    ├── fig1_eda.png                   # EDA overview (4-panel)
    ├── fig2_cv.png                    # Cross-validation bar chart
    ├── fig3_roc.png                   # ROC curves
    ├── fig4_cm.png                    # Confusion matrices
    ├── fig5_importance.png            # Feature importances (RF)
    ├── fig6_metrics_heatmap.png       # Metrics heatmap
    └── metrics_summary.csv            # Test-set metrics table
```

---

## ⚙️ Environment Setup

### Prerequisites

| Tool    | Minimum Version | Check Command         |
|---------|-----------------|-----------------------|
| Python  | 3.9+            | `python3 --version`   |
| pip     | 22+             | `pip --version`       |

### 1 — Clone / Download

```bash
# If in a git repo:
git clone <repo-url>
cd churn-classification

# Or simply place all .py files in one folder and cd into it.
```

### 2 — Create a Virtual Environment (Recommended)

```bash
# Create
python3 -m venv .venv

# Activate — macOS / Linux
source .venv/bin/activate

# Activate — Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Activate — Windows (CMD)
.venv\Scripts\activate.bat
```

### 3 — Install Dependencies

```bash
pip install --upgrade pip

pip install \
  numpy>=1.24 \
  pandas>=2.0 \
  scikit-learn>=1.3 \
  matplotlib>=3.7 \
  seaborn>=0.12 \
  reportlab>=4.0 \
  Pillow>=10.0
```

Or use the requirements file:

```bash
pip install -r requirements.txt
```

**requirements.txt** contents:
```
numpy>=1.24
pandas>=2.0
scikit-learn>=1.3
matplotlib>=3.7
seaborn>=0.12
reportlab>=4.0
Pillow>=10.0
```

---

## ▶️ Running the Pipeline

### Step 1 — Run the Main ML Notebook / Script

```bash
python3 churn_classification_notebook.py
```

**What this does:**
- Generates the synthetic 1,000-customer churn dataset
- Preprocesses features and performs an 80/20 stratified train/test split
- Runs 5-fold stratified cross-validation on all four models
- Fits final models on the full training set and evaluates on test set
- Saves all 6 plots as PNG files (fig1_eda.png … fig6_metrics_heatmap.png)
- Saves metrics_summary.csv

**Expected output (stdout):**
```
Dataset shape: (1000, 10)
Churn rate: 17.2%
Train size: 800 | Test size: 200
Train churn rate: 17.2% | Test churn rate: 17.5%

Logistic Regression
  accuracy    : 0.8438 ± 0.0213
  roc_auc     : 0.8097 ± 0.0314
...

=== TEST SET METRICS ===
                      accuracy  precision  recall     f1  roc_auc
Logistic Regression    0.8550     0.6923  0.2647  0.383   0.7721
Random Forest          0.8400     0.6250  0.1471  0.238   0.6883
Gradient Boosting      0.8250     0.4667  0.2059  0.286   0.6922
SVM                    0.8300     0.5000  0.0588  0.105   0.7381

All plots saved successfully.
```

**Expected runtime:** ~30–60 seconds (SVM is slowest with probability=True)

---

### Step 2 — Generate the PDF Report

```bash
python3 generate_report.py
```

**What this does:**
- Reads the saved PNG plots from the working directory
- Builds a 7-section formatted PDF report using ReportLab
- Saves `churn_classification_report.pdf`

**Expected output:**
```
PDF saved to: churn_classification_report.pdf
```

---

### Step 3 — (Optional) Run Both in One Command

```bash
python3 churn_classification_notebook.py && python3 generate_report.py
```

---

## 📊 Results Summary

| Model                | Accuracy | Precision | Recall | F1    | ROC-AUC |
|----------------------|----------|-----------|--------|-------|---------|
| **Logistic Regression** ⭐ | **0.855** | **0.692** | 0.265 | **0.383** | **0.772** |
| Random Forest        | 0.840    | 0.625     | 0.147  | 0.238 | 0.688   |
| Gradient Boosting    | 0.825    | 0.467     | 0.206  | 0.286 | 0.692   |
| SVM (RBF)            | 0.830    | 0.500     | 0.059  | 0.105 | 0.738   |

**Recommended model: Logistic Regression** — best ROC-AUC, F1, and Precision; fully interpretable; stable CV performance.

---

## 🔧 Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: No module named 'sklearn'` | Run `pip install scikit-learn` |
| `ModuleNotFoundError: No module named 'reportlab'` | Run `pip install reportlab` |
| Plots not saved | Ensure write permissions in the working directory |
| PDF images missing | Run `churn_classification_notebook.py` **before** `generate_report.py` |
| Slow SVM training | Normal — SVM with `probability=True` uses 5-fold internal CV; expected ~20s |
| `UserWarning: Matplotlib is currently using agg` | Safe to ignore — Agg is the correct non-interactive backend |

---

## 🧪 Reproducing Results Exactly

All random seeds are fixed:

```python
np.random.seed(42)          # dataset generation
train_test_split(..., random_state=42)
StratifiedKFold(..., random_state=42)
LogisticRegression(..., random_state=42)
RandomForestClassifier(..., random_state=42)
GradientBoostingClassifier(..., random_state=42)
SVC(..., random_state=42)
```

Re-running on the same Python + scikit-learn version will produce **identical** numbers.

---

## 📌 Key Design Decisions

- **Stratified splits** throughout to handle 17% class imbalance without SMOTE
- **Pipeline wrapping** ensures StandardScaler is fit only on train folds (no data leakage)
- **probability=True** on SVM enables ROC-AUC computation (uses Platt scaling internally)
- **Agg backend** for matplotlib ensures headless server compatibility

---

## 📬 Contact / Extending the Pipeline

To add a new model, insert it into the `models` dict in `churn_classification_notebook.py`:

```python
from sklearn.neighbors import KNeighborsClassifier

models['KNN'] = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', KNeighborsClassifier(n_neighbors=7))
])
```

All cross-validation, test evaluation, and plotting loops will automatically include it.
