"""
Customer Churn Classification — Full ML Pipeline
Compares: Logistic Regression, Random Forest, Gradient Boosting, SVM
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ─────────────────────────────────────────────
# 1. SYNTHETIC CHURN DATASET
# ─────────────────────────────────────────────
def create_churn_dataset(n=1000):
    np.random.seed(42)
    n = 1000
    tenure          = np.random.randint(1, 72, n)
    monthly_charges = np.round(np.random.uniform(20, 120, n), 2)
    total_charges   = np.round(monthly_charges * tenure + np.random.normal(0, 50, n), 2)
    num_services    = np.random.randint(1, 8, n)
    contract_type   = np.random.choice([0, 1, 2], n, p=[0.5, 0.3, 0.2])  # month/1yr/2yr
    support_calls   = np.random.poisson(2, n)
    payment_method  = np.random.randint(0, 4, n)
    age             = np.random.randint(18, 75, n)
    avg_daily_usage = np.round(np.random.uniform(0.5, 10, n), 2)

    # Churn probability — realistic signal (~28% churn rate)
    logit = (
        -0.5
        - 0.04 * tenure
        + 0.015 * monthly_charges
        - 0.25 * num_services
        - 0.9  * contract_type
        + 0.35 * support_calls
        - 0.008 * age
        + np.random.normal(0, 0.4, n)
    )
    prob = 1 / (1 + np.exp(-logit))
    churn = (np.random.rand(n) < prob).astype(int)

    df = pd.DataFrame({
        'tenure':          tenure,
        'monthly_charges': monthly_charges,
        'total_charges':   np.clip(total_charges, 0, None),
        'num_services':    num_services,
        'contract_type':   contract_type,
        'support_calls':   support_calls,
        'payment_method':  payment_method,
        'age':             age,
        'avg_daily_usage': avg_daily_usage,
        'churn':           churn
    })
    return df

df = create_churn_dataset()
print(f"Dataset shape: {df.shape}")
print(f"Churn rate: {df['churn'].mean():.1%}")
print(df.describe().round(2))

# ─────────────────────────────────────────────
# 2. PREPROCESSING & SPLIT
# ─────────────────────────────────────────────
X = df.drop('churn', axis=1)
y = df['churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")
print(f"Train churn rate: {y_train.mean():.1%} | Test churn rate: {y_test.mean():.1%}")

# ─────────────────────────────────────────────
# 3. MODEL DEFINITIONS
# ─────────────────────────────────────────────
models = {
    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=1000, random_state=42))
    ]),
    'Random Forest': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=200, max_depth=8,
                                        min_samples_leaf=5, random_state=42))
    ]),
    'Gradient Boosting': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', GradientBoostingClassifier(n_estimators=150, learning_rate=0.1,
                                            max_depth=4, random_state=42))
    ]),
    'SVM': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', SVC(kernel='rbf', probability=True, random_state=42))
    ]),
}

# ─────────────────────────────────────────────
# 4. CROSS-VALIDATION
# ─────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

cv_results = {}
for name, model in models.items():
    scores = cross_validate(model, X_train, y_train, cv=cv,
                            scoring=cv_scoring, return_train_score=False)
    cv_results[name] = {m: scores[f'test_{m}'] for m in cv_scoring}
    print(f"\n{name}")
    for m in cv_scoring:
        arr = cv_results[name][m]
        print(f"  {m:12s}: {arr.mean():.4f} ± {arr.std():.4f}")

# ─────────────────────────────────────────────
# 5. FIT ON TRAIN, EVALUATE ON TEST
# ─────────────────────────────────────────────
test_results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    test_results[name] = {
        'model':    model,
        'y_pred':   y_pred,
        'y_proba':  y_proba,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision':precision_score(y_test, y_pred),
        'recall':   recall_score(y_test, y_pred),
        'f1':       f1_score(y_test, y_pred),
        'roc_auc':  roc_auc_score(y_test, y_proba),
    }

# Summary table
metrics_df = pd.DataFrame({
    name: {k: v for k, v in res.items() if k not in ('model','y_pred','y_proba')}
    for name, res in test_results.items()
}).T.round(4)
print("\n=== TEST SET METRICS ===")
print(metrics_df.to_string())

# ─────────────────────────────────────────────
# 6. PLOTS
# ─────────────────────────────────────────────
PALETTE = {
    'Logistic Regression': '#4C72B0',
    'Random Forest':       '#55A868',
    'Gradient Boosting':   '#C44E52',
    'SVM':                 '#8172B2',
}

# --- Fig 1: EDA (2×2) ---
fig1, axes = plt.subplots(2, 2, figsize=(12, 9))
fig1.suptitle('Customer Churn — Exploratory Data Analysis', fontsize=15, fontweight='bold', y=1.01)

# 1a: Churn distribution
ax = axes[0, 0]
counts = df['churn'].value_counts()
bars = ax.bar(['Retained', 'Churned'], counts.values,
               color=['#55A868', '#C44E52'], edgecolor='white', linewidth=1.5)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 8,
            f'{val}\n({val/len(df):.1%})', ha='center', fontsize=10)
ax.set_title('Class Distribution', fontweight='bold')
ax.set_ylabel('Count')
ax.set_ylim(0, counts.max() * 1.2)
ax.spines[['top','right']].set_visible(False)

# 1b: Tenure by churn
ax = axes[0, 1]
for label, color, name in [(0,'#55A868','Retained'),(1,'#C44E52','Churned')]:
    data = df[df['churn']==label]['tenure']
    ax.hist(data, bins=20, alpha=0.65, color=color, label=name, edgecolor='white')
ax.set_title('Tenure Distribution by Churn', fontweight='bold')
ax.set_xlabel('Tenure (months)')
ax.set_ylabel('Count')
ax.legend()
ax.spines[['top','right']].set_visible(False)

# 1c: Monthly charges boxplot
ax = axes[1, 0]
data_ret = df[df['churn']==0]['monthly_charges']
data_ch  = df[df['churn']==1]['monthly_charges']
bp = ax.boxplot([data_ret, data_ch], patch_artist=True,
                medianprops=dict(color='white', linewidth=2))
for patch, color in zip(bp['boxes'], ['#55A868','#C44E52']):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)
ax.set_xticklabels(['Retained', 'Churned'])
ax.set_title('Monthly Charges by Churn', fontweight='bold')
ax.set_ylabel('Monthly Charges ($)')
ax.spines[['top','right']].set_visible(False)

# 1d: Correlation heatmap
ax = axes[1, 1]
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, ax=ax, mask=mask, annot=True, fmt='.2f',
            cmap='RdYlGn', center=0, linewidths=0.5,
            annot_kws={'size': 7}, vmin=-1, vmax=1)
ax.set_title('Feature Correlation Matrix', fontweight='bold')

fig1.tight_layout()
fig1.savefig('/home/claude/fig1_eda.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig1_eda.png")

# --- Fig 2: CV comparison bar chart ---
fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
fig2.suptitle('5-Fold Cross-Validation Results', fontsize=14, fontweight='bold')

metric_pairs = [
    (['accuracy','precision','recall','f1'], axes2[0], 'Classification Metrics (Mean ± Std)'),
    (['roc_auc'],                            axes2[1], 'ROC-AUC'),
]
for metrics_list, ax, title in metric_pairs:
    model_names = list(cv_results.keys())
    x = np.arange(len(metrics_list))
    width = 0.18
    offsets = np.linspace(-(len(model_names)-1)/2, (len(model_names)-1)/2, len(model_names)) * width
    for i, mname in enumerate(model_names):
        means = [cv_results[mname][m].mean() for m in metrics_list]
        stds  = [cv_results[mname][m].std()  for m in metrics_list]
        ax.bar(x + offsets[i], means, width*0.9, label=mname,
               color=list(PALETTE.values())[i], yerr=stds,
               capsize=3, alpha=0.85, error_kw={'linewidth':1.2})
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace('_',' ').title() for m in metrics_list])
    ax.set_ylim(0.5, 1.0)
    ax.set_title(title, fontweight='bold')
    ax.legend(fontsize=8, loc='lower right')
    ax.spines[['top','right']].set_visible(False)
    ax.set_ylabel('Score')

fig2.tight_layout()
fig2.savefig('/home/claude/fig2_cv.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig2_cv.png")

# --- Fig 3: ROC curves ---
fig3, ax = plt.subplots(figsize=(8, 7))
for name, res in test_results.items():
    fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
    ax.plot(fpr, tpr, label=f"{name} (AUC={res['roc_auc']:.3f})",
            color=PALETTE[name], linewidth=2)
ax.plot([0,1],[0,1],'--', color='gray', linewidth=1, label='Random Classifier')
ax.fill_between([0,1],[0,1], alpha=0.05, color='gray')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves — Test Set', fontsize=14, fontweight='bold')
ax.legend(fontsize=10, loc='lower right')
ax.spines[['top','right']].set_visible(False)
fig3.tight_layout()
fig3.savefig('/home/claude/fig3_roc.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig3_roc.png")

# --- Fig 4: Confusion matrices (2×2) ---
fig4, axes4 = plt.subplots(2, 2, figsize=(12, 10))
fig4.suptitle('Confusion Matrices — Test Set', fontsize=14, fontweight='bold')
for ax, (name, res) in zip(axes4.flatten(), test_results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap='Blues',
                xticklabels=['Retained','Churned'],
                yticklabels=['Retained','Churned'],
                linewidths=0.5, cbar=False,
                annot_kws={'size': 13, 'weight': 'bold'})
    ax.set_title(f'{name}\nF1={res["f1"]:.3f}  AUC={res["roc_auc"]:.3f}',
                 fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
fig4.tight_layout()
fig4.savefig('/home/claude/fig4_cm.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig4_cm.png")

# --- Fig 5: Feature importance (Random Forest) ---
rf_model = test_results['Random Forest']['model'].named_steps['clf']
importances = rf_model.feature_importances_
feat_names  = X.columns.tolist()
sorted_idx  = np.argsort(importances)

fig5, ax = plt.subplots(figsize=(9, 6))
colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(feat_names)))
bars = ax.barh(np.array(feat_names)[sorted_idx], importances[sorted_idx],
               color=colors, edgecolor='white')
ax.set_xlabel('Feature Importance (Gini)', fontsize=12)
ax.set_title('Random Forest — Feature Importances', fontsize=14, fontweight='bold')
for bar, val in zip(bars, importances[sorted_idx]):
    ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', fontsize=9)
ax.spines[['top','right']].set_visible(False)
fig5.tight_layout()
fig5.savefig('/home/claude/fig5_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig5_importance.png")

# --- Fig 6: Test metrics heatmap ---
fig6, ax = plt.subplots(figsize=(10, 4))
heat_data = metrics_df[['accuracy','precision','recall','f1','roc_auc']].astype(float)
sns.heatmap(heat_data, annot=True, fmt='.4f', cmap='YlGn',
            ax=ax, linewidths=0.5, vmin=0.6, vmax=1.0,
            annot_kws={'size':11, 'weight':'bold'})
ax.set_title('Test Set Metrics — All Models', fontsize=14, fontweight='bold')
ax.set_xticklabels([c.replace('_',' ').title() for c in heat_data.columns], fontsize=11)
fig6.tight_layout()
fig6.savefig('/home/claude/fig6_metrics_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig6_metrics_heatmap.png")

# Save metrics CSV for report
metrics_df.to_csv('/home/claude/metrics_summary.csv')
print("\nAll plots saved successfully.")
print(metrics_df)
