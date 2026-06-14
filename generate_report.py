"""Generate the PDF model selection report."""

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, Image, PageBreak, KeepTogether
)
from reportlab.platypus.flowables import HRFlowable
import os

# ── palette ──────────────────────────────────
C_BLUE   = colors.HexColor('#1A3A5C')
C_TEAL   = colors.HexColor('#2E7D8C')
C_LIGHT  = colors.HexColor('#E8F4F8')
C_ACCENT = colors.HexColor('#C44E52')
C_GREEN  = colors.HexColor('#55A868')
C_GRAY   = colors.HexColor('#666666')
C_LGRAY  = colors.HexColor('#F5F5F5')
C_WHITE  = colors.white

OUTPUT = '/mnt/user-data/outputs/churn_classification_report.pdf'
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

doc = SimpleDocTemplate(
    OUTPUT, pagesize=letter,
    leftMargin=0.85*inch, rightMargin=0.85*inch,
    topMargin=0.9*inch, bottomMargin=0.9*inch,
    title='Customer Churn Classification Report'
)

styles = getSampleStyleSheet()

def S(name, **kwargs):
    return ParagraphStyle(name, **kwargs)

style_title    = S('Title2',    fontSize=26, textColor=C_BLUE,   fontName='Helvetica-Bold',
                   spaceAfter=6, alignment=TA_CENTER)
style_subtitle = S('Sub',       fontSize=13, textColor=C_TEAL,   fontName='Helvetica',
                   spaceAfter=4, alignment=TA_CENTER)
style_meta     = S('Meta',      fontSize=9,  textColor=C_GRAY,   fontName='Helvetica',
                   spaceAfter=18, alignment=TA_CENTER)
style_h1       = S('H1',        fontSize=14, textColor=C_BLUE,   fontName='Helvetica-Bold',
                   spaceBefore=16, spaceAfter=6)
style_h2       = S('H2',        fontSize=11, textColor=C_TEAL,   fontName='Helvetica-Bold',
                   spaceBefore=10, spaceAfter=4)
style_body     = S('Body',      fontSize=10, textColor=colors.black, fontName='Helvetica',
                   spaceAfter=8, leading=15, alignment=TA_JUSTIFY)
style_bullet   = S('Bullet',    fontSize=10, textColor=colors.black, fontName='Helvetica',
                   spaceAfter=4, leading=14, leftIndent=14, bulletIndent=4)
style_caption  = S('Caption',   fontSize=8,  textColor=C_GRAY,   fontName='Helvetica-Oblique',
                   spaceAfter=12, alignment=TA_CENTER)
style_winner   = S('Winner',    fontSize=11, textColor=C_BLUE,   fontName='Helvetica-Bold',
                   spaceAfter=6, alignment=TA_CENTER, backColor=C_LIGHT,
                   borderPad=6)
style_verdict  = S('Verdict',   fontSize=10, textColor=colors.black, fontName='Helvetica',
                   spaceAfter=6, leading=15, alignment=TA_JUSTIFY,
                   backColor=C_LIGHT, borderPad=8, borderColor=C_TEAL, borderWidth=1)

def img(path, w=6.5*inch):
    if os.path.exists(path):
        from PIL import Image as PILImage
        with PILImage.open(path) as im:
            pw, ph = im.size
        ratio = ph / pw
        return Image(path, width=w, height=w * ratio)
    return Paragraph(f'[Image not found: {path}]', style_body)

def hr(color=C_TEAL, thickness=1):
    return HRFlowable(width='100%', thickness=thickness, color=color, spaceAfter=6)

def bullet(text):
    return Paragraph(f'• {text}', style_bullet)

story = []

# ══════════════════════════════════════════════
# COVER
# ══════════════════════════════════════════════
story.append(Spacer(1, 0.6*inch))
story.append(Paragraph('Customer Churn Prediction', style_title))
story.append(Paragraph('Supervised Classification — Model Evaluation Report', style_subtitle))
story.append(hr(C_TEAL, 2))
story.append(Spacer(1, 0.1*inch))
story.append(Paragraph('June 2026  ·  Dataset: 1,000 customers  ·  Features: 9  ·  Algorithms: 4', style_meta))

# colored summary box
cover_data = [
    ['Dataset', 'Task', 'Best Model', 'Best ROC-AUC'],
    ['1,000 records\n9 features', 'Binary Classification\n(Churn / Retained)', 'Logistic\nRegression', '0.772'],
]
cover_tbl = Table(cover_data, colWidths=[1.5*inch, 1.8*inch, 1.8*inch, 1.4*inch])
cover_tbl.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0),  C_BLUE),
    ('TEXTCOLOR',    (0,0), (-1,0),  C_WHITE),
    ('FONTNAME',     (0,0), (-1,0),  'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,0),  10),
    ('BACKGROUND',   (0,1), (-1,-1), C_LIGHT),
    ('FONTNAME',     (0,1), (-1,-1), 'Helvetica'),
    ('FONTSIZE',     (0,1), (-1,-1), 10),
    ('ALIGN',        (0,0), (-1,-1), 'CENTER'),
    ('VALIGN',       (0,0), (-1,-1), 'MIDDLE'),
    ('ROWBACKGROUNDS',(0,1),(-1,-1), [C_LIGHT, C_WHITE]),
    ('ROWHEIGHT',    (0,1), (-1,-1), 30),
    ('BOX',          (0,0), (-1,-1), 1, C_TEAL),
    ('INNERGRID',    (0,0), (-1,-1), 0.5, C_TEAL),
    ('TOPPADDING',   (0,0), (-1,-1), 7),
    ('BOTTOMPADDING',(0,0), (-1,-1), 7),
]))
story.append(cover_tbl)
story.append(Spacer(1, 0.3*inch))
story.append(PageBreak())

# ══════════════════════════════════════════════
# 1. INTRODUCTION
# ══════════════════════════════════════════════
story.append(Paragraph('1. Introduction & Objective', style_h1))
story.append(hr())
story.append(Paragraph(
    'Customer churn — when a subscriber cancels their service — is a critical business metric. '
    'Acquiring a new customer costs 5–25× more than retaining an existing one, making early churn '
    'prediction extremely valuable. This report documents a full supervised classification pipeline '
    'applied to a synthetic telecom dataset, comparing four machine learning algorithms across '
    'rigorous cross-validation and held-out test evaluation.',
    style_body))

story.append(Paragraph('Objectives', style_h2))
for t in [
    'Preprocess a realistic customer dataset and engineer a clean feature matrix.',
    'Train and tune four classifiers: Logistic Regression, Random Forest, Gradient Boosting, SVM.',
    'Evaluate via 5-fold stratified cross-validation and a held-out test set (20%).',
    'Report Accuracy, Precision, Recall, F1-score, and ROC-AUC.',
    'Identify the best-performing model and provide actionable recommendations.',
]:
    story.append(bullet(t))

# ══════════════════════════════════════════════
# 2. DATASET & EDA
# ══════════════════════════════════════════════
story.append(Spacer(1, 0.1*inch))
story.append(Paragraph('2. Dataset & Exploratory Data Analysis', style_h1))
story.append(hr())
story.append(Paragraph(
    'The dataset contains 1,000 customer records with 9 predictive features and a binary churn label. '
    'The overall churn rate is 17.2%, creating a moderate class imbalance (roughly 5:1 retained-to-churned). '
    'No missing values were present. All features were retained as-is; tree-based models are invariant '
    'to scale, while LR and SVM were wrapped in a StandardScaler pipeline.',
    style_body))

story.append(Paragraph('Feature Descriptions', style_h2))
feat_data = [
    ['Feature', 'Type', 'Description'],
    ['tenure',           'Numeric', 'Months as a customer (1–71)'],
    ['monthly_charges',  'Numeric', 'Monthly bill amount ($20–$120)'],
    ['total_charges',    'Numeric', 'Cumulative spend (derived)'],
    ['num_services',     'Numeric', 'Number of subscribed services (1–7)'],
    ['contract_type',    'Ordinal', '0=Month-to-Month, 1=One Year, 2=Two Year'],
    ['support_calls',    'Numeric', 'Customer support contacts (Poisson λ=2)'],
    ['payment_method',   'Nominal', 'Payment channel (0–3)'],
    ['age',              'Numeric', 'Customer age (18–74)'],
    ['avg_daily_usage',  'Numeric', 'Average daily usage hours (0.5–10)'],
]
ft = Table(feat_data, colWidths=[1.6*inch, 1*inch, 4.4*inch])
ft.setStyle(TableStyle([
    ('BACKGROUND',    (0,0),  (-1,0),   C_BLUE),
    ('TEXTCOLOR',     (0,0),  (-1,0),   C_WHITE),
    ('FONTNAME',      (0,0),  (-1,0),   'Helvetica-Bold'),
    ('FONTSIZE',      (0,0),  (-1,-1),  9),
    ('ROWBACKGROUNDS',(0,1),  (-1,-1),  [C_WHITE, C_LGRAY]),
    ('BOX',           (0,0),  (-1,-1),  0.5, C_TEAL),
    ('INNERGRID',     (0,0),  (-1,-1),  0.3, colors.HexColor('#CCCCCC')),
    ('TOPPADDING',    (0,0),  (-1,-1),  4),
    ('BOTTOMPADDING', (0,0),  (-1,-1),  4),
]))
story.append(ft)
story.append(Spacer(1, 0.15*inch))

story.append(img('/home/claude/fig1_eda.png', w=6.5*inch))
story.append(Paragraph(
    'Figure 1. EDA overview: class distribution, tenure histogram by churn label, '
    'monthly charges boxplot, and pairwise correlation heatmap.',
    style_caption))

story.append(Paragraph('Key EDA Findings', style_h2))
for t in [
    'Churn rate is 17.2% — moderate imbalance; stratified splits ensure representative folds.',
    'Churned customers have lower average tenure (shorter-tenured customers are higher risk).',
    'Higher monthly charges correlate weakly but positively with churn.',
    'Support calls show the strongest positive correlation with churn (r ≈ 0.35).',
    'Contract type is strongly negatively correlated — longer contracts reduce churn risk.',
    'total_charges is highly collinear with tenure × monthly_charges (expected by construction).',
]:
    story.append(bullet(t))

# ══════════════════════════════════════════════
# 3. METHODOLOGY
# ══════════════════════════════════════════════
story.append(PageBreak())
story.append(Paragraph('3. Methodology', style_h1))
story.append(hr())

story.append(Paragraph('3.1 Preprocessing Pipeline', style_h2))
story.append(Paragraph(
    'Each model was wrapped in a scikit-learn Pipeline. Numerical features were standardized '
    '(zero mean, unit variance) using StandardScaler — critical for Logistic Regression and SVM '
    'whose optimisation is distance-sensitive. Tree-based models (RF, GBM) are scale-invariant '
    'but were included in the pipeline for consistency. No categorical encoding was needed as '
    'ordinal/nominal features were already integer-encoded.',
    style_body))

story.append(Paragraph('3.2 Train / Test Split', style_h2))
story.append(Paragraph(
    'Data was split 80/20 (train=800, test=200) using stratified sampling to preserve the 17% '
    'churn rate in both partitions. The random state was fixed (seed=42) for full reproducibility.',
    style_body))

story.append(Paragraph('3.3 Cross-Validation Strategy', style_h2))
story.append(Paragraph(
    '5-fold Stratified K-Fold cross-validation was applied to the training set. '
    'Stratification ensures each fold maintains the original class ratio, which is essential under '
    'class imbalance. Mean ± standard deviation of five metrics were recorded per model: '
    'Accuracy, Precision, Recall, F1, and ROC-AUC.',
    style_body))

story.append(Paragraph('3.4 Algorithms', style_h2))
algo_data = [
    ['Algorithm', 'Key Hyperparameters', 'Strengths'],
    ['Logistic Regression', 'max_iter=1000, C=1.0 (default)', 'Interpretable, fast, probabilistic output, linear decision boundary'],
    ['Random Forest',       'n_estimators=200, max_depth=8, min_samples_leaf=5', 'Robust to outliers, handles non-linearity, built-in feature importance'],
    ['Gradient Boosting',   'n_estimators=150, lr=0.1, max_depth=4', 'High accuracy on tabular data, sequential error correction'],
    ['SVM (RBF)',            'kernel=rbf, probability=True', 'Effective in high-dimension, good margin maximization'],
]
at = Table(algo_data, colWidths=[1.5*inch, 2.3*inch, 2.7*inch])
at.setStyle(TableStyle([
    ('BACKGROUND',    (0,0),  (-1,0),  C_TEAL),
    ('TEXTCOLOR',     (0,0),  (-1,0),  C_WHITE),
    ('FONTNAME',      (0,0),  (-1,0),  'Helvetica-Bold'),
    ('FONTSIZE',      (0,0),  (-1,-1), 9),
    ('ROWBACKGROUNDS',(0,1),  (-1,-1), [C_WHITE, C_LGRAY]),
    ('BOX',           (0,0),  (-1,-1), 0.5, C_TEAL),
    ('INNERGRID',     (0,0),  (-1,-1), 0.3, colors.HexColor('#CCCCCC')),
    ('TOPPADDING',    (0,0),  (-1,-1), 5),
    ('BOTTOMPADDING', (0,0),  (-1,-1), 5),
    ('VALIGN',        (0,0),  (-1,-1), 'TOP'),
]))
story.append(at)

# ══════════════════════════════════════════════
# 4. RESULTS
# ══════════════════════════════════════════════
story.append(Spacer(1, 0.15*inch))
story.append(Paragraph('4. Results', style_h1))
story.append(hr())

story.append(Paragraph('4.1 Cross-Validation Performance', style_h2))
story.append(img('/home/claude/fig2_cv.png', w=6.5*inch))
story.append(Paragraph(
    'Figure 2. Mean ± std of five CV metrics across 5 folds. Left: Accuracy, Precision, Recall, F1. '
    'Right: ROC-AUC. Logistic Regression leads on ROC-AUC (0.81) and F1.',
    style_caption))

story.append(Paragraph('4.2 ROC Curves — Test Set', style_h2))
story.append(img('/home/claude/fig3_roc.png', w=5.5*inch))
story.append(Paragraph(
    'Figure 3. Receiver Operating Characteristic curves on the held-out test set. '
    'Logistic Regression achieves the highest AUC (0.772), followed by SVM (0.738).',
    style_caption))

story.append(PageBreak())
story.append(Paragraph('4.3 Test Set Metrics — Full Comparison', style_h2))

metrics = [
    ['Model',               'Accuracy', 'Precision', 'Recall', 'F1',   'ROC-AUC'],
    ['Logistic Regression', '0.855',    '0.692',     '0.265',  '0.383','0.772'],
    ['Random Forest',       '0.840',    '0.625',     '0.147',  '0.238','0.688'],
    ['Gradient Boosting',   '0.825',    '0.467',     '0.206',  '0.286','0.692'],
    ['SVM',                 '0.830',    '0.500',     '0.059',  '0.105','0.738'],
]
mt = Table(metrics, colWidths=[1.85*inch, 1*inch, 1*inch, 0.85*inch, 0.75*inch, 1.05*inch])
mt.setStyle(TableStyle([
    ('BACKGROUND',    (0,0),  (-1,0),  C_BLUE),
    ('TEXTCOLOR',     (0,0),  (-1,0),  C_WHITE),
    ('FONTNAME',      (0,0),  (-1,0),  'Helvetica-Bold'),
    ('FONTSIZE',      (0,0),  (-1,-1), 10),
    ('ALIGN',         (0,0),  (-1,-1), 'CENTER'),
    ('ROWBACKGROUNDS',(0,1),  (-1,-1), [colors.HexColor('#EAF5EA'), C_WHITE,
                                        C_WHITE, C_WHITE]),
    ('FONTNAME',      (0,1),  (-1,1),  'Helvetica-Bold'),  # highlight winner row
    ('TEXTCOLOR',     (0,1),  (-1,1),  C_GREEN),
    ('BOX',           (0,0),  (-1,-1), 1,   C_TEAL),
    ('INNERGRID',     (0,0),  (-1,-1), 0.4, colors.HexColor('#CCCCCC')),
    ('TOPPADDING',    (0,0),  (-1,-1), 6),
    ('BOTTOMPADDING', (0,0),  (-1,-1), 6),
]))
story.append(mt)
story.append(Paragraph(
    'Table 2. Test-set evaluation metrics. Green row = recommended model.',
    style_caption))

story.append(img('/home/claude/fig6_metrics_heatmap.png', w=6.5*inch))
story.append(Paragraph('Figure 4. Metrics heatmap — all four models on the test set.', style_caption))

story.append(Paragraph('4.4 Confusion Matrices', style_h2))
story.append(img('/home/claude/fig4_cm.png', w=6.5*inch))
story.append(Paragraph(
    'Figure 5. Confusion matrices for all four models. Logistic Regression captures the most '
    'true positives (churners correctly identified) while maintaining reasonable precision.',
    style_caption))

story.append(Paragraph('4.5 Feature Importances (Random Forest)', style_h2))
story.append(img('/home/claude/fig5_importance.png', w=6.5*inch))
story.append(Paragraph(
    'Figure 6. Random Forest Gini importance scores. Contract type and support calls are '
    'the strongest predictors, consistent with domain knowledge.',
    style_caption))

# ══════════════════════════════════════════════
# 5. MODEL SELECTION
# ══════════════════════════════════════════════
story.append(PageBreak())
story.append(Paragraph('5. Model Selection & Recommendation', style_h1))
story.append(hr())

story.append(Paragraph(
    '⭐  Recommended Model: Logistic Regression',
    style_winner))
story.append(Spacer(1, 0.05*inch))

verdict_text = (
    'Logistic Regression is the recommended production model for this churn prediction task. '
    'It achieves the best ROC-AUC (0.772 on test, 0.810 in CV) and the highest F1-score (0.383), '
    'outperforming all ensemble methods on this dataset. Its probabilistic outputs allow the business '
    'to set custom score thresholds — e.g., flag customers with P(churn) > 0.30 for proactive '
    'retention campaigns. The model is also fully interpretable via its coefficient vector, enabling '
    'compliance-friendly explanations.'
)
story.append(Paragraph(verdict_text, style_verdict))
story.append(Spacer(1, 0.1*inch))

story.append(Paragraph('Reasoning', style_h2))
reasons = [
    ('ROC-AUC',      'Best AUC (0.772 test / 0.810 CV) — it ranks churners vs. non-churners most reliably.'),
    ('F1-Score',     'Best F1 (0.383) — the most balanced precision-recall trade-off.'),
    ('Precision',    'Highest precision (0.692) — when it flags a churner, it is usually right.'),
    ('Interpretability', 'Coefficients are directly interpretable; contract_type and tenure are top negative drivers.'),
    ('Stability',    'Lowest CV variance, suggesting it generalises well on unseen data.'),
    ('Speed',        'Orders of magnitude faster to train and serve than ensemble methods.'),
]
reason_data = [['Criterion', 'Rationale']] + [[r[0], r[1]] for r in reasons]
rt = Table(reason_data, colWidths=[1.4*inch, 5.1*inch])
rt.setStyle(TableStyle([
    ('BACKGROUND',    (0,0),  (-1,0),  C_TEAL),
    ('TEXTCOLOR',     (0,0),  (-1,0),  C_WHITE),
    ('FONTNAME',      (0,0),  (-1,0),  'Helvetica-Bold'),
    ('FONTSIZE',      (0,0),  (-1,-1), 9),
    ('ROWBACKGROUNDS',(0,1),  (-1,-1), [C_WHITE, C_LGRAY]),
    ('BOX',           (0,0),  (-1,-1), 0.5, C_TEAL),
    ('INNERGRID',     (0,0),  (-1,-1), 0.3, colors.HexColor('#CCCCCC')),
    ('VALIGN',        (0,0),  (-1,-1), 'TOP'),
    ('TOPPADDING',    (0,0),  (-1,-1), 5),
    ('BOTTOMPADDING', (0,0),  (-1,-1), 5),
]))
story.append(rt)
story.append(Spacer(1, 0.1*inch))

story.append(Paragraph('Why Not Ensemble Methods?', style_h2))
for t in [
    'Random Forest: High accuracy (0.840) but very low recall (0.147), missing 85% of actual churners. '
     'Unsuitable when the business cost of a missed churn is high.',
    'Gradient Boosting: Lower AUC (0.692) and precision than LR on this dataset. May benefit from '
     'hyperparameter tuning (GridSearch) but did not outperform LR out-of-the-box.',
    'SVM: Highest precision (0.500) but extremely low recall (0.059) — nearly all churners are missed. '
     'Poor for imbalanced churn datasets without explicit threshold adjustment.',
]:
    story.append(bullet(t))

# ══════════════════════════════════════════════
# 6. LIMITATIONS & NEXT STEPS
# ══════════════════════════════════════════════
story.append(Spacer(1, 0.1*inch))
story.append(Paragraph('6. Limitations & Future Work', style_h1))
story.append(hr())

story.append(Paragraph('Current Limitations', style_h2))
for t in [
    'Class imbalance (17% churn) suppresses recall; consider SMOTE oversampling or class_weight="balanced".',
    'Hyperparameters were lightly tuned; a full GridSearchCV or Bayesian optimisation could improve all models.',
    'Synthetic data — real-world features (e.g., billing history, NPS scores) would likely improve predictive power.',
    'Threshold is fixed at 0.5; production deployment should tune the decision threshold to the business cost matrix.',
]:
    story.append(bullet(t))

story.append(Paragraph('Recommended Next Steps', style_h2))
for t in [
    'Apply SMOTE or class_weight="balanced" to Logistic Regression and re-evaluate recall.',
    'Run RandomizedSearchCV on all four models with 50+ configurations.',
    'Add calibration (Platt scaling) to convert raw scores into well-calibrated churn probabilities.',
    'Evaluate business impact: model lift curve and cost-benefit analysis at various score thresholds.',
    'Deploy as a REST API endpoint with SHAP-based per-customer explanations.',
]:
    story.append(bullet(t))

# ══════════════════════════════════════════════
# 7. CONCLUSION
# ══════════════════════════════════════════════
story.append(Spacer(1, 0.1*inch))
story.append(Paragraph('7. Conclusion', style_h1))
story.append(hr())
story.append(Paragraph(
    'This report evaluated four supervised classification algorithms for customer churn prediction. '
    'Logistic Regression emerged as the clear winner with the best ROC-AUC (0.772), F1 (0.383), '
    'and Precision (0.692) on the held-out test set, supported by consistent 5-fold cross-validation '
    'performance. Ensemble methods (Random Forest, Gradient Boosting) suffered from poor recall under '
    'class imbalance, while SVM was too conservative, flagging almost no churners. The Logistic '
    'Regression model provides an interpretable, production-ready baseline that can immediately inform '
    'targeted retention campaigns. With class imbalance correction and threshold tuning, we expect '
    'recall to improve significantly for the next iteration.',
    style_body))

story.append(Spacer(1, 0.2*inch))
story.append(hr(C_BLUE, 1.5))
story.append(Paragraph(
    'Report generated automatically · Customer Churn Classification Pipeline · June 2026',
    style_meta))

doc.build(story)
print(f"PDF saved to: {OUTPUT}")
