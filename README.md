# Heart Disease Prediction

Predict whether a patient has heart disease from 13 clinical measurements, using the
[UCI Cleveland Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease).
The project idea comes from the "Heart Disease Prediction" project listed in GeeksforGeeks'
[Data Science Projects](https://www.geeksforgeeks.org/data-science/top-data-science-projects/),
[Deep Learning Projects](https://www.geeksforgeeks.org/deep-learning/deep-learning-projects-with-source-code/) and
[Machine Learning with R](https://www.geeksforgeeks.org/machine-learning/machine-learning-with-r/) pages.

## Run

```bash
pip install -r requirements.txt
python heart_disease.py   # classical models + sklearn MLP
python deep_ensemble.py   # PyTorch deep ensemble with uncertainty-based referral
```

Each script prints a metrics table and writes its outputs to `results/`.

## Method

- **Data:** 303 patients; 6 rows with a missing `ca` or `thal` value are dropped, leaving 297.
  The target `num` (0–4) is turned into a binary label: 0 = no disease, 1–4 = disease (46% positive).
- **Features:** numeric columns are standardised; the unordered codes `cp`, `restecg`, `slope`
  and `thal` are one-hot encoded. Preprocessing sits inside each model pipeline, so
  cross-validation never sees test-fold statistics.
- **Split:** stratified 80/20 train/test split (`random_state=42`).
- **Models:** logistic regression, random forest (300 trees), and a small neural network
  (MLP with 16 and 8 hidden units, L2 penalty `alpha=1.0`).
- **Selection:** models are compared by 5-fold cross-validated ROC AUC on the training set.
  The test set is used once, for the final numbers below.

## Results

| Model | CV AUC (mean ± sd) | Test accuracy | Test precision | Test recall | Test F1 | Test AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.890 ± 0.069 | 0.850 | 0.852 | 0.821 | 0.836 | 0.951 |
| Random Forest | 0.893 ± 0.057 | 0.833 | 0.846 | 0.786 | 0.815 | 0.930 |
| Neural Network (MLP) | 0.846 ± 0.078 | 0.800 | 0.808 | 0.750 | 0.778 | 0.924 |

Random forest and logistic regression are tied within noise on cross-validation
(the gap of 0.003 is far smaller than the fold-to-fold spread). With only 297 patients,
the simple, interpretable logistic regression does as well as the more flexible models,
and the neural network gains nothing here.

![ROC curves](results/roc_curves.png)

![Confusion matrices](results/confusion_matrices.png)

The logistic-regression coefficients (on standardised inputs) show which features push
risk up or down. Asymptomatic chest pain (`cp = 4`), more major vessels coloured by
fluoroscopy (`ca`), a reversible thallium defect (`thal = 7`) and male sex raise the
predicted risk most.

![Logistic regression coefficients](results/lr_coefficients.png)

## Deep learning: uncertainty-aware ensemble

`deep_ensemble.py` adds a deep model built for clinical use. A screening model shouldn't
only say "disease" or "no disease"; it should also say when it's unsure, so those
patients can go to a cardiologist instead of being decided by the model.

**Architecture.** A PyTorch tabular network. The 9 numeric features are standardised; each
categorical code (`cp`, `restecg`, `slope`, `thal`) gets its own learned 3-dimensional
embedding instead of one-hot columns. Everything is concatenated and passed through
32 → 16 hidden units (ReLU, dropout 0.3) to one logit. Training uses AdamW
(lr 3e-3, weight decay 1e-2), binary cross-entropy, and early stopping on a 20% validation
split (patience 30).

**Deep ensemble.** Five networks, each with a different seed and a different validation split
([Lakshminarayanan et al., 2017](https://arxiv.org/abs/1612.01474)). The ensemble's mean
probability is the prediction, and its predictive entropy is the uncertainty.

**Referral rule.** Rank patients by uncertainty and refer the top *k*% to a cardiologist;
the model decides only the rest. Referral and calibration are measured on out-of-fold
predictions for all 237 training patients (5-fold CV), which is far less noisy than the
60-patient test set.

| Model | CV AUC | Test accuracy | Test recall | Test AUC | Test Brier | Out-of-fold Brier |
|---|---|---|---|---|---|---|
| Deep Ensemble (5 nets) | 0.898 ± 0.068 | 0.883 | 0.857 | 0.941 | 0.103 | 0.132 |
| Single Deep Net | 0.890 ± 0.058 | 0.867 | 0.857 | 0.953 | 0.093 | 0.138 |
| Logistic Regression | 0.890 ± 0.069 | 0.850 | 0.821 | 0.951 | 0.092 | 0.136 |
| sklearn MLP (one-hot) | 0.846 ± 0.078 | 0.800 | 0.750 | 0.924 | 0.113 | 0.188 |

Brier score = mean squared error of the predicted probability (lower is better).

| Patients referred | 0% | 10% | 20% | 30% | 40% | 50% |
|---|---|---|---|---|---|---|
| Deep Ensemble accuracy on the rest | 82.7% | 85.0% | 86.3% | 89.2% | 92.3% | 94.1% |
| Logistic Regression accuracy on the rest | 81.4% | 84.5% | 86.8% | 88.0% | 90.1% | 91.6% |

![Referral curve](results/referral_curve.png)

![Calibration](results/calibration.png)

**What this shows**

- Embeddings plus early stopping fix the sklearn MLP: out-of-fold Brier drops from 0.188 to 0.138,
  and CV AUC rises from 0.846 to 0.890.
- Ensembling five nets gives the best CV AUC, test accuracy and out-of-fold Brier, and its
  uncertainty is the most useful for referral once 30% or more of patients are referred.
- The gains over logistic regression are small (about 0.01 AUC, 0.004 Brier) and well
  inside the fold-to-fold spread. On 297 patients, deep learning matches a well-specified
  linear model rather than clearly beating it.

## Roadmap

Further improvements, not yet built:

1. **Clinical decision threshold:** choose the cutoff on training data to hit a target
   sensitivity (for example 90%) for screening, instead of using 0.5.
2. **External validation:** train on Cleveland and test on the other three UCI sites
   (Hungary, Switzerland, VA Long Beach) to check whether the model transfers to other hospitals.
3. **Patient-level explanations:** SHAP values for each prediction, so a clinician can see
   why a given patient was flagged.

## Limitations

- The test set has only 60 patients, so each misclassification moves accuracy by about 1.7 points.
- The data come from one clinic in 1988; results may not transfer to other populations.
- Referring 30–40% of patients is too many for most real clinics; the useful range depends on specialist capacity.
- This is a learning project, not a medical tool.

## Dataset columns

| Column | Meaning |
|---|---|
| age | Age in years |
| sex | 1 = male, 0 = female |
| cp | Chest pain type (1 typical angina, 2 atypical angina, 3 non-anginal, 4 asymptomatic) |
| trestbps | Resting blood pressure (mm Hg) |
| chol | Serum cholesterol (mg/dl) |
| fbs | Fasting blood sugar > 120 mg/dl |
| restecg | Resting ECG result (0 normal, 1 ST-T abnormality, 2 left ventricular hypertrophy) |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina |
| oldpeak | ST depression induced by exercise relative to rest |
| slope | Slope of peak exercise ST segment (1 up, 2 flat, 3 down) |
| ca | Number of major vessels (0–3) coloured by fluoroscopy |
| thal | Thallium test (3 normal, 6 fixed defect, 7 reversible defect) |
| num | Diagnosis (0 = no disease, 1–4 = disease) |

Dataset: Janosi, Steinbrunn, Pfisterer and Detrano (1989), UCI Machine Learning Repository, CC BY 4.0.
