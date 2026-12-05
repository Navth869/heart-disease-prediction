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
python heart_disease.py
```

The script prints a metrics table and writes everything to `results/`.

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

## Limitations

- The test set has only 60 patients, so each misclassification moves accuracy by about 1.7 points.
- The data come from one clinic in 1988; results may not transfer to other populations.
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
