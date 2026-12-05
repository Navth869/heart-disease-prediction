"""Heart disease prediction on the UCI Cleveland dataset.

Compares logistic regression, a random forest and a small neural network (MLP).
Models are compared by 5-fold cross-validated ROC AUC on the training set;
the held-out test set is used only once, for the final report.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA = Path(__file__).parent / "data" / "processed.cleveland.data"
OUT = Path(__file__).parent / "results"

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
CATEGORICAL = ["cp", "restecg", "slope", "thal"]  # unordered codes -> one-hot
NUMERIC = [c for c in COLUMNS[:-1] if c not in CATEGORICAL]


def load_data():
    df = pd.read_csv(DATA, header=None, names=COLUMNS, na_values="?")
    df = df.dropna()  # 6 of 303 rows have a missing 'ca' or 'thal'
    X = df.drop(columns="num")
    y = (df["num"] > 0).astype(int)  # 0 = no disease, 1-4 = disease present
    return X, y


def make_models():
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(16, 8), alpha=1.0,
                                              max_iter=2000, random_state=SEED),
    }, preprocess


def main():
    OUT.mkdir(exist_ok=True)
    X, y = load_data()
    print(f"{len(X)} patients, {y.mean():.1%} with heart disease")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    models, preprocess = make_models()
    rows, fitted = [], {}
    for name, clf in models.items():
        pipe = make_pipeline(clone(preprocess), clf)
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        rows.append({
            "model": name,
            "cv_auc_mean": cv_auc.mean(),
            "cv_auc_std": cv_auc.std(),
            "test_accuracy": accuracy_score(y_test, pred),
            "test_precision": precision_score(y_test, pred),
            "test_recall": recall_score(y_test, pred),
            "test_f1": f1_score(y_test, pred),
            "test_auc": roc_auc_score(y_test, prob),
        })

    results = pd.DataFrame(rows).round(3)
    results.to_csv(OUT / "metrics.csv", index=False)
    print(results.to_string(index=False))
    best = results.loc[results["cv_auc_mean"].idxmax(), "model"]
    print(f"\nBest model by cross-validated AUC: {best}")

    # ROC curves on the test set
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, pipe in fitted.items():
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC curves (test set)")
    fig.tight_layout()
    fig.savefig(OUT / "roc_curves.png", dpi=150)

    # Confusion matrices on the test set
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (name, pipe) in zip(axes, fitted.items()):
        ConfusionMatrixDisplay.from_estimator(
            pipe, X_test, y_test, display_labels=["No disease", "Disease"],
            colorbar=False, ax=ax)
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrices.png", dpi=150)

    # Which features drive the logistic regression? (coefficients on scaled inputs)
    lr = fitted["Logistic Regression"]
    names = lr[0].get_feature_names_out()
    coefs = pd.Series(lr[-1].coef_[0], index=names).sort_values()
    fig, ax = plt.subplots(figsize=(7, 7))
    coefs.plot.barh(ax=ax, color=["tab:blue" if c < 0 else "tab:red" for c in coefs])
    ax.set_title("Logistic regression coefficients\n(red = raises risk, blue = lowers risk)")
    fig.tight_layout()
    fig.savefig(OUT / "lr_coefficients.png", dpi=150)


if __name__ == "__main__":
    main()
