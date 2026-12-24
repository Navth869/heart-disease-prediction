"""Uncertainty-aware deep learning for heart disease prediction.

A deep ensemble (Lakshminarayanan et al., 2017) of PyTorch tabular networks with
learned embeddings for the categorical clinical codes. The ensemble's predictive
entropy is used to refer the least certain patients to a cardiologist, and we
measure how accuracy on the remaining patients improves as more are referred.

Uses the same train/test split as heart_disease.py so the numbers are comparable.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from torch import nn

from heart_disease import CATEGORICAL, NUMERIC, OUT, SEED, load_data, make_models

# Codes from the UCI documentation; each is mapped to an embedding index.
CODES = {"cp": [1, 2, 3, 4], "restecg": [0, 1, 2], "slope": [1, 2, 3], "thal": [3, 6, 7]}
N_MEMBERS = 5
torch.set_num_threads(1)  # reproducible results on CPU


class TabularNet(nn.Module):
    """Numeric features + one learned embedding per categorical code -> MLP -> logit."""

    def __init__(self, n_numeric, emb_dim=3, dropout=0.3):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(len(CODES[c]), emb_dim) for c in CATEGORICAL)
        self.mlp = nn.Sequential(
            nn.Linear(n_numeric + emb_dim * len(CATEGORICAL), 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 16), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(16, 1),
        )

    def forward(self, x_num, x_cat):
        parts = [x_num] + [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        return self.mlp(torch.cat(parts, dim=1)).squeeze(1)


def to_tensors(X, mean, std):
    safe_std = std.where(std > 0, 1.0).fillna(1.0)
    x_num = torch.tensor(((X[NUMERIC] - mean) / safe_std).values, dtype=torch.float32)
    cat_cols = []
    for c in CATEGORICAL:
        mapped = X[c].map({v: i for i, v in enumerate(CODES[c])})
        if mapped.isna().any():
            bad = X.loc[mapped.isna(), c].tolist()
            raise ValueError(f"Invalid or missing categorical code(s) in {c!r}: {bad}")
        cat_cols.append(mapped.to_numpy(dtype=np.int64))
    x_cat = torch.tensor(np.column_stack(cat_cols), dtype=torch.long)
    return x_num, x_cat


def train_member(X, y, seed, max_epochs=500, patience=30):
    """Train one network; hold out 20% of X for early stopping."""
    torch.manual_seed(seed)
    X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    mean, std = X_fit[NUMERIC].mean(), X_fit[NUMERIC].std()
    fit, val = to_tensors(X_fit, mean, std), to_tensors(X_val, mean, std)
    y_fit_t = torch.tensor(y_fit.values, dtype=torch.float32)
    y_val_t = torch.tensor(y_val.values, dtype=torch.float32)

    net = TabularNet(len(NUMERIC))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    best_loss = float("inf")
    best_state = {k: v.clone() for k, v in net.state_dict().items()}
    bad_epochs = 0
    for _ in range(max_epochs):
        net.train()
        opt.zero_grad()
        loss_fn(net(*fit), y_fit_t).backward()  # full batch: the data set is tiny
        opt.step()
        net.eval()
        with torch.no_grad():
            val_loss = loss_fn(net(*val), y_val_t).item()
        if np.isfinite(val_loss) and val_loss < best_loss:
            best_loss, best_state, bad_epochs = val_loss, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    net.load_state_dict(best_state)
    return net, mean, std


def train_ensemble(X, y):
    return [train_member(X, y, seed=SEED + m) for m in range(N_MEMBERS)]


def predict_members(ensemble, X):
    """Return an (n_members, n_patients) array of predicted probabilities."""
    probs = []
    for net, mean, std in ensemble:
        net.eval()
        with torch.no_grad():
            probs.append(torch.sigmoid(net(*to_tensors(X, mean, std))).numpy())
    return np.stack(probs)


def entropy(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def referral_curve(y_true, prob, fractions):
    """Accuracy on the patients kept after referring the most uncertain fraction."""
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(prob, dtype=float)
    if len(y_arr) != len(p_arr) or len(y_arr) == 0:
        raise ValueError("y_true and prob must be non-empty and the same length")
    order = np.argsort(entropy(p_arr), kind="mergesort")  # most certain first
    y_sorted = y_arr[order]
    pred_sorted = (p_arr[order] >= 0.5).astype(int)
    out = []
    for f in fractions:
        if not 0.0 <= f <= 1.0:
            raise ValueError(f"referral fraction must be in [0, 1], got {f}")
        keep = len(y_sorted) - int(round(f * len(y_sorted)))
        out.append(float("nan") if keep <= 0 else accuracy_score(y_sorted[:keep], pred_sorted[:keep]))
    return out


def metrics(name, y_true, prob, cv_auc):
    pred = (prob >= 0.5).astype(int)
    return {"model": name, "cv_auc_mean": np.mean(cv_auc), "cv_auc_std": np.std(cv_auc),
            "test_accuracy": accuracy_score(y_true, pred),
            "test_precision": precision_score(y_true, pred), "test_recall": recall_score(y_true, pred),
            "test_f1": f1_score(y_true, pred), "test_auc": roc_auc_score(y_true, prob),
            "test_brier": brier_score_loss(y_true, prob)}


def main():
    OUT.mkdir(exist_ok=True)
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # 5-fold cross-validation on the training set. Out-of-fold (OOF) predictions give
    # every one of the 237 training patients an honest prediction, which makes the
    # referral and calibration analysis far less noisy than the 60-patient test set.
    models, preprocess = make_models()
    baselines = {name: make_pipeline(clone(preprocess), models[name])
                 for name in ["Logistic Regression", "Neural Network (MLP)"]}
    names = ["Deep Ensemble (5 nets)", "Single Deep Net", *baselines]
    oof = {name: np.zeros(len(y_train)) for name in names}
    cv_auc = {name: [] for name in names}
    for tr, va in cv.split(X_train, y_train):
        members = predict_members(train_ensemble(X_train.iloc[tr], y_train.iloc[tr]), X_train.iloc[va])
        fold = {"Deep Ensemble (5 nets)": members.mean(0), "Single Deep Net": members[0]}
        for name, pipe in baselines.items():
            fold[name] = clone(pipe).fit(X_train.iloc[tr], y_train.iloc[tr]).predict_proba(X_train.iloc[va])[:, 1]
        for name in names:
            oof[name][va] = fold[name]
            cv_auc[name].append(roc_auc_score(y_train.iloc[va], fold[name]))

    # Final fit on the full training set, evaluated once on the test set.
    members = predict_members(train_ensemble(X_train, y_train), X_test)
    test_prob = {"Deep Ensemble (5 nets)": members.mean(0), "Single Deep Net": members[0]}
    for name, pipe in baselines.items():
        test_prob[name] = pipe.fit(X_train, y_train).predict_proba(X_test)[:, 1]
    rows = [metrics(name, y_test, test_prob[name], cv_auc[name]) for name in names]
    for row in rows:
        row["oof_brier"] = brier_score_loss(y_train, oof[row["model"]])

    results = pd.DataFrame(rows).round(3)
    results.to_csv(OUT / "deep_ensemble_metrics.csv", index=False)
    print(results.to_string(index=False))

    # Referral: send the most uncertain patients to a cardiologist.
    fractions = np.linspace(0, 0.5, 11)
    curves = pd.DataFrame({"referred_fraction": fractions})
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name in ["Deep Ensemble (5 nets)", "Single Deep Net", "Logistic Regression"]:
        curves[name] = referral_curve(y_train, oof[name], fractions)
        ax.plot(100 * fractions, 100 * curves[name], marker="o", label=name)
    curves.round(3).to_csv(OUT / "referral_curve.csv", index=False)
    print("\nAccuracy on retained patients vs share referred:\n", curves.round(3).to_string(index=False))
    ax.set_xlabel("Patients referred to cardiologist (%)")
    ax.set_ylabel("Accuracy on remaining patients (%)")
    ax.set_title("Uncertainty-based referral (out-of-fold, n = 237)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "referral_curve.png", dpi=150)

    # Calibration: does a predicted 70% risk mean about 70% of such patients are ill?
    fig, ax = plt.subplots(figsize=(6, 5))
    for name in ["Deep Ensemble (5 nets)", "Single Deep Net", "Logistic Regression"]:
        CalibrationDisplay.from_predictions(y_train, oof[name], n_bins=8, name=name, ax=ax)
    ax.set_title("Calibration (out-of-fold, n = 237)")
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png", dpi=150)


if __name__ == "__main__":
    main()
