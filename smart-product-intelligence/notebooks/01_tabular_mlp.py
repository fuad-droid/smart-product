# %% [markdown]
# # Milestone 1 — Tabular MLP
#
# **Goal:** Predict a product's average rating from tabular metadata.
# 1. Start with a **baseline** (linear regression + logistic regression).
# 2. Build an MLP in Keras and show it beats the baseline.
# 3. Report learning curves and error analysis.
#
# Splits are loaded from disk (created in Milestone 0) — never re-split here.

# %%
import sys
sys.path.insert(0, "..")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

import tensorflow as tf
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data import (
    AmazonDataLoader, ProductSplitter, TabularFeatureBuilder, CATEGORY
)
from src.models import build_tabular_mlp
from src.utils import (
    set_global_seed, print_section,
    evaluate_classifier, evaluate_regressor,
    plot_learning_curves, plot_confusion_matrix,
    compare_models_table, log_metric,
)

set_global_seed(42)
FIGURES = Path("../data/figures")
FIGURES.mkdir(parents=True, exist_ok=True)
print(f"TensorFlow: {tf.__version__}")

# %% [markdown]
# ## 1. Load Data

# %%
loader = AmazonDataLoader(category=CATEGORY)
reviews, meta = loader.load()

# Load frozen splits
splitter = ProductSplitter.load()
train_rev, val_rev, test_rev = splitter.split_df(reviews)

# Build product-level feature table
builder = TabularFeatureBuilder()
features_df = builder.fit_transform(meta, reviews)

# Merge with per-split product IDs to get labels
# Target: average_rating (regression) or rating_band (3-class)
product_labels = (
    reviews.groupby("parent_asin")["rating"]
    .mean()
    .reset_index()
    .rename(columns={"rating": "target_rating"})
)
product_labels["target_band"] = product_labels["target_rating"].apply(
    lambda r: 0 if r <= 2 else (1 if r <= 3 else 2)
)

all_df = features_df.merge(product_labels, on="parent_asin")
print(f"Product-level feature table: {all_df.shape}")
print(all_df.head(3).T)

# %%
# Split into train / val / test product-level tables
train_df = all_df[all_df["parent_asin"].isin(splitter.train_ids)]
val_df   = all_df[all_df["parent_asin"].isin(splitter.val_ids)]
test_df  = all_df[all_df["parent_asin"].isin(splitter.test_ids)]

LEAKY_COLS = {"average_rating", "review_mean_rating", "target_rating",
              "target_band", "rating"}
FEATURE_COLS = [c for c in features_df.columns
                if c != "parent_asin" and c not in LEAKY_COLS]
assert not (set(FEATURE_COLS) & LEAKY_COLS), f"Leaky features found: {set(FEATURE_COLS) & LEAKY_COLS}"
print(f"Features ({len(FEATURE_COLS)}): {FEATURE_COLS}")

X_train = train_df[FEATURE_COLS].fillna(0).values.astype("float32")
X_val   = val_df[FEATURE_COLS].fillna(0).values.astype("float32")
X_test  = test_df[FEATURE_COLS].fillna(0).values.astype("float32")

y_train_reg = train_df["target_rating"].values.astype("float32")
y_val_reg   = val_df["target_rating"].values.astype("float32")
y_test_reg  = test_df["target_rating"].values.astype("float32")

y_train_clf = train_df["target_band"].values.astype("int32")
y_val_clf   = val_df["target_band"].values.astype("int32")
y_test_clf  = test_df["target_band"].values.astype("int32")

# Standardize
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_val_sc   = scaler.transform(X_val)
X_test_sc  = scaler.transform(X_test)

print(f"Feature matrix → train: {X_train.shape} | val: {X_val.shape} | test: {X_test.shape}")
print(f"Features used : {FEATURE_COLS}")

# %% [markdown]
# ## 2. Baselines

# %%
print_section("Baseline — Linear Regression (target: mean rating)")
lr_reg = LinearRegression()
lr_reg.fit(X_train_sc, y_train_reg)
lr_reg_pred = lr_reg.predict(X_test_sc)
baseline_reg = evaluate_regressor(y_test_reg, lr_reg_pred)

# %%
print_section("Baseline — Logistic Regression (target: rating band)")
lr_clf = LogisticRegression(max_iter=500, random_state=42, class_weight="balanced")
lr_clf.fit(X_train_sc, y_train_clf)
lr_clf_pred = lr_clf.predict(X_test_sc)
CLASS_NAMES = ["Negative", "Neutral", "Positive"]
baseline_clf = evaluate_classifier(y_test_clf, lr_clf_pred, CLASS_NAMES)

fig_cm_baseline = plot_confusion_matrix(
    y_test_clf, lr_clf_pred, CLASS_NAMES,
    title="Baseline — Logistic Regression",
    save_path=FIGURES / "m1_cm_baseline.png",
)
plt.show()

# %% [markdown]
# ## 3. Tabular MLP — Regression

# %%
print_section("MLP — Regression")
mlp_reg = build_tabular_mlp(
    input_dim=X_train_sc.shape[1],
    num_classes=None,          # regression
    hidden_units=(128, 64, 32),
    dropout_rate=0.3,
)
mlp_reg.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        patience=10, restore_best_weights=True, monitor="val_mae"
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        patience=5, factor=0.5, min_lr=1e-5, monitor="val_loss"
    ),
]

hist_reg = mlp_reg.fit(
    X_train_sc, y_train_reg,
    validation_data=(X_val_sc, y_val_reg),
    epochs=100,
    batch_size=256,
    callbacks=callbacks,
    verbose=1,
)

fig, _ = plot_learning_curves(hist_reg, metrics=["loss", "mae"],
                               title="MLP Regression Learning Curves",
                               save_path=FIGURES / "m1_lc_reg.png")
plt.show()

# %%
print_section("MLP Regression — Test Evaluation")
mlp_reg_pred = mlp_reg.predict(X_test_sc).flatten()
mlp_reg_metrics = evaluate_regressor(y_test_reg, mlp_reg_pred)

# Residual plot
fig, ax = plt.subplots(figsize=(7, 4))
residuals = y_test_reg - mlp_reg_pred
ax.scatter(mlp_reg_pred, residuals, alpha=0.3, s=8, color="#3498db")
ax.axhline(0, color="red", linewidth=1.5, linestyle="--")
ax.set_xlabel("Predicted Rating")
ax.set_ylabel("Residual (True − Predicted)")
ax.set_title("MLP Regression — Residuals")
plt.tight_layout()
plt.savefig(FIGURES / "m1_residuals.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Tabular MLP — Classification

# %%
print_section("MLP — Classification (3 bands)")
mlp_clf = build_tabular_mlp(
    input_dim=X_train_sc.shape[1],
    num_classes=3,
    hidden_units=(256, 128, 64),
    dropout_rate=0.35,
)
mlp_clf.summary()

class_weights = {
    0: len(y_train_clf) / (3 * (y_train_clf == 0).sum()),
    1: len(y_train_clf) / (3 * (y_train_clf == 1).sum()),
    2: len(y_train_clf) / (3 * (y_train_clf == 2).sum()),
}
print(f"Class weights (to handle imbalance): {class_weights}")

hist_clf = mlp_clf.fit(
    X_train_sc, y_train_clf,
    validation_data=(X_val_sc, y_val_clf),
    epochs=100,
    batch_size=256,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1,
)

fig, _ = plot_learning_curves(hist_clf, metrics=["loss", "accuracy"],
                               title="MLP Classification Learning Curves",
                               save_path=FIGURES / "m1_lc_clf.png")
plt.show()

# %%
print_section("MLP Classification — Test Evaluation")
mlp_clf_probs = mlp_clf.predict(X_test_sc)
mlp_clf_pred  = np.argmax(mlp_clf_probs, axis=1)
mlp_clf_metrics = evaluate_classifier(y_test_clf, mlp_clf_pred, CLASS_NAMES)

fig_cm_mlp = plot_confusion_matrix(
    y_test_clf, mlp_clf_pred, CLASS_NAMES,
    title="MLP Classifier — Confusion Matrix",
    save_path=FIGURES / "m1_cm_mlp.png",
)
plt.show()

# %% [markdown]
# ## 5. Model Comparison

# %%
print_section("Comparison — Regression")
reg_comparison = {
    "Linear Regression (baseline)": {
        "RMSE": round(baseline_reg["rmse"], 4),
        "MAE":  round(baseline_reg["mae"],  4),
        "R²":   round(baseline_reg["r2"],   4),
    },
    "MLP": {
        "RMSE": round(mlp_reg_metrics["rmse"], 4),
        "MAE":  round(mlp_reg_metrics["mae"],  4),
        "R²":   round(mlp_reg_metrics["r2"],   4),
    },
}
compare_models_table(reg_comparison)

print_section("Comparison — Classification")
clf_comparison = {
    "Logistic Regression (baseline)": {
        "Accuracy":  round(baseline_clf["accuracy"],  4),
        "Macro-F1":  round(baseline_clf["macro_f1"],  4),
    },
    "MLP": {
        "Accuracy":  round(mlp_clf_metrics["accuracy"],  4),
        "Macro-F1":  round(mlp_clf_metrics["macro_f1"],  4),
    },
}
compare_models_table(clf_comparison)

# %% [markdown]
# ## 6. Error Analysis

# %%
print_section("Error Analysis — Where does the MLP struggle?")

err_df = val_df[FEATURE_COLS + ["target_band"]].fillna(0).copy()
val_pred = np.argmax(mlp_clf.predict(scaler.transform(err_df[FEATURE_COLS].values.astype("float32"))), axis=1)
err_df["pred_band"] = val_pred
err_df["correct"] = err_df["pred_band"] == err_df["target_band"]

print("Error rate by true band:")
print(err_df.groupby("target_band")["correct"].apply(lambda x: 1 - x.mean()).round(3))

print("\nCommon mis-classifications:")
print(
    err_df[~err_df["correct"]]
    .groupby(["target_band", "pred_band"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
    .head(10)
)

# %%

# ── Save metrics to data/results/ ────────────────────────────────────────────
import json, joblib
from pathlib import Path
Path("../data/results").mkdir(parents=True, exist_ok=True)
Path("../models").mkdir(parents=True, exist_ok=True)

m1_metrics = {
    "baseline_regression": {k: round(float(v),4) for k,v in baseline_reg.items() if k != "report"},
    "mlp_regression":      {k: round(float(v),4) for k,v in mlp_reg_metrics.items() if k != "report"},
    "baseline_clf":        {k: round(float(v),4) for k,v in baseline_clf.items() if k != "report"},
    "mlp_clf":             {k: round(float(v),4) for k,v in mlp_clf_metrics.items() if k != "report"},
    "feature_cols":        FEATURE_COLS,
    "leaky_cols_excluded": list(LEAKY_COLS),
}
with open("../data/results/m1_metrics.json", "w") as f:
    json.dump(m1_metrics, f, indent=2)
joblib.dump(scaler, "../models/m1_scaler.joblib")
print("Metrics → data/results/m1_metrics.json")
print("Scaler  → models/m1_scaler.joblib")

# Save models
mlp_clf.save("../models/m1_mlp_clf.keras")
mlp_reg.save("../models/m1_mlp_reg.keras")
print("\n✅  Milestone 1 complete.")
if mlp_clf_metrics["macro_f1"] > baseline_clf["macro_f1"]:
    print("    ✅  MLP outperforms logistic regression on Macro-F1.")
else:
    print("    ⚠️   MLP did NOT outperform logistic regression on Macro-F1 — review hyperparameters.")
print("    Models saved to models/")
