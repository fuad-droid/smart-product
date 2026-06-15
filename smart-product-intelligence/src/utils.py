"""
src/utils.py
============
Metrics, visualization, and shared utilities for Smart Product Intelligence.

All plotting functions return (fig, axes) so callers can save or display them.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend; switch to 'TkAgg' locally
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent

# ── global style ─────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams["figure.dpi"] = 120


# ────────────────────────────────────────────────────────────────────────────
# 1.  Evaluation metrics
# ────────────────────────────────────────────────────────────────────────────

def evaluate_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Returns accuracy, macro-F1, per-class precision/recall/F1.
    Always report macro-F1 because Amazon reviews are 5-star heavy.
    """
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        classification_report,
    )

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    report = classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0, output_dict=True
    )

    print(f"Accuracy:  {acc:.4f}")
    print(f"Macro-F1:  {macro_f1:.4f}")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    return {"accuracy": acc, "macro_f1": macro_f1, "report": report}


def evaluate_regressor(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    print(f"RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f}")
    return {"rmse": rmse, "mae": mae, "r2": r2}


# ────────────────────────────────────────────────────────────────────────────
# 2.  Learning curve plot
# ────────────────────────────────────────────────────────────────────────────

def plot_learning_curves(
    history,
    metrics: Optional[List[str]] = None,
    title: str = "Learning Curves",
    save_path: Optional[Path] = None,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Plots train / val loss and any additional metrics from a Keras History object.
    """
    hist = history.history
    if metrics is None:
        metrics = [k for k in hist.keys() if not k.startswith("val_")]

    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        ax.plot(hist[metric], label="Train", linewidth=2)
        val_key = f"val_{metric}"
        if val_key in hist:
            ax.plot(hist[val_key], label="Val", linewidth=2, linestyle="--")
        ax.set_title(metric.upper())
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
        print(f"Plot saved → {save_path}")

    return fig, np.array(axes)


# ────────────────────────────────────────────────────────────────────────────
# 3.  Confusion matrix
# ────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    title: str = "Confusion Matrix",
    normalize: bool = True,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fmt = ".2f"
    else:
        fmt = "d"

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


# ────────────────────────────────────────────────────────────────────────────
# 4.  EDA plots
# ────────────────────────────────────────────────────────────────────────────

def plot_rating_distribution(
    df: pd.DataFrame,
    rating_col: str = "rating",
    title: str = "Rating Distribution",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    counts = df[rating_col].value_counts().sort_index()
    axes[0].bar(counts.index, counts.values, color=sns.color_palette("muted", len(counts)))
    axes[0].set_xlabel("Rating")
    axes[0].set_ylabel("Count")
    axes[0].set_title(f"{title} (counts)")

    pcts = counts / counts.sum() * 100
    axes[1].pie(
        pcts.values,
        labels=[f"⭐{i}" for i in pcts.index],
        autopct="%1.1f%%",
        colors=sns.color_palette("muted", len(pcts)),
        startangle=90,
    )
    axes[1].set_title(f"{title} (%)")

    plt.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_price_distribution(
    df: pd.DataFrame,
    price_col: str = "price",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    data = df[price_col].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(data, bins=50, color=sns.color_palette("muted")[0], edgecolor="white")
    axes[0].set_xlabel("Price ($)")
    axes[0].set_title("Price Distribution")

    axes[1].hist(np.log1p(data), bins=50, color=sns.color_palette("muted")[1], edgecolor="white")
    axes[1].set_xlabel("log(1 + Price)")
    axes[1].set_title("log-Price Distribution")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_review_length_distribution(
    df: pd.DataFrame,
    length_col: str = "review_length",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    data = df[length_col].dropna().clip(upper=2000)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(data, bins=60, color=sns.color_palette("muted")[2], edgecolor="white")
    ax.set_xlabel("Review length (characters)")
    ax.set_ylabel("Count")
    ax.set_title("Review Length Distribution")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


# ────────────────────────────────────────────────────────────────────────────
# 5.  Embedding visualization
# ────────────────────────────────────────────────────────────────────────────

def plot_umap_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    label_names: Optional[List[str]] = None,
    title: str = "Embedding Space (UMAP)",
    sample_size: int = 5000,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Reduces high-dim embeddings to 2D with UMAP and scatter-plots them."""
    from umap import UMAP

    if len(embeddings) > sample_size:
        idx = np.random.choice(len(embeddings), sample_size, replace=False)
        embeddings = embeddings[idx]
        labels = labels[idx]

    print("Running UMAP …")
    reducer = UMAP(n_components=2, random_state=42, verbose=False)
    coords = reducer.fit_transform(embeddings)

    unique_labels = np.unique(labels)
    palette = sns.color_palette("tab10", len(unique_labels))
    color_map = {lbl: palette[i] for i, lbl in enumerate(unique_labels)}

    fig, ax = plt.subplots(figsize=(9, 7))
    for lbl in unique_labels:
        mask = labels == lbl
        name = label_names[lbl] if label_names else str(lbl)
        ax.scatter(coords[mask, 0], coords[mask, 1], c=[color_map[lbl]],
                   label=name, alpha=0.5, s=10)

    ax.legend(markerscale=3, bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


# ────────────────────────────────────────────────────────────────────────────
# 6.  General helpers
# ────────────────────────────────────────────────────────────────────────────

def set_global_seed(seed: int = 42) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def timer(label: str = ""):
    """Context manager that prints elapsed time."""
    class _T:
        def __enter__(self):
            self.t0 = time.time()
            return self
        def __exit__(self, *_):
            print(f"{label} — {time.time() - self.t0:.1f}s")
    return _T()


def missing_data_report(df: pd.DataFrame) -> pd.DataFrame:
    total = len(df)
    report = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().sum() / total * 100).round(2),
        "dtype": df.dtypes,
    }).sort_values("missing_pct", ascending=False)
    return report[report["missing_count"] > 0]


def log_metric(name: str, value: float, step: Optional[int] = None) -> None:
    """Optional MLflow logging; silently skips if mlflow is not configured."""
    try:
        import mlflow
        if mlflow.active_run():
            mlflow.log_metric(name, value, step=step)
    except Exception:
        pass


def print_section(title: str, width: int = 60) -> None:
    bar = "─" * width
    print(f"\n{bar}\n  {title}\n{bar}")


def compare_models_table(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """
    Pretty-prints a comparison table of model metrics.

    results = {
        "Logistic Regression": {"accuracy": 0.72, "macro_f1": 0.65},
        "MLP":                 {"accuracy": 0.80, "macro_f1": 0.74},
    }
    """
    df = pd.DataFrame(results).T
    df = df.round(4)
    print(df.to_string())
    return df
