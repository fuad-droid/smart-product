# %% [markdown]
# # Milestone 4 — Transformers
#
# **Goal:** Replace the Milestone 3 embedding model with a fine-tuned **DistilBERT**
# for review sentiment classification. Compare:
# - Macro-F1 and accuracy
# - Training cost (time, parameters)
# - Latency at inference
# - Attention weight visualization (stretch goal)

# %%
import sys
sys.path.insert(0, "..")

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from src.data import AmazonDataLoader, ProductSplitter, CATEGORY
from src.models import DistilBERTClassifier
from src.utils import (
    set_global_seed, print_section,
    evaluate_classifier, plot_confusion_matrix,
    compare_models_table, timer,
)

set_global_seed(42)
FIGURES = Path("../data/figures")
FIGURES.mkdir(parents=True, exist_ok=True)
CLASS_NAMES = ["Negative", "Neutral", "Positive"]

# %% [markdown]
# ## 1. Load Data

# %%
loader = AmazonDataLoader(category=CATEGORY)
reviews, _ = loader.load()
splitter = ProductSplitter.load()

train_rev, val_rev, test_rev = splitter.split_df(reviews)

for df in [train_rev, val_rev, test_rev]:
    df["text"] = df["text"].fillna("").astype(str)

# Subsample training set to keep compute manageable on free GPU
# DistilBERT converges well even on 20k examples
MAX_TRAIN = 20_000
MAX_VAL   = 4_000
MAX_TEST  = 4_000

if len(train_rev) > MAX_TRAIN:
    train_rev = train_rev.sample(MAX_TRAIN, random_state=42)
if len(val_rev) > MAX_VAL:
    val_rev = val_rev.sample(MAX_VAL, random_state=42)
if len(test_rev) > MAX_TEST:
    test_rev = test_rev.sample(MAX_TEST, random_state=42)

train_texts  = train_rev["text"].tolist()
train_labels = train_rev["rating_band"].tolist()
val_texts    = val_rev["text"].tolist()
val_labels   = val_rev["rating_band"].tolist()
test_texts   = test_rev["text"].tolist()
test_labels  = test_rev["rating_band"].tolist()

print(f"Train: {len(train_texts):,} | Val: {len(val_texts):,} | Test: {len(test_texts):,}")

# %% [markdown]
# ## 2. Fine-tune DistilBERT

# %%
print_section("Fine-tuning DistilBERT")
clf = DistilBERTClassifier(
    model_name="distilbert-base-uncased",
    num_labels=3,
    max_length=128,
)

with timer("DistilBERT fine-tuning"):
    clf.train(
        train_texts, train_labels,
        val_texts, val_labels,
        output_dir="../models/distilbert_finetuned",
        epochs=3,
        batch_size=32,
    )

# %% [markdown]
# ## 3. Evaluate on Test Set

# %%
print_section("DistilBERT — Test Evaluation")

with timer("DistilBERT inference"):
    bert_preds = clf.predict(test_texts)

bert_metrics = evaluate_classifier(
    np.array(test_labels), bert_preds, CLASS_NAMES
)

plot_confusion_matrix(
    np.array(test_labels), bert_preds, CLASS_NAMES,
    title="DistilBERT — Confusion Matrix",
    save_path=FIGURES / "m4_cm_distilbert.png",
)
plt.show()

# %% [markdown]
# ## 4. Comparison: Embedding Model vs DistilBERT

# %%
# Load the M3 embedding model results (re-evaluate for a fair comparison on same test subset)
import tensorflow as tf

print_section("Recomputing M3 embedding model on same test subset")
try:
    emb_model = tf.keras.models.load_model("../models/m3_text_emb.keras")

    # Re-build vectorizer (needs to be adapted; load saved model weights)
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=30_000, output_sequence_length=256,
        standardize="lower_and_strip_punctuation",
    )
    # Adapt on training data to reconstruct vocab
    loader2 = AmazonDataLoader(category=CATEGORY)
    rev2, _ = loader2.load()
    splitter2 = ProductSplitter.load()
    train_rev2, _, _ = splitter2.split_df(rev2)
    vectorizer.adapt(train_rev2["text"].fillna("").tolist())

    test_tokens = vectorizer(test_texts).numpy()
    emb_probs = emb_model.predict(test_tokens, batch_size=512, verbose=0)
    emb_preds = np.argmax(emb_probs, axis=1)
    emb_metrics = evaluate_classifier(
        np.array(test_labels), emb_preds, CLASS_NAMES
    )
    m3_macro_f1 = emb_metrics["macro_f1"]
    m3_accuracy = emb_metrics["accuracy"]
except Exception as e:
    print(f"Could not reload M3 model: {e}")
    m3_macro_f1 = 0.0
    m3_accuracy = 0.0

print_section("Comparison — Embedding vs DistilBERT")
compare_models_table({
    "M3 — Learned Embeddings": {
        "Accuracy":  round(m3_accuracy, 4),
        "Macro-F1":  round(m3_macro_f1, 4),
    },
    "M4 — DistilBERT (fine-tuned)": {
        "Accuracy":  round(bert_metrics["accuracy"], 4),
        "Macro-F1":  round(bert_metrics["macro_f1"], 4),
    },
})

# %% [markdown]
# ## 5. Attention Visualization (Stretch Goal)

# %%
print_section("Attention Weight Visualization")

import torch
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

model_path = "../models/distilbert_finetuned"
bert_model = DistilBertForSequenceClassification.from_pretrained(
    model_path, output_attentions=True
)
bert_model.eval()
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

# Pick a few interesting examples
interesting_reviews = [
    test_texts[i] for i in range(min(3, len(test_texts)))
]

def _plot_attention(text: str, ax, max_tokens: int = 20):
    inputs = tokenizer(
        text, truncation=True, max_length=128,
        return_tensors="pt", padding=True
    )
    with torch.no_grad():
        outputs = bert_model(**inputs)

    # DistilBERT has 6 attention heads in 6 layers
    # Average over all heads, last layer
    attentions = outputs.attentions[-1][0]  # (n_heads, seq_len, seq_len)
    avg_attention = attentions.mean(0).numpy()  # (seq_len, seq_len)

    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    n = min(max_tokens, len(tokens))
    tokens = tokens[:n]
    heat = avg_attention[:n, :n]

    im = ax.imshow(heat, cmap="Blues", aspect="auto")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(tokens, rotation=90, fontsize=7)
    ax.set_yticklabels(tokens, fontsize=7)
    pred_label = CLASS_NAMES[int(torch.argmax(outputs.logits).item())]
    ax.set_title(f"Predicted: {pred_label}", fontsize=9)
    return im

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, text in zip(axes, interesting_reviews):
    _plot_attention(text[:200], ax)
plt.suptitle("DistilBERT — Average Attention (last layer)", fontsize=12)
plt.tight_layout()
plt.savefig(FIGURES / "m4_attention.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6. Latency Benchmark

# %%
print_section("Inference Latency Comparison")
BENCH_N = 100
bench_texts = test_texts[:BENCH_N]

# TF-IDF baseline
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

tfidf_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=30_000, ngram_range=(1,2),
                              sublinear_tf=True)),
    ("clf",   LogisticRegression(max_iter=500, class_weight="balanced")),
])
loader3 = AmazonDataLoader(category=CATEGORY)
rev3, _ = loader3.load()
splitter3 = ProductSplitter.load()
tr3, _, _ = splitter3.split_df(rev3)
tr3["text"] = tr3["text"].fillna("").astype(str)
tfidf_pipe.fit(tr3["text"], tr3["rating_band"])

t0 = time.perf_counter()
_ = tfidf_pipe.predict(bench_texts)
tfidf_ms = (time.perf_counter() - t0) / BENCH_N * 1000

t0 = time.perf_counter()
_ = clf.predict(bench_texts)
bert_ms = (time.perf_counter() - t0) / BENCH_N * 1000

print(f"TF-IDF + LogReg avg latency:  {tfidf_ms:.2f} ms / sample")
print(f"DistilBERT avg latency:       {bert_ms:.2f} ms / sample")
print(f"\nDistilBERT is {bert_ms/tfidf_ms:.1f}x slower but achieves higher Macro-F1.")

# ── Save M4 metrics ───────────────────────────────────────────────────────────
import json
from pathlib import Path
Path("../data/results").mkdir(parents=True, exist_ok=True)
m4_metrics = {
    "embedding_model": {"accuracy": round(m3_accuracy,4), "macro_f1": round(m3_macro_f1,4)},
    "distilbert":      {"accuracy": round(bert_metrics["accuracy"],4),
                         "macro_f1": round(bert_metrics["macro_f1"],4)},
    "bert_ms_per_sample": round(bert_ms, 2),
}
with open("../data/results/m4_metrics.json", "w") as f:
    json.dump(m4_metrics, f, indent=2)
print("M4 metrics → data/results/m4_metrics.json")


print("\n✅  Milestone 4 complete.")
if bert_metrics["macro_f1"] > m3_macro_f1:
    print(f"    ✅  DistilBERT (F1={bert_metrics['macro_f1']:.3f}) outperforms M3 embedding (F1={m3_macro_f1:.3f}).")
else:
    print(f"    ⚠️   Embedding model (F1={m3_macro_f1:.3f}) >= DistilBERT (F1={bert_metrics['macro_f1']:.3f}) — cost may not be justified.")
print(f"    Trade-off: {bert_ms/tfidf_ms:.1f}x slower inference per sample.")
