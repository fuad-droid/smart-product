# %% [markdown]
# # Milestone 3 — Text Vectorization & Embeddings
#
# **Goal:**
# (a) Predict review sentiment using:
#     1. **TF-IDF + Logistic Regression** (baseline)
#     2. **Learned embedding model** in Keras
# (b) Build an embedding-based **semantic product search** using cosine similarity.
#
# Stretch: Visualize embedding space with UMAP.

# %%
import sys
sys.path.insert(0, "..")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from src.data import AmazonDataLoader, ProductSplitter, CATEGORY
from src.models import build_text_embedding_model, SemanticSearchIndex
from src.utils import (
    set_global_seed, print_section,
    evaluate_classifier, plot_learning_curves,
    plot_confusion_matrix, compare_models_table,
    plot_umap_embeddings,
)

set_global_seed(42)
FIGURES = Path("../data/figures")
FIGURES.mkdir(parents=True, exist_ok=True)
CLASS_NAMES = ["Negative", "Neutral", "Positive"]
MAX_VOCAB  = 30_000
MAX_SEQ    = 256

# %% [markdown]
# ## 1. Load Data

# %%
loader = AmazonDataLoader(category=CATEGORY)
reviews, meta = loader.load()
splitter = ProductSplitter.load()

train_rev, val_rev, test_rev = splitter.split_df(reviews)

# Use review text + rating band
for split in [train_rev, val_rev, test_rev]:
    split["text"] = split["text"].fillna("").astype(str)

print(f"Train: {len(train_rev):,} | Val: {len(val_rev):,} | Test: {len(test_rev):,}")
print(f"Example review:\n{train_rev['text'].iloc[0][:300]}")

# %% [markdown]
# ## 2. TF-IDF + Logistic Regression (Baseline)

# %%
print_section("Baseline — TF-IDF + Logistic Regression")

tfidf_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=MAX_VOCAB,
        ngram_range=(1, 2),
        min_df=3,
        sublinear_tf=True,
        strip_accents="unicode",
    )),
    ("clf", LogisticRegression(
        max_iter=500,
        C=1.0,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )),
])

tfidf_pipe.fit(train_rev["text"], train_rev["rating_band"])
tfidf_pred = tfidf_pipe.predict(test_rev["text"])
baseline_metrics = evaluate_classifier(
    test_rev["rating_band"].values, tfidf_pred, CLASS_NAMES
)

plot_confusion_matrix(
    test_rev["rating_band"].values, tfidf_pred, CLASS_NAMES,
    title="TF-IDF Baseline — Confusion Matrix",
    save_path=FIGURES / "m3_cm_tfidf.png",
)
plt.show()

# Top TF-IDF tokens per class
print("\nTop predictive tokens per class:")
lr_model = tfidf_pipe.named_steps["clf"]
vocab = tfidf_pipe.named_steps["tfidf"].get_feature_names_out()
for i, name in enumerate(CLASS_NAMES):
    top_idx = np.argsort(lr_model.coef_[i])[-10:]
    top_words = vocab[top_idx]
    print(f"  {name}: {list(top_words)}")

# %% [markdown]
# ## 3. Learned Embedding Model (Keras)

# %%
print_section("Learned Embedding Classifier")

# Tokenise with Keras TextVectorization layer
vectorizer = tf.keras.layers.TextVectorization(
    max_tokens=MAX_VOCAB,
    output_sequence_length=MAX_SEQ,
    standardize="lower_and_strip_punctuation",
)
vectorizer.adapt(train_rev["text"].tolist())

def _to_dataset(df, batch_size=512, shuffle=False):
    texts  = df["text"].tolist()
    labels = df["rating_band"].tolist()
    ds = tf.data.Dataset.from_tensor_slices((texts, labels))
    if shuffle:
        ds = ds.shuffle(10_000, seed=42)
    ds = ds.batch(batch_size)
    ds = ds.map(lambda x, y: (vectorizer(x), y),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)

train_text_ds = _to_dataset(train_rev, shuffle=True)
val_text_ds   = _to_dataset(val_rev)
test_text_ds  = _to_dataset(test_rev)

# %%
emb_model = build_text_embedding_model(
    vocab_size=MAX_VOCAB,
    embed_dim=64,
    max_len=MAX_SEQ,
    num_classes=3,
)
emb_model.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        patience=5, restore_best_weights=True, monitor="val_accuracy"
    ),
]

hist_emb = emb_model.fit(
    train_text_ds,
    validation_data=val_text_ds,
    epochs=20,
    callbacks=callbacks,
)

fig, _ = plot_learning_curves(
    hist_emb, metrics=["loss", "accuracy"],
    title="Embedding Model — Learning Curves",
    save_path=FIGURES / "m3_lc_emb.png",
)
plt.show()

# %%
print_section("Embedding Model — Test Evaluation")
y_pred_emb_list, y_true_list = [], []
for texts_batch, labels_batch in test_text_ds:
    preds = np.argmax(emb_model.predict(texts_batch, verbose=0), axis=1)
    y_pred_emb_list.extend(preds)
    y_true_list.extend(labels_batch.numpy())

y_true     = np.array(y_true_list)
y_pred_emb = np.array(y_pred_emb_list)

emb_metrics = evaluate_classifier(y_true, y_pred_emb, CLASS_NAMES)
plot_confusion_matrix(
    y_true, y_pred_emb, CLASS_NAMES,
    title="Embedding Model — Confusion Matrix",
    save_path=FIGURES / "m3_cm_emb.png",
)
plt.show()

# %% [markdown]
# ## 4. Comparison

# %%
print_section("TF-IDF Baseline vs Learned Embeddings")
compare_models_table({
    "TF-IDF + LogReg (baseline)": {
        "Accuracy": round(baseline_metrics["accuracy"], 4),
        "Macro-F1": round(baseline_metrics["macro_f1"], 4),
    },
    "Learned Embedding Model": {
        "Accuracy": round(emb_metrics["accuracy"], 4),
        "Macro-F1": round(emb_metrics["macro_f1"], 4),
    },
})

# %% [markdown]
# ## 5. Semantic Product Search

# %%
print_section("Semantic Product Search (FAISS + sentence-transformers)")

meta_with_text = meta[meta["full_text"].str.len() > 20].copy()
print(f"Products with description text: {len(meta_with_text):,}")

search_idx = SemanticSearchIndex(model_name="all-MiniLM-L6-v2")
search_idx.build(
    texts=meta_with_text["full_text"].tolist(),
    product_ids=meta_with_text["parent_asin"].tolist(),
)

# Demo queries
test_queries = [
    "moisturizing face cream for dry skin",
    "natural shampoo without sulfates",
    "long lasting perfume floral scent",
]

for query in test_queries:
    results = search_idx.search(query, k=3)
    print(f"\nQuery: '{query}'")
    for r in results:
        print(f"  [{r['rank']}] score={r['score']:.3f} | {r['text_snippet'][:100]}")

# Save index for reuse in M5
search_idx.save()
print("\nFAISS index saved → models/faiss_index/")

# %% [markdown]
# ## 6. Embedding Space Visualization (Stretch Goal)

# %%
print_section("Embedding Space — UMAP Visualization")

# Extract embeddings from the Keras embedding layer for a sample of reviews
sample = test_rev.sample(min(5000, len(test_rev)), random_state=42)
sample_tokens = vectorizer(sample["text"].tolist()).numpy()

# Embedding layer is the second layer (after Input)
embed_layer_model = tf.keras.Model(
    inputs=emb_model.input,
    outputs=emb_model.layers[1].output,  # Embedding layer output
)
raw_embeddings = embed_layer_model.predict(sample_tokens, batch_size=512, verbose=0)
# Mean-pool the sequence dimension
pooled = raw_embeddings.mean(axis=1)

fig = plot_umap_embeddings(
    pooled,
    labels=sample["rating_band"].values,
    label_names=CLASS_NAMES,
    title="Review Embedding Space (UMAP, coloured by sentiment band)",
    sample_size=5000,
    save_path=FIGURES / "m3_umap.png",
)
plt.show()

# %%

# ── Save all M3 artifacts ─────────────────────────────────────────────────────
import json, joblib
from pathlib import Path
Path("../data/results").mkdir(parents=True, exist_ok=True)
Path("../models").mkdir(parents=True, exist_ok=True)

m3_metrics = {
    "tfidf_baseline":  {"accuracy": round(baseline_metrics["accuracy"],4),
                         "macro_f1": round(baseline_metrics["macro_f1"],4)},
    "embedding_model": {"accuracy": round(emb_metrics["accuracy"],4),
                         "macro_f1": round(emb_metrics["macro_f1"],4)},
    "vocab_size": MAX_VOCAB,
    "max_seq_len": MAX_SEQ,
}
with open("../data/results/m3_metrics.json", "w") as f:
    json.dump(m3_metrics, f, indent=2)
joblib.dump(tfidf_pipe, "../models/m3_tfidf_baseline.joblib")
print("Metrics saved → data/results/m3_metrics.json")

# Save model
emb_model.save("../models/m3_text_emb.keras")
print("\n✅  Milestone 3 complete.")
if emb_metrics["macro_f1"] >= baseline_metrics["macro_f1"]:
    print("    ✅  Learned embeddings match or exceed TF-IDF on Macro-F1.")
else:
    print(f"    ⚠️   TF-IDF (F1={baseline_metrics['macro_f1']:.3f}) > embeddings (F1={emb_metrics['macro_f1']:.3f}) — consider more epochs.")
print("    FAISS semantic search index built and saved.")
print("    Embedding space visualized with UMAP.")
