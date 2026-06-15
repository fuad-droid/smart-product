"""
smoke_test.py
=============
Validates every module in the project using only synthetic data.
No GPU, no internet, no real dataset required.

Run from the project root:
    python smoke_test.py

All 6 test groups should end with ✅
"""
from __future__ import annotations
import sys, os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # suppress TF startup noise
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PASS = "✅"
FAIL = "❌"
results: list[tuple[str, bool, str]] = []

def check(name: str, fn):
    try:
        fn()
        results.append((name, True, ""))
        print(f"  {PASS}  {name}")
    except Exception as e:
        results.append((name, False, str(e)))
        print(f"  {FAIL}  {name}")
        print(f"       → {e}")

# ─────────────────────────────────────────────────────────────────────────────
# GROUP 1 — src/utils.py
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Group 1: src/utils.py ──────────────────────────────────────────")

def _test_evaluate_classifier():
    from src.utils import evaluate_classifier
    y_t = np.array([0,0,1,1,2,2,0,1,2,2])
    y_p = np.array([0,1,1,1,2,0,0,1,2,1])
    m = evaluate_classifier(y_t, y_p, ["Neg","Neu","Pos"])
    assert "macro_f1" in m
    assert 0 <= m["macro_f1"] <= 1

def _test_evaluate_regressor():
    from src.utils import evaluate_regressor
    y_t = np.array([3.5,4.0,2.5,5.0,1.0])
    y_p = np.array([3.2,4.1,2.8,4.7,1.5])
    m = evaluate_regressor(y_t, y_p)
    assert m["rmse"] > 0 and m["r2"] > 0

def _test_compare_models_table():
    from src.utils import compare_models_table
    df = compare_models_table({
        "Baseline": {"Acc": 0.70, "F1": 0.65},
        "MLP":      {"Acc": 0.82, "F1": 0.79},
    })
    assert len(df) == 2

def _test_missing_data_report():
    from src.utils import missing_data_report
    df = pd.DataFrame({"a":[1,None,3],"b":[None,None,1],"c":[1,2,3]})
    r = missing_data_report(df)
    assert len(r) == 2

def _test_set_global_seed():
    from src.utils import set_global_seed
    set_global_seed(42)

def _test_plot_confusion_matrix():
    from src.utils import plot_confusion_matrix
    fig = plot_confusion_matrix(
        np.array([0,1,2,0,1]), np.array([0,0,2,1,1]),
        ["A","B","C"]
    )
    plt.close("all")
    assert fig is not None

def _test_plot_rating_distribution():
    from src.utils import plot_rating_distribution
    df = pd.DataFrame({"rating": np.random.choice([1,2,3,4,5],100),
                       "rating_band": np.random.randint(0,3,100)})
    fig = plot_rating_distribution(df)
    plt.close("all")

def _test_plot_price_distribution():
    from src.utils import plot_price_distribution
    df = pd.DataFrame({"price": np.random.exponential(20, 100)})
    fig = plot_price_distribution(df)
    plt.close("all")

def _test_plot_review_length():
    from src.utils import plot_review_length_distribution
    df = pd.DataFrame({"review_length": np.random.randint(10, 1000, 100)})
    fig = plot_review_length_distribution(df)
    plt.close("all")

def _test_timer():
    from src.utils import timer
    import time
    with timer("test"):
        time.sleep(0.01)

check("evaluate_classifier",       _test_evaluate_classifier)
check("evaluate_regressor",        _test_evaluate_regressor)
check("compare_models_table",      _test_compare_models_table)
check("missing_data_report",       _test_missing_data_report)
check("set_global_seed",           _test_set_global_seed)
check("plot_confusion_matrix",     _test_plot_confusion_matrix)
check("plot_rating_distribution",  _test_plot_rating_distribution)
check("plot_price_distribution",   _test_plot_price_distribution)
check("plot_review_length",        _test_plot_review_length)
check("timer context manager",     _test_timer)

# ─────────────────────────────────────────────────────────────────────────────
# GROUP 2 — src/data.py
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Group 2: src/data.py ───────────────────────────────────────────")

N_PRODS = 300

def _make_fake_meta(n=N_PRODS):
    return pd.DataFrame({
        "parent_asin":    [f"A{i:04d}" for i in range(n)],
        "price":          np.random.uniform(5, 100, n),
        "average_rating": np.random.uniform(1, 5, n),
        "rating_number":  np.random.randint(10, 5000, n),
        "images":         [[]] * n,
        "description":    ["nice product"] * n,
        "features":       ["feature1"] * n,
        "main_category":  ["Beauty"] * n,
        "image_url":      [""] * n,
    })

def _make_fake_reviews(n=N_PRODS, per=5):
    return pd.DataFrame({
        "parent_asin":   np.random.choice([f"A{i:04d}" for i in range(n)], n*per),
        "rating":        np.random.uniform(1, 5, n*per),
        "review_length": np.random.randint(20, 500, n*per),
        "helpful_vote":  np.random.randint(0, 20, n*per),
        "rating_band":   np.random.randint(0, 3, n*per),
    })

def _test_rating_to_band():
    from src.data import rating_to_band
    assert rating_to_band(1.0) == 0
    assert rating_to_band(2.0) == 0
    assert rating_to_band(3.0) == 1
    assert rating_to_band(4.0) == 2
    assert rating_to_band(5.0) == 2

def _test_product_splitter_no_leakage():
    from src.data import ProductSplitter
    ids = np.array([f"A{i:04d}" for i in range(N_PRODS)])
    sp = ProductSplitter(val_size=0.1, test_size=0.1)
    sp.fit(ids)
    assert len(sp.train_ids) + len(sp.val_ids) + len(sp.test_ids) == N_PRODS
    assert len(set(sp.train_ids) & set(sp.test_ids)) == 0, "LEAKAGE train/test"
    assert len(set(sp.val_ids) & set(sp.test_ids)) == 0,   "LEAKAGE val/test"
    assert len(set(sp.train_ids) & set(sp.val_ids)) == 0,  "LEAKAGE train/val"

def _test_product_splitter_split_df():
    from src.data import ProductSplitter
    df = pd.DataFrame({
        "parent_asin": [f"A{i:04d}" for i in range(N_PRODS)],
        "value": np.random.randn(N_PRODS),
    })
    sp = ProductSplitter(val_size=0.1, test_size=0.1)
    tr, vl, te = sp.split_df(df)
    assert len(tr) + len(vl) + len(te) == N_PRODS

def _test_tabular_feature_builder():
    from src.data import TabularFeatureBuilder
    meta = _make_fake_meta()
    reviews = _make_fake_reviews()
    feats = TabularFeatureBuilder().fit_transform(meta, reviews)
    assert "log_price" in feats.columns
    assert "log_rating_number" in feats.columns
    assert feats.isna().sum().sum() == 0, "NaNs in feature table"
    assert len(feats) == N_PRODS

def _test_splitter_save_load(tmp_path="/tmp/test_splits.json"):
    from src.data import ProductSplitter
    from pathlib import Path
    sp = ProductSplitter()
    sp.fit(np.array([f"P{i}" for i in range(100)]))
    p = Path(tmp_path)
    sp.save(p)
    sp2 = ProductSplitter.load(p)
    assert set(sp2.train_ids) == set(sp.train_ids)
    assert set(sp2.test_ids)  == set(sp.test_ids)
    p.unlink()

check("rating_to_band",              _test_rating_to_band)
check("ProductSplitter no-leakage",  _test_product_splitter_no_leakage)
check("ProductSplitter split_df",    _test_product_splitter_split_df)
check("TabularFeatureBuilder",       _test_tabular_feature_builder)
check("Splitter save/load",          _test_splitter_save_load)

# ─────────────────────────────────────────────────────────────────────────────
# GROUP 3 — src/models.py (Keras)
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Group 3: src/models.py (Keras) ────────────────────────────────")

def _test_tabular_mlp_regression():
    from src.models import build_tabular_mlp
    m = build_tabular_mlp(input_dim=9, num_classes=None, hidden_units=(32,16))
    X = np.random.randn(50,9).astype("float32")
    y = np.random.uniform(1,5,50).astype("float32")
    m.fit(X, y, epochs=2, batch_size=16, verbose=0)
    p = m.predict(X[:3], verbose=0)
    assert p.shape == (3,1)

def _test_tabular_mlp_classification():
    from src.models import build_tabular_mlp
    m = build_tabular_mlp(input_dim=9, num_classes=3, hidden_units=(32,16))
    X = np.random.randn(50,9).astype("float32")
    y = np.random.randint(0,3,50).astype("int32")
    m.fit(X, y, epochs=2, batch_size=16, verbose=0)
    p = m.predict(X[:3], verbose=0)
    assert p.shape == (3,3)
    assert all(abs(row.sum()-1)<1e-5 for row in p), "Probs must sum to 1"

def _test_cnn_from_scratch():
    from src.models import build_cnn_scratch
    m = build_cnn_scratch(img_size=32, num_classes=3)  # tiny 32px
    imgs = np.random.randn(8,32,32,3).astype("float32")
    lbls = np.array([0,1,2,0,1,2,0,1], dtype="int32")
    m.fit(imgs, lbls, epochs=1, batch_size=4, verbose=0)
    p = m.predict(imgs[:2], verbose=0)
    assert p.shape == (2,3)

def _test_text_embedding_model():
    from src.models import build_text_embedding_model
    m = build_text_embedding_model(vocab_size=500, embed_dim=16, max_len=32, num_classes=3)
    toks = np.random.randint(0,500,(32,32)).astype("int32")
    lbls = np.random.randint(0,3,32).astype("int32")
    m.fit(toks, lbls, epochs=2, batch_size=8, verbose=0)
    p = m.predict(toks[:4], verbose=0)
    assert p.shape == (4,3)

check("TabularMLP regression",   _test_tabular_mlp_regression)
check("TabularMLP classification", _test_tabular_mlp_classification)
check("CNN from scratch (32px)", _test_cnn_from_scratch)
check("TextEmbedding model",     _test_text_embedding_model)

# ─────────────────────────────────────────────────────────────────────────────
# GROUP 4 — Full M1 pipeline (synthetic data)
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Group 4: Full M1 pipeline (synthetic end-to-end) ──────────────")

def _test_m1_full_pipeline():
    from src.data import ProductSplitter, TabularFeatureBuilder
    from src.models import build_tabular_mlp
    from src.utils import evaluate_classifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import tensorflow as tf

    meta = _make_fake_meta(200)
    revs = _make_fake_reviews(200, per=5)
    labels = pd.DataFrame({
        "parent_asin": meta["parent_asin"],
        "target_band": np.random.randint(0,3,200),
    })

    sp  = ProductSplitter(val_size=0.15, test_size=0.15)
    fts = TabularFeatureBuilder().fit_transform(meta, revs).merge(labels, on="parent_asin")
    FC  = [c for c in fts.columns if c not in ("parent_asin","target_band")]
    tr, vl, te = sp.split_df(fts)

    sc = StandardScaler()
    Xtr = sc.fit_transform(tr[FC].values.astype("float32"))
    Xvl = sc.transform(vl[FC].values.astype("float32"))
    Xte = sc.transform(te[FC].values.astype("float32"))
    ytr, yvl, yte = tr["target_band"].values, vl["target_band"].values, te["target_band"].values

    # Baseline
    lr = LogisticRegression(max_iter=200, class_weight="balanced", random_state=42)
    lr.fit(Xtr, ytr)
    lr_pred = lr.predict(Xte)
    lr_m = evaluate_classifier(yte, lr_pred, ["Neg","Neu","Pos"])

    # MLP
    mlp = build_tabular_mlp(Xtr.shape[1], num_classes=3, hidden_units=(32,16))
    mlp.fit(Xtr, ytr, validation_data=(Xvl, yvl),
            epochs=10, batch_size=32, verbose=0,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
    mlp_pred = np.argmax(mlp.predict(Xte, verbose=0), axis=1)
    mlp_m = evaluate_classifier(yte, mlp_pred, ["Neg","Neu","Pos"])

    # Both must produce valid metrics
    assert 0 <= lr_m["macro_f1"]  <= 1
    assert 0 <= mlp_m["macro_f1"] <= 1

check("M1 full pipeline", _test_m1_full_pipeline)

# ─────────────────────────────────────────────────────────────────────────────
# GROUP 5 — Full M3 text pipeline (no GPU needed)
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Group 5: Full M3 text pipeline (synthetic) ────────────────────")

def _test_m3_tfidf_baseline():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from src.utils import evaluate_classifier

    corpus = [
        "this cream is amazing and moisturizing",
        "terrible product broke my skin out",
        "average nothing special",
        "love this serum my skin glows",
        "worst purchase ever avoid",
        "okay product not great not terrible",
    ] * 40
    labels = ([2,0,1,2,0,1] * 40)

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=500, ngram_range=(1,2))),
        ("clf",   LogisticRegression(max_iter=200, class_weight="balanced")),
    ])
    pipe.fit(corpus[:200], labels[:200])
    preds = pipe.predict(corpus[200:])
    m = evaluate_classifier(np.array(labels[200:]), preds, ["Neg","Neu","Pos"])
    assert m["macro_f1"] >= 0

def _test_m3_keras_embedding():
    import tensorflow as tf
    from src.models import build_text_embedding_model

    corpus = ["this is great product"] * 100 + ["this is awful"] * 100
    labels = np.array([2]*100 + [0]*100, dtype="int32")

    vec = tf.keras.layers.TextVectorization(max_tokens=200, output_sequence_length=20)
    vec.adapt(corpus)

    ds = tf.data.Dataset.from_tensor_slices((corpus, labels))
    ds = ds.batch(32).map(lambda x,y: (vec(x), y))

    m = build_text_embedding_model(vocab_size=200, embed_dim=16, max_len=20, num_classes=3)
    m.fit(ds, epochs=3, verbose=0)
    preds = m.predict(vec(corpus[:5]).numpy(), verbose=0)
    assert preds.shape == (5,3)

check("M3 TF-IDF baseline", _test_m3_tfidf_baseline)
check("M3 Keras embedding", _test_m3_keras_embedding)

# ─────────────────────────────────────────────────────────────────────────────
# GROUP 6 — Learning curve plots
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Group 6: Learning curve plots ────────────────────────────────")

def _test_learning_curves():
    from src.utils import plot_learning_curves
    from src.models import build_tabular_mlp
    import tensorflow as tf

    m = build_tabular_mlp(9, num_classes=3, hidden_units=(32,))
    X = np.random.randn(80,9).astype("float32")
    y = np.random.randint(0,3,80).astype("int32")
    h = m.fit(X, y, epochs=5, batch_size=16, validation_split=0.2, verbose=0)
    fig, axes = plot_learning_curves(h, metrics=["loss","accuracy"])
    plt.close("all")
    assert fig is not None
    assert len(axes) == 2

check("plot_learning_curves", _test_learning_curves)


# ─────────────────────────────────────────────────────────────────────────────
# GROUP 7 — Leakage & split correctness (the most important checks)
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Group 7: Leakage & split correctness ──────────────────────────")

def _test_no_target_leakage():
    from src.data import TabularFeatureBuilder
    import pandas as pd, numpy as np

    meta = pd.DataFrame({
        "parent_asin": [f"A{i}" for i in range(50)],
        "price": np.random.uniform(5, 100, 50),
        "average_rating": np.random.uniform(1, 5, 50),  # leaky column
        "rating_number": np.random.randint(10, 5000, 50),
        "images": [[]] * 50, "description": ["x"]*50,
        "features": ["y"]*50, "main_category": ["Beauty"]*50,
    })
    reviews = pd.DataFrame({
        "parent_asin": np.random.choice([f"A{i}" for i in range(50)], 200),
        "rating": np.random.uniform(1, 5, 200),
        "review_length": np.random.randint(20, 500, 200),
        "helpful_vote": np.random.randint(0, 20, 200),
    })
    feats = TabularFeatureBuilder().fit_transform(meta, reviews)
    feature_cols = [c for c in feats.columns if c != "parent_asin"]
    leaky = {"average_rating", "review_mean_rating", "target_rating", "target_band", "rating"}
    leaked = set(feature_cols) & leaky
    assert not leaked, f"Target leakage detected in features: {leaked}"

def _test_product_splits_disjoint():
    from src.data import ProductSplitter
    ids = np.array([f"P{i:04d}" for i in range(500)])
    sp = ProductSplitter(val_size=0.1, test_size=0.1)
    sp.fit(ids)
    train_s = set(sp.train_ids)
    val_s   = set(sp.val_ids)
    test_s  = set(sp.test_ids)
    assert train_s.isdisjoint(val_s),  "LEAKAGE: train ∩ val is non-empty"
    assert train_s.isdisjoint(test_s), "LEAKAGE: train ∩ test is non-empty"
    assert val_s.isdisjoint(test_s),   "LEAKAGE: val ∩ test is non-empty"
    assert len(train_s) + len(val_s) + len(test_s) == 500

def _test_splits_by_product_not_review():
    """Verifies that after splitting, no product appears in two splits."""
    from src.data import ProductSplitter
    import pandas as pd
    # Build a reviews df where each product has multiple reviews
    n_products = 200
    products = [f"PROD_{i:04d}" for i in range(n_products)]
    rows = []
    for pid in products:
        for _ in range(5):
            rows.append({"parent_asin": pid, "rating": 4.0, "review_length": 100, "helpful_vote": 1})
    df = pd.DataFrame(rows)

    sp = ProductSplitter(val_size=0.1, test_size=0.1)
    tr, vl, te = sp.split_df(df)

    tr_pids = set(tr["parent_asin"])
    vl_pids = set(vl["parent_asin"])
    te_pids = set(te["parent_asin"])
    assert tr_pids.isdisjoint(vl_pids), "LEAKAGE: same product in train and val"
    assert tr_pids.isdisjoint(te_pids), "LEAKAGE: same product in train and test"
    assert vl_pids.isdisjoint(te_pids), "LEAKAGE: same product in val and test"

def _test_required_artifact_names_documented():
    """Ensures manifest lists the expected artifact filenames."""
    import json
    from pathlib import Path
    manifest_path = Path("models/manifest.json")
    assert manifest_path.exists(), "models/manifest.json missing — run make setup"
    manifest = json.loads(manifest_path.read_text())
    required_keys = ["m1_mlp_clf", "m2_vision_best", "faiss_index"]
    for key in required_keys:
        assert key in manifest, f"Missing key '{key}' in models/manifest.json"

def _test_image_dataset_scale_flag():
    """Verifies that scale=True gives 0-1 values and scale=False gives 0-255."""
    import tensorflow as tf
    import tempfile, numpy as np
    from PIL import Image as PILImage
    from src.data import build_image_dataset
    import pandas as pd

    # Create a tiny test image
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        tmp_path = f.name
    PILImage.fromarray(np.full((32, 32, 3), 200, dtype=np.uint8)).save(tmp_path)

    df = pd.DataFrame({"image_path": [tmp_path], "label": [1]})

    ds_scaled   = build_image_dataset(df, "label", img_size=32, batch_size=1, scale=True)
    ds_unscaled = build_image_dataset(df, "label", img_size=32, batch_size=1, scale=False)

    for img, _ in ds_scaled.take(1):
        assert img.numpy().max() <= 1.0, f"scale=True should give ≤1.0, got {img.numpy().max()}"
    for img, _ in ds_unscaled.take(1):
        assert img.numpy().max() > 1.0, f"scale=False should give >1.0, got {img.numpy().max()}"

    import os; os.unlink(tmp_path)

check("No target leakage in features",         _test_no_target_leakage)
check("Product splits are disjoint",           _test_product_splits_disjoint)
check("Split by product (not review)",         _test_splits_by_product_not_review)
check("models/manifest.json has required keys",_test_required_artifact_names_documented)
check("build_image_dataset scale flag",        _test_image_dataset_scale_flag)
# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "═"*60)
passed = sum(1 for _,ok,_ in results if ok)
total  = len(results)
print(f"  Results: {passed}/{total} tests passed")
if passed == total:
    print(f"  {PASS}  All tests passed — project is working correctly.")
else:
    print(f"  {FAIL}  {total-passed} test(s) failed:")
    for name, ok, err in results:
        if not ok:
            print(f"     • {name}: {err}")
print("═"*60)
sys.exit(0 if passed == total else 1)
