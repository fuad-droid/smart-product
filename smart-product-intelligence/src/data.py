"""
src/data.py
===========
Data loading, preprocessing, and splitting for Smart Product Intelligence.

Key design decisions
--------------------
* ALL splits are done by *product_id* (parent_asin) to prevent leakage:
  reviews of the same product must never appear in both train and test.
* Images are downloaded once and cached to data/images/; never fetched live
  during training (broken links will cause silent errors otherwise).
* Random seed 42 is used everywhere for reproducibility.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ── project root derived from this file's location ──────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"
SPLITS_DIR = DATA_DIR / "splits"

DATA_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

# ── configurable category ────────────────────────────────────────────────────
CATEGORY = "All_Beauty"          # change to switch category
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── rating band mapping ──────────────────────────────────────────────────────
# 1-2 → negative (0), 3 → neutral (1), 4-5 → positive (2)
def rating_to_band(r: float) -> int:
    if r <= 2:
        return 0
    elif r == 3:
        return 1
    return 2


BAND_NAMES = {0: "negative", 1: "neutral", 2: "positive"}


# ────────────────────────────────────────────────────────────────────────────
# 1.  Dataset loading
# ────────────────────────────────────────────────────────────────────────────

class AmazonDataLoader:
    """
    Loads and caches the Amazon Reviews 2023 dataset for one category.

    Parameters
    ----------
    category : str
        E.g. 'All_Beauty', 'Toys_and_Games', 'Electronics'.
    max_products : int | None
        Cap the number of unique products. None = no cap.
    max_reviews : int | None
        Cap total reviews. None = no cap.
    """

    def __init__(
        self,
        category: str = CATEGORY,
        max_products: Optional[int] = 20_000,
        max_reviews: Optional[int] = 80_000,
    ):
        self.category = category
        self.max_products = max_products
        self.max_reviews = max_reviews
        self._reviews_df: Optional[pd.DataFrame] = None
        self._meta_df: Optional[pd.DataFrame] = None

    # ── public interface ─────────────────────────────────────────────────────

    def load(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Returns (reviews_df, meta_df) — both cached on disk after first load.
        """
        cache_rev = DATA_DIR / f"{self.category}_reviews.parquet"
        cache_meta = DATA_DIR / f"{self.category}_meta.parquet"

        if cache_rev.exists() and cache_meta.exists():
            print("Loading from disk cache …")
            self._reviews_df = pd.read_parquet(cache_rev)
            self._meta_df = pd.read_parquet(cache_meta)
            return self._reviews_df, self._meta_df

        print(f"Downloading {self.category} from HuggingFace …")
        from datasets import load_dataset  # lazy import

        raw_reviews = load_dataset(
            "McAuley-Lab/Amazon-Reviews-2023",
            f"raw_review_{self.category}",
            split="full",
        )
        raw_meta = load_dataset(
            "McAuley-Lab/Amazon-Reviews-2023",
            f"raw_meta_{self.category}",
            split="full",
        )

        rev_df = raw_reviews.to_pandas()
        meta_df = raw_meta.to_pandas()

        # ── cap size ─────────────────────────────────────────────────────────
        if self.max_products:
            keep_ids = (
                meta_df["parent_asin"]
                .drop_duplicates()
                .sample(
                    min(self.max_products, len(meta_df)),
                    random_state=SEED,
                )
            )
            meta_df = meta_df[meta_df["parent_asin"].isin(keep_ids)]
            rev_df = rev_df[rev_df["parent_asin"].isin(keep_ids)]

        if self.max_reviews and len(rev_df) > self.max_reviews:
            rev_df = rev_df.sample(self.max_reviews, random_state=SEED)

        # ── basic cleaning ───────────────────────────────────────────────────
        rev_df = _clean_reviews(rev_df)
        meta_df = _clean_meta(meta_df)

        rev_df.to_parquet(cache_rev, index=False)
        meta_df.to_parquet(cache_meta, index=False)
        print(f"Cached: {len(rev_df):,} reviews | {len(meta_df):,} products")

        self._reviews_df = rev_df
        self._meta_df = meta_df
        return rev_df, meta_df

    @property
    def reviews(self) -> pd.DataFrame:
        if self._reviews_df is None:
            self.load()
        return self._reviews_df

    @property
    def meta(self) -> pd.DataFrame:
        if self._meta_df is None:
            self.load()
        return self._meta_df


# ────────────────────────────────────────────────────────────────────────────
# 2.  Cleaning helpers
# ────────────────────────────────────────────────────────────────────────────

def _clean_reviews(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset=["parent_asin", "rating"])
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df.dropna(subset=["rating"])
    df["rating"] = df["rating"].clip(1, 5)
    df["rating_band"] = df["rating"].apply(rating_to_band)
    df["text"] = (
        df.get("title", pd.Series("", index=df.index)).fillna("").astype(str)
        + " "
        + df.get("text", pd.Series("", index=df.index)).fillna("").astype(str)
    ).str.strip()
    df["review_length"] = df["text"].str.len()
    df["helpful_vote"] = pd.to_numeric(
        df.get("helpful_vote", 0), errors="coerce"
    ).fillna(0)
    return df.reset_index(drop=True)


def _clean_meta(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset=["parent_asin"])
    df = df.drop_duplicates(subset=["parent_asin"])

    # price
    df["price"] = (
        df.get("price", pd.Series(np.nan, index=df.index))
        .astype(str)
        .str.replace(r"[^\d.]", "", regex=True)
    )
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    # average rating & count
    df["average_rating"] = pd.to_numeric(
        df.get("average_rating", np.nan), errors="coerce"
    )
    df["rating_number"] = pd.to_numeric(
        df.get("rating_number", 0), errors="coerce"
    ).fillna(0)

    # first image URL
    def _first_image(x):
        import numpy as np
        import pandas as pd

        def _is_missing(v):
            if v is None:
                return True
            if v is pd.NA:
                return True
            if isinstance(v, float) and np.isnan(v):
                return True
            return False

        def _extract(v):
            if _is_missing(v):
                return ""

            if isinstance(v, np.ndarray):
                v = v.tolist()

            if isinstance(v, str):
                return v if v.startswith("http") else ""

            if isinstance(v, dict):
                # Prefer common Amazon image fields first
                for key in ("hi_res", "large", "thumb"):
                    if key in v:
                        url = _extract(v[key])
                        if isinstance(url, str) and url.startswith("http"):
                            return url

                # Fallback: search every value
                for value in v.values():
                    url = _extract(value)
                    if isinstance(url, str) and url.startswith("http"):
                        return url

                return ""

            if isinstance(v, (list, tuple)):
                for item in v:
                    url = _extract(item)
                    if isinstance(url, str) and url.startswith("http"):
                        return url
                return ""

            return ""

        return _extract(x)


    df["image_url"] = df.get("images", pd.Series(None, index=df.index)).apply(
        _first_image
    )

    # description
    def _join(x):
        import numpy as np
        if x is None:
            return ""
        if isinstance(x, np.ndarray):
            return " ".join(str(i) for i in x.flatten() if str(i).strip())
        if isinstance(x, list):
            return " ".join(str(i) for i in x if i)
        return str(x)

    df["description"] = df.get("description", pd.Series("", index=df.index)).apply(
        _join
    )
    df["features"] = df.get("features", pd.Series("", index=df.index)).apply(_join)
    df["full_text"] = (df["description"] + " " + df["features"]).str.strip()

    # top-level category
    def _main_cat(x):
        import numpy as np
        if x is None:
            return "Unknown"
        if isinstance(x, np.ndarray):
            x = x.tolist()
        if isinstance(x, list):
            return str(x[0]) if x else "Unknown"
        if isinstance(x, str):
            return x if x else "Unknown"
        return "Unknown"

    df["main_category"] = df.get(
        "main_category", pd.Series("Unknown", index=df.index)
    ).apply(_main_cat)

    return df.reset_index(drop=True)


# ────────────────────────────────────────────────────────────────────────────
# 3.  Product-level splits  (NO LEAKAGE)
# ────────────────────────────────────────────────────────────────────────────

class ProductSplitter:
    """
    Splits a DataFrame of reviews into train / val / test by *product ID*.

    Parameters
    ----------
    val_size : float   Fraction of products → validation set.
    test_size : float  Fraction of products → test set.
    """

    def __init__(self, val_size: float = 0.1, test_size: float = 0.1):
        self.val_size = val_size
        self.test_size = test_size
        self.train_ids: Optional[np.ndarray] = None
        self.val_ids: Optional[np.ndarray] = None
        self.test_ids: Optional[np.ndarray] = None

    def fit(self, product_ids: np.ndarray) -> "ProductSplitter":
        unique = np.unique(product_ids)
        train_val, test = train_test_split(
            unique,
            test_size=self.test_size,
            random_state=SEED,
        )
        rel_val = self.val_size / (1 - self.test_size)
        train, val = train_test_split(
            train_val,
            test_size=rel_val,
            random_state=SEED,
        )
        self.train_ids = train
        self.val_ids = val
        self.test_ids = test
        print(
            f"Split → train: {len(train):,} | val: {len(val):,} | test: {len(test):,} products"
        )
        return self

    def split_df(
        self, df: pd.DataFrame, id_col: str = "parent_asin"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        if self.train_ids is None:
            self.fit(df[id_col].values)
        train = df[df[id_col].isin(self.train_ids)].copy()
        val = df[df[id_col].isin(self.val_ids)].copy()
        test = df[df[id_col].isin(self.test_ids)].copy()
        return train, val, test

    def save(self, path: Path = SPLITS_DIR / "splits.json") -> None:
        data = {
            "train": self.train_ids.tolist(),
            "val": self.val_ids.tolist(),
            "test": self.test_ids.tolist(),
        }
        with open(path, "w") as f:
            json.dump(data, f)
        print(f"Splits saved → {path}")

    @classmethod
    def load(cls, path: Path = SPLITS_DIR / "splits.json") -> "ProductSplitter":
        with open(path) as f:
            data = json.load(f)
        obj = cls()
        obj.train_ids = np.array(data["train"])
        obj.val_ids = np.array(data["val"])
        obj.test_ids = np.array(data["test"])
        return obj


# ────────────────────────────────────────────────────────────────────────────
# 4.  Image downloader
# ────────────────────────────────────────────────────────────────────────────

class ImageDownloader:
    """
    Downloads product images to IMAGE_DIR, using the parent_asin as filename.
    Broken links are recorded in a log file and skipped on re-runs.
    """

    IMG_SIZE = (224, 224)

    def __init__(
        self,
        output_dir: Path = IMAGE_DIR,
        max_images: int = 10_000,
        timeout: int = 10,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_images = max_images
        self.timeout = timeout
        self._failed_log = self.output_dir / "failed.txt"
        self._failed: set = self._load_failed()

    def download(self, meta_df: pd.DataFrame) -> pd.DataFrame:
        """
        Downloads images for products that have a valid image_url.
        Returns meta_df with an added 'image_path' column.
        """
        df = meta_df.copy()
        df["image_path"] = ""

        rows = df[df["image_url"].str.startswith("http", na=False)].copy()
        rows = rows.head(self.max_images)

        print(f"Downloading up to {len(rows):,} images …")
        for _, row in tqdm(rows.iterrows(), total=len(rows)):
            asin = row["parent_asin"]
            url = row["image_url"]
            dest = self.output_dir / f"{asin}.jpg"

            if dest.exists():
                df.loc[df["parent_asin"] == asin, "image_path"] = str(dest)
                continue
            if url in self._failed:
                continue

            try:
                resp = requests.get(url, timeout=self.timeout)
                resp.raise_for_status()
                img = Image.open(requests.get(url, stream=True, timeout=self.timeout).raw)
                img = img.convert("RGB").resize(self.IMG_SIZE)
                img.save(dest)
                df.loc[df["parent_asin"] == asin, "image_path"] = str(dest)
            except Exception:
                self._failed.add(url)

        self._save_failed()
        available = (df["image_path"] != "").sum()
        print(f"Images available: {available:,} / {len(df):,}")
        return df

    def _load_failed(self) -> set:
        if self._failed_log.exists():
            return set(self._failed_log.read_text().splitlines())
        return set()

    def _save_failed(self) -> None:
        self._failed_log.write_text("\n".join(sorted(self._failed)))


# ────────────────────────────────────────────────────────────────────────────
# 5.  Tabular feature builder
# ────────────────────────────────────────────────────────────────────────────

class TabularFeatureBuilder:
    """
    Constructs a numeric feature matrix from product metadata + review aggregates.

    Features
    --------
    price, log_price, rating_number, log_rating_number, average_rating,
    review_count, avg_review_length, avg_helpful_vote, price_missing
    """

    def fit_transform(
        self,
        meta_df: pd.DataFrame,
        reviews_df: pd.DataFrame,
    ) -> pd.DataFrame:
        agg = (
            reviews_df.groupby("parent_asin")
            .agg(
                review_count=("rating", "count"),
                avg_review_length=("review_length", "mean"),
                avg_helpful_vote=("helpful_vote", "mean"),
                review_mean_rating=("rating", "mean"),
            )
            .reset_index()
        )

        df = meta_df.merge(agg, on="parent_asin", how="left")
        df["price_missing"] = df["price"].isna().astype(int)
        df["price"] = df["price"].fillna(df["price"].median())
        df["log_price"] = np.log1p(df["price"])
        df["log_rating_number"] = np.log1p(df["rating_number"].fillna(0))
        df["review_count"] = df["review_count"].fillna(0)
        df["avg_review_length"] = df["avg_review_length"].fillna(0)
        df["avg_helpful_vote"] = df["avg_helpful_vote"].fillna(0)

        # NOTE: average_rating is intentionally excluded — it is computed from
        # the same ratings we are trying to predict and would cause target leakage.
        feature_cols = [
            "price",
            "log_price",
            "price_missing",
            "rating_number",
            "log_rating_number",
            "review_count",
            "avg_review_length",
            "avg_helpful_vote",
        ]
        # keep only cols that exist
        feature_cols = [c for c in feature_cols if c in df.columns]
        return df[["parent_asin"] + feature_cols]


# ────────────────────────────────────────────────────────────────────────────
# 6.  Image dataset (tf.data pipeline)
# ────────────────────────────────────────────────────────────────────────────

def build_image_dataset(
    df: pd.DataFrame,
    label_col: str,
    img_size: int = 224,
    batch_size: int = 32,
    augment: bool = False,
    scale: bool = True,
):
    """
    Returns a tf.data.Dataset of (image_tensor, label) pairs.
    Only rows with a valid image_path are included.

    Parameters
    ----------
    scale : bool
        True  -> divide by 255 (use for scratch CNN).
        False -> return raw 0-255 float32 (use for MobileNetV2/EfficientNet,
                 which apply their own preprocess_input). Never combine both.
    """
    import tensorflow as tf

    sub = df[df["image_path"].str.len() > 0].copy()
    paths = sub["image_path"].tolist()
    labels = sub[label_col].tolist()

    def _load(path, label):
        raw = tf.io.read_file(path)
        img = tf.image.decode_jpeg(raw, channels=3)
        img = tf.image.resize(img, [img_size, img_size])
        img = tf.cast(img, tf.float32)
        if scale:
            img = img / 255.0
        if augment:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_brightness(img, 0.15)
            img = tf.image.random_contrast(img, 0.8, 1.2)
            if scale:
                img = tf.clip_by_value(img, 0.0, 1.0)
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds
