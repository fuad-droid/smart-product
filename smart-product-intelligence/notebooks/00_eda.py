# %% [markdown]
# # Milestone 0 — Data Preparation & Exploratory Data Analysis
#
# **Goal:** Load the Amazon Reviews 2023 dataset, clean and join reviews + metadata,
# produce product-level and review-level tables, create frozen train/val/test splits
# (split by *product*, not by review), download and cache product images, and document
# data-quality issues.
#
# **Deliverable:** This notebook + frozen split files in `data/splits/`.

# %%
import sys
sys.path.insert(0, "..")          # so we can import src.*

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from src.data import AmazonDataLoader, ProductSplitter, ImageDownloader, CATEGORY
from src.utils import (
    set_global_seed,
    missing_data_report,
    plot_rating_distribution,
    plot_price_distribution,
    plot_review_length_distribution,
    print_section,
)

set_global_seed(42)
FIGURES = Path("../data/figures")
FIGURES.mkdir(parents=True, exist_ok=True)

print(f"Working with category: {CATEGORY}")

# %% [markdown]
# ## 1. Load Dataset

# %%
loader = AmazonDataLoader(
    category=CATEGORY,
    max_products=20_000,
    max_reviews=80_000,
)
reviews, meta = loader.load()

print_section("Reviews")
print(reviews.shape)
print(reviews.dtypes)
print(reviews.head(3).T)

print_section("Metadata")
print(meta.shape)
print(meta.dtypes)
print(meta.head(3).T)

# %% [markdown]
# ## 2. Basic Statistics

# %%
print_section("Reviews — basic stats")
print(f"Total reviews      : {len(reviews):,}")
print(f"Unique products    : {reviews['parent_asin'].nunique():,}")
print(f"Unique users       : {reviews['user_id'].nunique() if 'user_id' in reviews.columns else 'N/A':,}")
print(f"Rating range       : {reviews['rating'].min()} – {reviews['rating'].max()}")
print(f"Mean rating        : {reviews['rating'].mean():.3f}")
print(f"Median review len  : {reviews['review_length'].median():.0f} chars")
print(f"\nRating value counts:\n{reviews['rating'].value_counts().sort_index()}")

print_section("Metadata — basic stats")
print(f"Total products     : {len(meta):,}")
print(f"Price range        : ${meta['price'].min():.2f} – ${meta['price'].max():.2f}")
print(f"Median price       : ${meta['price'].median():.2f}")
print(f"Products with image: {(meta['image_url'] != '').sum():,}")

# %% [markdown]
# ## 3. Missing Data Report

# %%
print_section("Missing data — Reviews")
rev_missing = missing_data_report(reviews)
print(rev_missing.to_string() if len(rev_missing) else "No missing values!")

print_section("Missing data — Metadata")
meta_missing = missing_data_report(meta)
print(meta_missing.to_string() if len(meta_missing) else "No missing values!")

# %% [markdown]
# ## 4. Distributions

# %%
# Rating distribution
fig = plot_rating_distribution(reviews, save_path=FIGURES / "rating_dist.png")
plt.show()

# Rating band distribution (negative / neutral / positive)
fig2, ax = plt.subplots(figsize=(6, 4))
band_map = {0: "Negative (1-2)", 1: "Neutral (3)", 2: "Positive (4-5)"}
band_counts = reviews["rating_band"].map(band_map).value_counts()
ax.bar(band_counts.index, band_counts.values,
       color=["#e74c3c", "#f39c12", "#27ae60"])
ax.set_title("Review Sentiment Bands")
ax.set_ylabel("Count")
plt.tight_layout()
plt.savefig(FIGURES / "rating_bands.png", bbox_inches="tight")
plt.show()

# %%
# Price distribution
fig = plot_price_distribution(meta, save_path=FIGURES / "price_dist.png")
plt.show()

# %%
# Review length distribution
fig = plot_review_length_distribution(reviews, save_path=FIGURES / "review_length_dist.png")
plt.show()

# %%
# Reviews per product
reviews_per_product = reviews.groupby("parent_asin").size()
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(reviews_per_product.clip(upper=50), bins=40,
        color="#3498db", edgecolor="white")
ax.set_xlabel("Reviews per product")
ax.set_ylabel("Number of products")
ax.set_title("Reviews per Product Distribution")
ax.axvline(reviews_per_product.median(), color="red", linestyle="--",
           label=f"Median: {reviews_per_product.median():.0f}")
ax.legend()
plt.tight_layout()
plt.savefig(FIGURES / "reviews_per_product.png", bbox_inches="tight")
plt.show()

print(f"Reviews per product stats:\n{reviews_per_product.describe()}")

# %% [markdown]
# ## 5. Rating Imbalance Analysis

# %%
print_section("Rating Imbalance")
band_pcts = reviews["rating_band"].value_counts(normalize=True).sort_index()
print(f"Class balance (bands):\n{band_pcts.map('{:.1%}'.format)}")
print("\n⚠️  Strong imbalance: most reviews are positive.")
print("   → Report macro-F1, NOT accuracy alone.")

# %% [markdown]
# ## 6. Duplicate & Quality Check

# %%
print_section("Duplicate check — products")
dup_asins = meta["parent_asin"].duplicated().sum()
print(f"Duplicate parent_asin rows removed at load time: {dup_asins}")

print_section("Image availability")
has_img = (meta["image_url"].str.startswith("http", na=False)).sum()
print(f"Products with valid image URL: {has_img:,} / {len(meta):,} "
      f"({has_img/len(meta):.1%})")

# %% [markdown]
# ## 7. Product-level Split (NO leakage)
#
# We split by **product ID** so that all reviews of the same product land in
# the same split. Splitting by individual reviews would leak information because
# the same product can appear in both train and test.

# %%
splitter = ProductSplitter(val_size=0.1, test_size=0.1)
train_rev, val_rev, test_rev = splitter.split_df(reviews)

print(f"\nReviews → train: {len(train_rev):,} | val: {len(val_rev):,} | test: {len(test_rev):,}")

# Verify no product ID overlap
assert len(set(train_rev["parent_asin"]) & set(test_rev["parent_asin"])) == 0, \
    "LEAKAGE: same products in train and test!"
assert len(set(val_rev["parent_asin"])   & set(test_rev["parent_asin"])) == 0, \
    "LEAKAGE: same products in val and test!"

print("✅  No product overlap between splits.")

# Save the splits for re-use across all milestones
splitter.save()
print("Splits frozen and saved to data/splits/splits.json")

# %% [markdown]
# ## 8. Download & Cache Product Images

# %%
downloader = ImageDownloader(max_images=10_000)
meta_with_images = downloader.download(meta)

# Save enriched metadata
meta_with_images.to_parquet(f"../data/{CATEGORY}_meta_with_images.parquet", index=False)
print(f"Metadata with image paths saved.")

# Quick preview
sample_with_img = meta_with_images[meta_with_images["image_path"] != ""].head(6)
from PIL import Image as PILImage

fig, axes = plt.subplots(1, min(6, len(sample_with_img)), figsize=(15, 3))
for ax, (_, row) in zip(axes.flatten(), sample_with_img.iterrows()):
    try:
        img = PILImage.open(row["image_path"])
        ax.imshow(img)
        ax.set_title(row.get("title", row["parent_asin"])[:30], fontsize=7)
        ax.axis("off")
    except Exception:
        ax.axis("off")
plt.suptitle("Sample Product Images", fontsize=12)
plt.tight_layout()
plt.savefig(FIGURES / "sample_images.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 9. Summary

# %%
print_section("EDA Summary")
summary = {
    "Total products"           : len(meta),
    "Total reviews"            : len(reviews),
    "Train products"           : len(splitter.train_ids),
    "Val products"             : len(splitter.val_ids),
    "Test products"            : len(splitter.test_ids),
    "Train reviews"            : len(train_rev),
    "Val reviews"              : len(val_rev),
    "Test reviews"             : len(test_rev),
    "Products with images"     : (meta_with_images["image_path"] != "").sum(),
    "Mean rating"              : round(reviews["rating"].mean(), 3),
    "Positive review fraction" : round((reviews["rating_band"] == 2).mean(), 3),
    "Median price"             : f"${meta['price'].median():.2f}",
    "Missing prices"           : meta["price"].isna().sum(),
}
for k, v in summary.items():
    print(f"  {k:<35} {v}")

print("\n✅  Milestone 0 complete.")
print("    → data/splits/splits.json created (frozen for all milestones)")
print("    → data/images/ populated")
print("    → figures saved to data/figures/")
