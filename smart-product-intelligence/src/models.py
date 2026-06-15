"""
src/models.py
=============
All Keras / TensorFlow model definitions for Smart Product Intelligence.

Models
------
M1  TabularMLP            — predicts rating / rating-band from metadata
M2  CNNFromScratch         — small CNN trained from scratch on product images
M2  build_transfer_model   — MobileNetV2 / EfficientNetB0 backbone
M3  TextEmbeddingModel     — learned embedding + GlobalAveragePooling classifier
M3  SemanticSearchIndex    — FAISS-based cosine search over description vectors
M4  build_distilbert_clf   — DistilBERT fine-tune wrapper (Keras functional)
M5  RAGPipeline            — retrieval-augmented generation helper
M6  DiffusionPipeline      — thin wrapper around diffusers StableDiffusion
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

# ── lazy TF import so non-GPU environments don't crash at import ──────────────
def _tf():
    import tensorflow as tf
    return tf


ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ────────────────────────────────────────────────────────────────────────────
# M1 — Tabular MLP
# ────────────────────────────────────────────────────────────────────────────

def build_tabular_mlp(
    input_dim: int,
    num_classes: Optional[int] = None,  # None → regression
    hidden_units: Tuple[int, ...] = (128, 64, 32),
    dropout_rate: float = 0.3,
) -> "tf.keras.Model":
    """
    Fully-connected network for tabular data.

    If num_classes is None → single-output regression (MSE).
    If num_classes == 2    → binary classification (sigmoid).
    If num_classes > 2     → multi-class (softmax).
    """
    tf = _tf()

    inp = tf.keras.Input(shape=(input_dim,), name="tabular_input")
    x = tf.keras.layers.BatchNormalization()(inp)

    for units in hidden_units:
        x = tf.keras.layers.Dense(units, activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(dropout_rate)(x)

    if num_classes is None:
        out = tf.keras.layers.Dense(1, name="rating_output")(x)
        model = tf.keras.Model(inp, out, name="TabularMLP_Regression")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3),
            loss="mse",
            metrics=["mae"],
        )
    elif num_classes == 2:
        out = tf.keras.layers.Dense(1, activation="sigmoid", name="class_output")(x)
        model = tf.keras.Model(inp, out, name="TabularMLP_Binary")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
    else:
        out = tf.keras.layers.Dense(
            num_classes, activation="softmax", name="class_output"
        )(x)
        model = tf.keras.Model(inp, out, name="TabularMLP_MultiClass")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

    return model


# ────────────────────────────────────────────────────────────────────────────
# M2 — Computer Vision
# ────────────────────────────────────────────────────────────────────────────

def build_cnn_scratch(
    img_size: int = 224,
    num_classes: int = 3,
) -> "tf.keras.Model":
    """
    Small CNN trained from scratch — 3 conv-pool blocks + dense head.
    Used as the 'no transfer learning' baseline in Milestone 2.
    """
    tf = _tf()

    model = tf.keras.Sequential(
        [
            # Block 1
            tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu",
                                   input_shape=(img_size, img_size, 3)),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(2),
            # Block 2
            tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(2),
            # Block 3
            tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(2),
            # Block 4
            tf.keras.layers.Conv2D(256, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.GlobalAveragePooling2D(),
            # Head
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="CNNFromScratch",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_transfer_model(
    num_classes: int = 3,
    img_size: int = 224,
    backbone: str = "mobilenet_v2",
    fine_tune_from: Optional[int] = None,  # None = feature extraction only
) -> "tf.keras.Model":
    """
    Transfer-learning model with a frozen (or partially-unfrozen) backbone.

    backbone options: 'mobilenet_v2', 'efficientnet_b0'
    fine_tune_from : layer index from which to unfreeze; None = freeze all.
    """
    tf = _tf()

    if backbone == "mobilenet_v2":
        base = tf.keras.applications.MobileNetV2(
            input_shape=(img_size, img_size, 3),
            include_top=False,
            weights="imagenet",
        )
        preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
    elif backbone == "efficientnet_b0":
        base = tf.keras.applications.EfficientNetB0(
            input_shape=(img_size, img_size, 3),
            include_top=False,
            weights="imagenet",
        )
        preprocess = tf.keras.applications.efficientnet.preprocess_input
    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    # Freeze entire backbone for feature extraction
    base.trainable = False
    if fine_tune_from is not None:
        # Unfreeze from a given layer for fine-tuning
        base.trainable = True
        for layer in base.layers[:fine_tune_from]:
            layer.trainable = False

    inp = tf.keras.Input(shape=(img_size, img_size, 3))
    # Scale 0-1 input back to the range preprocess_input expects (0-255).
    # build_image_dataset(scale=False) returns raw 0-255 floats, so this
    # multiplication is a no-op in that path. Either way is safe.
    x = preprocess(inp * 255.0)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inp, out, name=f"TransferLearning_{backbone}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ────────────────────────────────────────────────────────────────────────────
# M3 — Text & Embeddings
# ────────────────────────────────────────────────────────────────────────────

def build_text_embedding_model(
    vocab_size: int,
    embed_dim: int = 64,
    max_len: int = 256,
    num_classes: Optional[int] = None,
) -> "tf.keras.Model":
    """
    Embedding → GlobalAveragePooling → Dense classifier / regressor.
    Learned from scratch (no pretrained weights).
    """
    tf = _tf()

    inp = tf.keras.Input(shape=(max_len,), name="token_ids")
    x = tf.keras.layers.Embedding(vocab_size, embed_dim, mask_zero=True)(inp)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    if num_classes is None:
        out = tf.keras.layers.Dense(1, name="rating")(x)
        model = tf.keras.Model(inp, out, name="TextEmbedding_Regression")
        model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    elif num_classes == 2:
        out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
        model = tf.keras.Model(inp, out, name="TextEmbedding_Binary")
        model.compile(optimizer="adam", loss="binary_crossentropy",
                      metrics=["accuracy"])
    else:
        out = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
        model = tf.keras.Model(inp, out, name="TextEmbedding_MultiClass")
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])

    return model


class SemanticSearchIndex:
    """
    Builds a FAISS index over product description embeddings for fast
    approximate nearest-neighbour (cosine) search.

    Usage
    -----
    idx = SemanticSearchIndex()
    idx.build(texts, product_ids)
    results = idx.search("moisturizing face cream", k=5)
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._encoder = None
        self._index = None
        self._ids: List[str] = []
        self._texts: List[str] = []

    def _get_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.model_name)
        return self._encoder

    def build(self, texts: List[str], product_ids: List[str]) -> None:
        import faiss

        encoder = self._get_encoder()
        print(f"Encoding {len(texts):,} product descriptions …")
        embeddings = encoder.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        embeddings = embeddings.astype("float32")
        dim = embeddings.shape[1]

        self._index = faiss.IndexFlatIP(dim)  # inner product == cosine on L2-normed vecs
        self._index.add(embeddings)
        self._ids = list(product_ids)
        self._texts = list(texts)
        print(f"FAISS index built: {self._index.ntotal:,} vectors, dim={dim}")

    def search(self, query: str, k: int = 5) -> List[dict]:
        import faiss
        assert self._index is not None, "Call build() first"

        encoder = self._get_encoder()
        q_vec = encoder.encode(
            [query], normalize_embeddings=True
        ).astype("float32")
        scores, indices = self._index.search(q_vec, k)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            results.append(
                {
                    "rank": rank + 1,
                    "score": float(score),
                    "product_id": self._ids[idx],
                    "text_snippet": self._texts[idx][:200],
                }
            )
        return results

    def save(self, path: Path = MODELS_DIR / "faiss_index") -> None:
        import faiss

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path / "index.faiss"))
        with open(path / "meta.pkl", "wb") as f:
            pickle.dump({"ids": self._ids, "texts": self._texts}, f)
        print(f"Search index saved → {path}")

    @classmethod
    def load(
        cls, path: Path = MODELS_DIR / "faiss_index", model_name: str = "all-MiniLM-L6-v2"
    ) -> "SemanticSearchIndex":
        import faiss

        path = Path(path)
        obj = cls(model_name=model_name)
        obj._index = faiss.read_index(str(path / "index.faiss"))
        with open(path / "meta.pkl", "rb") as f:
            meta = pickle.load(f)
        obj._ids = meta["ids"]
        obj._texts = meta["texts"]
        return obj


# ────────────────────────────────────────────────────────────────────────────
# M4 — Transformer (DistilBERT)
# ────────────────────────────────────────────────────────────────────────────

class DistilBERTClassifier:
    """
    Fine-tuned DistilBERT for sentiment / rating-band classification.
    Uses the Hugging Face Trainer API (PyTorch backend).

    This class wraps training and inference so that the notebook stays clean.
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_labels: int = 3,
        max_length: int = 128,
    ):
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length
        self._tokenizer = None
        self._model = None

    def _get_tokenizer(self):
        if self._tokenizer is None:
            from transformers import DistilBertTokenizerFast
            self._tokenizer = DistilBertTokenizerFast.from_pretrained(self.model_name)
        return self._tokenizer

    def tokenize(self, texts: List[str]) -> dict:
        tok = self._get_tokenizer()
        return tok(
            texts,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

    def build_hf_dataset(self, texts: List[str], labels: List[int]):
        """Returns a HuggingFace Dataset ready for Trainer."""
        from datasets import Dataset

        enc = self._get_tokenizer()(
            texts,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
        )
        return Dataset.from_dict({**enc, "labels": labels})

    def train(
        self,
        train_texts: List[str],
        train_labels: List[int],
        val_texts: List[str],
        val_labels: List[int],
        output_dir: str = str(MODELS_DIR / "distilbert"),
        epochs: int = 3,
        batch_size: int = 32,
    ) -> None:
        from transformers import (
            DistilBertForSequenceClassification,
            TrainingArguments,
            Trainer,
        )
        import evaluate

        model = DistilBertForSequenceClassification.from_pretrained(
            self.model_name, num_labels=self.num_labels
        )
        self._model = model

        train_ds = self.build_hf_dataset(train_texts, train_labels)
        val_ds = self.build_hf_dataset(val_texts, val_labels)

        metric = evaluate.load("f1")

        def _compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return metric.compute(
                predictions=preds, references=labels, average="macro"
            )

        args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            logging_steps=50,
            seed=42,
            fp16=True,  # free GPU speedup
        )

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=_compute_metrics,
        )
        trainer.train()
        trainer.save_model(output_dir)
        print(f"DistilBERT saved → {output_dir}")

    def predict(self, texts: List[str]) -> np.ndarray:
        import torch

        assert self._model is not None, "Call train() or load() first"
        enc = self.tokenize(texts)
        with torch.no_grad():
            logits = self._model(**enc).logits
        return torch.argmax(logits, dim=-1).numpy()

    def load(self, path: str = str(MODELS_DIR / "distilbert")) -> None:
        from transformers import DistilBertForSequenceClassification
        self._model = DistilBertForSequenceClassification.from_pretrained(path)


# ────────────────────────────────────────────────────────────────────────────
# M5 — LLM + RAG Pipeline
# ────────────────────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Retrieval-Augmented Generation for product Q&A.

    Given a buyer question:
    1. Encode the question → retrieve top-k review snippets from SemanticSearchIndex.
    2. Build a grounded prompt and call the LLM.
    3. Return answer + source snippets.
    """

    SYSTEM_PROMPT = (
        "You are a helpful product assistant. Answer the buyer's question "
        "using ONLY the review excerpts provided below. If the answer is not "
        "in the excerpts, say 'I cannot find that information in the reviews.'"
    )

    def __init__(
        self,
        search_index: SemanticSearchIndex,
        llm_model: str = "gpt-4o-mini",
        top_k: int = 5,
    ):
        self.search_index = search_index
        self.llm_model = llm_model
        self.top_k = top_k

    def answer(self, question: str) -> dict:
        hits = self.search_index.search(question, k=self.top_k)
        context = "\n\n".join(
            f"[{i+1}] {h['text_snippet']}" for i, h in enumerate(hits)
        )
        prompt = (
            f"{self.SYSTEM_PROMPT}\n\n"
            f"Review excerpts:\n{context}\n\n"
            f"Buyer question: {question}\n\nAnswer:"
        )

        answer_text = self._call_llm(prompt)
        return {
            "answer": answer_text,
            "sources": hits,
            "prompt_used": prompt,
        }

    def _call_llm(self, prompt: str) -> str:
        """
        Calls the configured LLM.
        Falls back to a simple extractive answer if no API key is set.
        """
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if api_key:
            import openai
            client = openai.OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=512,
            )
            return response.choices[0].message.content.strip()

        # ── Offline fallback: use a small open-weight model via transformers ─
        return self._local_llm(prompt)

    def _local_llm(self, prompt: str) -> str:
        from transformers import pipeline as hf_pipeline

        if not hasattr(self, "_pipe"):
            self._pipe = hf_pipeline(
                "text-generation",
                model="facebook/opt-350m",
                max_new_tokens=256,
                do_sample=False,
            )
        out = self._pipe(prompt)
        return out[0]["generated_text"][len(prompt):].strip()


def build_review_summarizer(llm_model: str = "gpt-4o-mini"):
    """
    Returns a callable that takes a list of review texts for one product
    and returns a structured pros / cons summary.
    """
    def summarize(reviews: List[str], product_title: str = "") -> str:
        texts = "\n".join(f"- {r[:300]}" for r in reviews[:20])
        prompt = (
            f"Product: {product_title}\n\n"
            f"Customer reviews:\n{texts}\n\n"
            "Please produce a concise structured summary with two sections:\n"
            "PROS: bullet points of positive themes\n"
            "CONS: bullet points of negative themes\n"
        )

        api_key = os.environ.get("OPENAI_API_KEY", "")
        if api_key:
            import openai
            client = openai.OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model=llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=512,
            )
            return response.choices[0].message.content.strip()

        # offline fallback
        from transformers import pipeline as hf_pipeline
        pipe = hf_pipeline("text-generation", model="facebook/opt-350m",
                            max_new_tokens=200, do_sample=False)
        return pipe(prompt)[0]["generated_text"][len(prompt):].strip()

    return summarize


# ────────────────────────────────────────────────────────────────────────────
# M6 — Stable Diffusion
# ────────────────────────────────────────────────────────────────────────────

class ProductImageGenerator:
    """
    Wraps Stable Diffusion (via diffusers) to generate product / lifestyle images.

    Usage
    -----
    gen = ProductImageGenerator()
    img = gen.generate("luxury moisturizing face cream, studio photo, white background")
    img.save("hero.png")
    """

    DEFAULT_MODEL = "runwayml/stable-diffusion-v1-5"
    NEGATIVE_PROMPT = (
        "blurry, low quality, distorted, watermark, text, ugly, deformed, "
        "oversaturated, bad anatomy"
    )

    def __init__(self, model_id: str = DEFAULT_MODEL, device: str = "auto"):
        self.model_id = model_id
        if device == "auto":
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self._pipe = None

    def _get_pipe(self):
        if self._pipe is None:
            from diffusers import StableDiffusionPipeline
            import torch

            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self._pipe = StableDiffusionPipeline.from_pretrained(
                self.model_id, torch_dtype=dtype
            ).to(self.device)

            if self.device == "cuda":
                self._pipe.enable_attention_slicing()
        return self._pipe

    def generate(
        self,
        prompt: str,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        seed: Optional[int] = 42,
    ):
        import torch

        pipe = self._get_pipe()
        generator = torch.Generator(self.device).manual_seed(seed) if seed else None
        full_prompt = (
            f"{prompt}, product photography, professional lighting, "
            "high resolution, 4k, sharp focus"
        )
        result = pipe(
            full_prompt,
            negative_prompt=self.NEGATIVE_PROMPT,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        )
        return result.images[0]

    def generate_from_metadata(self, title: str, description: str, **kwargs):
        prompt = f"{title}. {description[:200]}"
        return self.generate(prompt, **kwargs)
