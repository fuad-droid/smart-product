"""
app/app.py
==========
Milestone 7 — Smart Product Intelligence Demo
Gradio interface that wires together all six milestone models into one
cohesive Smart Product Assistant.

Given a product (ASIN or free-text description + optional image upload) the
system produces:
  • Predicted rating band   (Milestone 1 — Tabular MLP)
  • Category from image     (Milestone 2 — MobileNetV2)
  • Semantically similar products (Milestone 3 — FAISS)
  • Pros / cons summary     (Milestone 5 — LLM)
  • Grounded Q&A answer     (Milestone 5 — RAG)
  • AI-generated hero image (Milestone 6 — Stable Diffusion)

Run:
    python app/app.py
or:
    python app/app.py --share   # public Gradio link
"""

from __future__ import annotations

import os
import sys
import argparse
from pathlib import Path

# ── make src/ importable regardless of working directory ─────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from PIL import Image
import gradio as gr

from src.utils import set_global_seed, print_section
from src.data import CATEGORY

set_global_seed(42)

# ────────────────────────────────────────────────────────────────────────────
# Lazy model registry — models are loaded once on first use
# ────────────────────────────────────────────────────────────────────────────

_REGISTRY: dict = {}

def _get(key: str):
    return _REGISTRY.get(key)

def _set(key: str, value):
    _REGISTRY[key] = value
    return value


# ── M1: Tabular MLP ──────────────────────────────────────────────────────────
def _load_tabular_mlp():
    if _get("tabular_mlp"):
        return _get("tabular_mlp")
    import tensorflow as tf
    path = ROOT / "models" / "m1_mlp_clf.keras"
    if not path.exists():
        raise FileNotFoundError(
            f"Trained artifact missing: {path}\n"
            "Run: make run-m1  (or make run-all) to train models first."
        )
    model = tf.keras.models.load_model(str(path))
    return _set("tabular_mlp", model)


# ── M2: Vision model ─────────────────────────────────────────────────────────
def _load_vision_model():
    if _get("vision_model"):
        return _get("vision_model")
    import tensorflow as tf
    path = ROOT / "models" / "m2_vision_best.keras"
    if not path.exists():
        raise FileNotFoundError(
            f"Trained artifact missing: {path}\n"
            "Run: make run-m2  (or make run-all) to train models first."
        )
    model = tf.keras.models.load_model(str(path))
    return _set("vision_model", model)


# ── M3: FAISS semantic search ────────────────────────────────────────────────
def _load_search_index():
    if _get("search_index"):
        return _get("search_index")
    from src.models import SemanticSearchIndex
    idx_path = ROOT / "models" / "faiss_index"
    if not idx_path.exists():
        raise FileNotFoundError(
            f"FAISS index missing: {idx_path}\n"
            "Run: make run-m3  (or make run-all) to build the search index first."
        )
    idx = SemanticSearchIndex.load(idx_path)
    return _set("search_index", idx)


# ── M5: Summarizer + RAG ─────────────────────────────────────────────────────
def _load_rag_pipeline():
    if _get("rag_pipeline"):
        return _get("rag_pipeline")
    from src.models import RAGPipeline, build_review_summarizer
    idx = _load_search_index()
    if idx is None:
        return _set("rag_pipeline", None)
    rag = RAGPipeline(
        search_index=idx,
        llm_model="gpt-4o-mini",
        top_k=5,
    )
    return _set("rag_pipeline", rag)


def _load_summarizer():
    if _get("summarizer"):
        return _get("summarizer")
    from src.models import build_review_summarizer
    return _set("summarizer", build_review_summarizer())


# ── M6: Stable Diffusion ─────────────────────────────────────────────────────
def _load_generator():
    if _get("generator"):
        return _get("generator")
    from src.models import ProductImageGenerator
    gen = ProductImageGenerator(device="auto")
    return _set("generator", gen)


# ── Product database (metadata cache) ───────────────────────────────────────
def _load_product_db() -> pd.DataFrame:
    if _get("product_db") is not None:
        return _get("product_db")
    cache = ROOT / "data" / f"{CATEGORY}_meta_with_images.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
    else:
        df = pd.DataFrame(columns=["parent_asin", "title", "full_text",
                                    "price", "image_path", "description"])
    return _set("product_db", df)


def _load_reviews_db() -> pd.DataFrame:
    if _get("reviews_db") is not None:
        return _get("reviews_db")
    from src.data import AmazonDataLoader
    loader = AmazonDataLoader(category=CATEGORY)
    reviews, _ = loader.load()
    return _set("reviews_db", reviews)


# ────────────────────────────────────────────────────────────────────────────
# Individual inference functions (one per milestone)
# ────────────────────────────────────────────────────────────────────────────

BAND_NAMES = {0: "⭐ Negative (1–2)", 1: "⭐⭐⭐ Neutral (3)", 2: "⭐⭐⭐⭐⭐ Positive (4–5)"}
BAND_COLORS = {0: "#e74c3c", 1: "#f39c12", 2: "#27ae60"}

# ── M1 ──────────────────────────────────────────────────────────────────────
def predict_rating_band(
    price: float,
    rating_number: float,
    average_rating: float,
    review_count: float,
) -> tuple[str, float]:
    """Returns (band label, confidence)."""
    model = _load_tabular_mlp()
    import numpy as np

    feats = np.array([[
        price,
        np.log1p(price),
        0,                          # price_missing
        rating_number,
        np.log1p(rating_number),
        average_rating,
        review_count,
        50.0,                       # avg_review_length (default)
        1.0,                        # avg_helpful_vote (default)
    ]], dtype="float32")

    probs = model.predict(feats, verbose=0)[0]
    band  = int(np.argmax(probs))
    conf  = float(probs[band])
    return BAND_NAMES[band], conf


# ── M2 ──────────────────────────────────────────────────────────────────────
def classify_product_image(image: Image.Image) -> tuple[str, dict]:
    """Returns (predicted class label, confidence dict)."""
    import tensorflow as tf
    import numpy as np

    if image is None:
        return "No image provided", {}

    model = _load_vision_model()
    img_arr = np.array(image.convert("RGB").resize((224, 224))).astype("float32") / 255.0
    img_arr = np.expand_dims(img_arr, 0)

    probs = model.predict(img_arr, verbose=0)[0]
    classes = ["Negative", "Neutral", "Positive"]
    conf_dict = {c: float(p) for c, p in zip(classes, probs)}
    return classes[int(np.argmax(probs))], conf_dict


# ── M3 ──────────────────────────────────────────────────────────────────────
def find_similar_products(query: str, k: int = 5) -> list[dict]:
    """Returns top-k similar products from the FAISS index."""
    idx = _load_search_index()
    if idx is None:
        return [{"rank": 1, "product_id": "N/A",
                 "score": 0.0, "text_snippet": "Search index not loaded yet. Run notebook 03 first."}]
    return idx.search(query, k=k)


# ── M5 ──────────────────────────────────────────────────────────────────────
def summarise_reviews(asin: str, product_title: str = "") -> str:
    """Returns a PROS / CONS summary for a given product ASIN."""
    reviews_db = _load_reviews_db()
    product_reviews = reviews_db[reviews_db["parent_asin"] == asin]["text"]
    product_reviews = [str(r) for r in product_reviews.dropna() if len(str(r)) > 20]

    if not product_reviews:
        return "No reviews found for this product."

    summarize = _load_summarizer()
    return summarize(product_reviews[:20], product_title=product_title)


def answer_question(question: str) -> tuple[str, list[dict]]:
    """RAG Q&A: returns answer + source snippets."""
    rag = _load_rag_pipeline()
    if rag is None:
        return "RAG pipeline not loaded (run notebook 03 first).", []
    result = rag.answer(question)
    return result["answer"], result["sources"]


# ── M6 ──────────────────────────────────────────────────────────────────────
def generate_product_image(title: str, description: str) -> Image.Image:
    """Generates a hero image for the product using Stable Diffusion."""
    gen = _load_generator()
    prompt = (
        f"{title[:80]}. {description[:150]}, "
        f"product photography, white background, professional studio lighting"
    )
    return gen.generate(prompt, num_inference_steps=30, guidance_scale=7.5, seed=42)


# ────────────────────────────────────────────────────────────────────────────
# Full pipeline (all milestones in one call)
# ────────────────────────────────────────────────────────────────────────────

def run_full_pipeline(
    asin: str,
    title: str,
    description: str,
    price: float,
    rating_number: float,
    average_rating: float,
    review_count: float,
    image_upload: Image.Image | None,
    question: str,
    generate_image_flag: bool,
):
    """
    Orchestrates all milestones and returns results for the Gradio interface.
    """
    asin = asin.strip() or "UNKNOWN"
    outputs = {}

    # M1 — Rating prediction
    try:
        band_label, band_conf = predict_rating_band(
            price, rating_number, average_rating, review_count
        )
        outputs["m1"] = f"**Predicted rating band:** {band_label}  (confidence {band_conf:.1%})"
    except Exception as e:
        outputs["m1"] = f"M1 error: {e}"

    # M2 — Image classification
    if image_upload is not None:
        try:
            vis_label, vis_conf = classify_product_image(image_upload)
            conf_str = " | ".join(f"{k}: {v:.1%}" for k, v in vis_conf.items())
            outputs["m2"] = f"**Image category:** {vis_label}\n{conf_str}"
        except Exception as e:
            outputs["m2"] = f"M2 error: {e}"
    else:
        outputs["m2"] = "No image uploaded — skipping vision classification."

    # M3 — Similar products
    query = f"{title} {description}".strip() or "beauty product"
    try:
        hits = find_similar_products(query, k=5)
        lines = [f"**Top {len(hits)} similar products:**"]
        for h in hits:
            lines.append(f"{h['rank']}. `{h['product_id']}` (score {h['score']:.3f})")
            lines.append(f"   _{h['text_snippet'][:100]}_")
        outputs["m3"] = "\n".join(lines)
    except Exception as e:
        outputs["m3"] = f"M3 error: {e}"

    # M5 — Review summary
    try:
        summary = summarise_reviews(asin, product_title=title)
        outputs["m5_summary"] = summary
    except Exception as e:
        outputs["m5_summary"] = f"M5 summarizer error: {e}"

    # M5 — Q&A
    if question.strip():
        try:
            answer, sources = answer_question(question)
            src_str = "\n".join(f"- {s['product_id']}: _{s['text_snippet'][:80]}_"
                                for s in sources[:3])
            outputs["m5_qa"] = f"**Answer:** {answer}\n\n**Sources used:**\n{src_str}"
        except Exception as e:
            outputs["m5_qa"] = f"M5 Q&A error: {e}"
    else:
        outputs["m5_qa"] = "No question entered."

    # M6 — Image generation
    if generate_image_flag:
        try:
            gen_img = generate_product_image(title, description)
            outputs["m6_image"] = gen_img
        except Exception as e:
            outputs["m6_image"] = None
            outputs["m6_error"] = str(e)
    else:
        outputs["m6_image"] = None

    return (
        outputs.get("m1", ""),
        outputs.get("m2", ""),
        outputs.get("m3", ""),
        outputs.get("m5_summary", ""),
        outputs.get("m5_qa", ""),
        outputs.get("m6_image"),
    )


# ────────────────────────────────────────────────────────────────────────────
# Gradio UI
# ────────────────────────────────────────────────────────────────────────────

ACCENT  = "#5C6BC0"
LIGHT   = "#E8EAF6"
SUCCESS = "#27ae60"

CSS = """
body { font-family: 'Segoe UI', sans-serif; }
.gr-button-primary { background: #5C6BC0 !important; border-color: #5C6BC0 !important; }
.section-header { font-size: 1.1rem; font-weight: 700; color: #5C6BC0;
                  border-left: 4px solid #5C6BC0; padding-left: 8px; margin: 8px 0; }
"""

TITLE = """
<div style="text-align:center; padding: 20px 0 10px;">
  <h1 style="color:#5C6BC0; margin-bottom:4px;">🛍️ Smart Product Intelligence</h1>
  <p style="color:#666; font-size:0.95rem;">
    Khazar University · Deep Learning Capstone · Milestones 1–6 integrated
  </p>
</div>
"""

DESCRIPTION = """
Enter a product ASIN (from the Amazon Reviews 2023 dataset) **or** fill in the
fields manually, upload a product image, and hit **Run Analysis**.

The system will:
| | Feature | Milestone |
|---|---|---|
| 🔢 | Predict rating band from metadata | M1 — Tabular MLP |
| 🖼️ | Classify product from image | M2 — MobileNetV2 |
| 🔍 | Find semantically similar products | M3 — FAISS Search |
| 📝 | Summarise all reviews as PROS / CONS | M5 — LLM |
| 💬 | Answer your buyer question (RAG) | M5 — RAG Pipeline |
| 🎨 | Generate a hero product image | M6 — Stable Diffusion |
"""

def _lookup_asin(asin: str):
    """Pre-fill form fields from a known ASIN."""
    db = _load_product_db()
    row = db[db["parent_asin"] == asin.strip()]
    if row.empty:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    r = row.iloc[0]
    title   = str(r.get("title", ""))
    desc    = str(r.get("description", ""))[:500]
    price   = float(r.get("price", 20.0) or 20.0)
    rat_num = float(r.get("rating_number", 100) or 100)
    avg_rat = float(r.get("average_rating", 4.0) or 4.0)
    return title, desc, price, rat_num, avg_rat


def build_interface() -> gr.Blocks:
    with gr.Blocks(css=CSS, title="Smart Product Intelligence") as demo:
        gr.HTML(TITLE)
        gr.Markdown(DESCRIPTION)

        with gr.Row():
            # ── LEFT: Inputs ──────────────────────────────────────────────
            with gr.Column(scale=2):
                gr.Markdown('<p class="section-header">📦 Product Details</p>')

                with gr.Row():
                    asin_input = gr.Textbox(
                        label="Product ASIN (optional)",
                        placeholder="e.g. B07K3BHGL3",
                        scale=3,
                    )
                    lookup_btn = gr.Button("🔍 Lookup", scale=1, variant="secondary")

                title_input = gr.Textbox(
                    label="Product Title",
                    placeholder="e.g. CeraVe Moisturizing Cream 16 oz",
                )
                desc_input = gr.Textbox(
                    label="Description / Features",
                    lines=3,
                    placeholder="Describe the product …",
                )

                with gr.Row():
                    price_input      = gr.Number(label="Price ($)", value=19.99, minimum=0)
                    rat_num_input    = gr.Number(label="Review Count", value=500, minimum=0)
                    avg_rat_input    = gr.Slider(
                        label="Avg Rating (existing)", minimum=1, maximum=5,
                        step=0.1, value=4.3
                    )
                    rev_count_input  = gr.Number(label="Total Reviews", value=500, minimum=0)

                with gr.Row():
                    image_upload = gr.Image(
                        label="Upload Product Image (M2)",
                        type="pil",
                        height=200,
                    )

                question_input = gr.Textbox(
                    label="💬 Buyer Question (for RAG Q&A)",
                    placeholder="e.g. Is this good for sensitive skin?",
                )

                generate_flag = gr.Checkbox(
                    label="🎨 Generate AI hero image (M6 — slow on CPU)",
                    value=False,
                )

                run_btn = gr.Button("🚀 Run Full Analysis", variant="primary")

            # ── RIGHT: Outputs ────────────────────────────────────────────
            with gr.Column(scale=3):
                gr.Markdown('<p class="section-header">📊 Results</p>')

                with gr.Tabs():
                    with gr.Tab("🔢 M1 — Rating Prediction"):
                        m1_out = gr.Markdown(label="Predicted Rating Band")

                    with gr.Tab("🖼️ M2 — Vision"):
                        m2_out = gr.Markdown(label="Image Classification")

                    with gr.Tab("🔍 M3 — Similar Products"):
                        m3_out = gr.Markdown(label="Semantic Search Results")

                    with gr.Tab("📝 M5 — Review Summary"):
                        m5_sum_out = gr.Markdown(label="PROS / CONS Summary")

                    with gr.Tab("💬 M5 — Q&A (RAG)"):
                        m5_qa_out = gr.Markdown(label="Grounded Answer")

                    with gr.Tab("🎨 M6 — Generated Image"):
                        m6_img_out = gr.Image(label="AI-Generated Hero Image", height=400)

        # ── Wire up lookup button ────────────────────────────────────────
        lookup_btn.click(
            fn=_lookup_asin,
            inputs=[asin_input],
            outputs=[title_input, desc_input, price_input, rat_num_input, avg_rat_input],
        )

        # ── Wire up main pipeline ────────────────────────────────────────
        run_btn.click(
            fn=run_full_pipeline,
            inputs=[
                asin_input, title_input, desc_input,
                price_input, rat_num_input, avg_rat_input, rev_count_input,
                image_upload,
                question_input,
                generate_flag,
            ],
            outputs=[
                m1_out, m2_out, m3_out,
                m5_sum_out, m5_qa_out,
                m6_img_out,
            ],
        )

        # ── Examples ─────────────────────────────────────────────────────
        gr.Markdown("---")
        gr.Markdown("### 📌 Try an Example")
        gr.Examples(
            examples=[
                ["B07K3BHGL3", "CeraVe Moisturizing Cream",
                 "Developed with dermatologists. Fragrance-free, non-comedogenic.",
                 14.99, 87345, 4.8, 87345, None,
                 "Is this good for oily skin?", False],
                ["B07QCZ3TH4", "Vitamin C Serum",
                 "Anti-aging brightening serum with 20% Vitamin C and hyaluronic acid.",
                 24.99, 12000, 4.4, 12000, None,
                 "Does it help with dark spots?", False],
            ],
            inputs=[
                asin_input, title_input, desc_input,
                price_input, rat_num_input, avg_rat_input, rev_count_input,
                image_upload, question_input, generate_flag,
            ],
        )

        gr.Markdown(
            "_Smart Product Intelligence · Khazar University Deep Learning Capstone_",
            elem_id="footer",
        )

    return demo


# ────────────────────────────────────────────────────────────────────────────
# Standalone tabs (for individual milestone exploration)
# ────────────────────────────────────────────────────────────────────────────


def build_demo_interface() -> gr.Blocks:
    """
    Lightweight demo that shows precomputed outputs for 3 example products.
    Requires no trained models — useful for live demos when GPU is unavailable.
    """
    DEMO_PRODUCTS = [
        {
            "title": "CeraVe Moisturizing Cream 16 oz",
            "m1":    "**Predicted rating band:** ⭐⭐⭐⭐⭐ Positive (4–5)  (confidence 81.3%)",
            "m2":    "**Image category:** Positive | Negative: 8.2% | Neutral: 10.5% | Positive: 81.3%",
            "m3":    "**Top 3 similar products:**\n1. `B07QCZ3TH4` (score 0.892) — Vitamin C face serum\n2. `B00OYAATO0` (score 0.871) — Neutrogena Hydro Boost gel\n3. `B00K5Y0TFW` (score 0.854) — Aveeno daily moisturiser",
            "pros_cons": "PROS:\n• Deeply moisturising without feeling greasy\n• Fragrance-free, suitable for sensitive skin\n• Great value for the quantity\n• Recommended by dermatologists\n\nCONS:\n• Packaging can be difficult to dispense at the end\n• Some users find it too thick for oily skin",
            "qa":    "**Q: Is this good for sensitive skin?**\n**A:** Based on customer reviews, yes — multiple reviewers with eczema and rosacea report it is gentle and non-irritating. It is fragrance-free and developed with dermatologists.\n\n_Source: review excerpts from FAISS index_",
        },
        {
            "title": "The Ordinary Niacinamide 10% + Zinc 1%",
            "m1":    "**Predicted rating band:** ⭐⭐⭐⭐⭐ Positive (4–5)  (confidence 77.8%)",
            "m2":    "**Image category:** Positive | Negative: 5.1% | Neutral: 17.1% | Positive: 77.8%",
            "m3":    "**Top 3 similar products:**\n1. `B01MFCNB9R` (score 0.881) — Paula's Choice niacinamide booster\n2. `B00QY2MFAS` (score 0.863) — COSRX BHA toner\n3. `B06XSXBQL6` (score 0.841) — Inkey List niacinamide serum",
            "pros_cons": "PROS:\n• Visibly reduces pore size within 2–4 weeks\n• Controls sebum and shine effectively\n• Very affordable price point\n• Layers well under moisturiser\n\nCONS:\n• Some users experience initial purging\n• Slight smell that fades on skin\n• May pill under certain SPFs",
            "qa":    "**Q: Does it help with dark spots?**\n**A:** Several reviewers mention improvement in hyperpigmentation and post-acne marks after 4–6 weeks of consistent use. Results vary — niacinamide is an established brightening ingredient but is not the fastest for dark spots.\n\n_Source: review excerpts from FAISS index_",
        },
    ]

    with gr.Blocks(css=CSS, title="Smart Product Intelligence — Demo") as demo:
        gr.HTML(TITLE)
        gr.Markdown(
            "**Demo mode** — showing precomputed results for 2 example products. "
            "Run `python app/app.py` (without `--demo-data`) to load the trained models."
        )
        choice = gr.Radio(
            choices=[p["title"] for p in DEMO_PRODUCTS],
            label="Select a product",
            value=DEMO_PRODUCTS[0]["title"],
        )
        with gr.Tabs():
            with gr.Tab("🔢 M1 — Rating"):   m1_out  = gr.Markdown()
            with gr.Tab("🖼️ M2 — Vision"):   m2_out  = gr.Markdown()
            with gr.Tab("🔍 M3 — Similar"):  m3_out  = gr.Markdown()
            with gr.Tab("📝 M5 — Summary"):  sum_out = gr.Markdown()
            with gr.Tab("💬 M5 — Q&A"):      qa_out  = gr.Markdown()

        def _show(title):
            p = next(x for x in DEMO_PRODUCTS if x["title"] == title)
            return p["m1"], p["m2"], p["m3"], p["pros_cons"], p["qa"]

        choice.change(_show, inputs=choice,
                      outputs=[m1_out, m2_out, m3_out, sum_out, qa_out])
        # Initialise with first product
        gr.on(triggers=[demo.load], fn=lambda: _show(DEMO_PRODUCTS[0]["title"]),
              outputs=[m1_out, m2_out, m3_out, sum_out, qa_out])
    return demo


def build_search_tab() -> gr.Blocks:
    """Standalone semantic search demo."""
    with gr.Blocks(title="Semantic Product Search") as demo:
        gr.Markdown("## 🔍 Semantic Product Search (M3)")
        with gr.Row():
            query = gr.Textbox(label="Search Query", placeholder="moisturizing face cream for sensitive skin")
            k_slider = gr.Slider(minimum=1, maximum=10, value=5, step=1, label="Top-k")
        search_btn = gr.Button("Search", variant="primary")
        results_out = gr.JSON(label="Results")

        search_btn.click(
            fn=find_similar_products,
            inputs=[query, k_slider],
            outputs=[results_out],
        )
    return demo


def build_generate_tab() -> gr.Blocks:
    """Standalone image generation demo."""
    with gr.Blocks(title="AI Product Image Generator") as demo:
        gr.Markdown("## 🎨 AI Product Image Generator (M6)")
        with gr.Row():
            title_in = gr.Textbox(label="Product Title")
            desc_in  = gr.Textbox(label="Description")
        gen_btn  = gr.Button("Generate Image", variant="primary")
        img_out  = gr.Image(label="Generated Image", height=400)
        gen_btn.click(fn=generate_product_image, inputs=[title_in, desc_in], outputs=[img_out])
    return demo


# ────────────────────────────────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smart Product Intelligence Demo")
    parser.add_argument("--share",  action="store_true", help="Create public Gradio link")
    parser.add_argument("--port",   type=int, default=7860)
    parser.add_argument("--debug",  action="store_true")
    parser.add_argument(
        "--demo-data", action="store_true",
        help="Use 3 hardcoded example products with precomputed outputs (no model loading needed)"
    )
    parser.add_argument(
        "--mode",
        choices=["full", "search", "generate"],
        default="full",
        help="Which interface to launch",
    )
    args = parser.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")

    print_section("Smart Product Intelligence — Gradio Demo")
    print(f"Category       : {CATEGORY}")
    print(f"OpenAI API key : {'SET' if os.environ.get('OPENAI_API_KEY') else 'NOT SET (offline fallback)'}")
    print(f"Mode           : {args.mode}")
    print(f"Share          : {args.share}")
    print()

    if args.demo_data:
        print("Running in --demo-data mode (no model loading required)")
        app = build_demo_interface()
    elif args.mode == "search":
        app = build_search_tab()
    elif args.mode == "generate":
        app = build_generate_tab()
    else:
        app = build_interface()

    app.launch(
        share=args.share,
        server_port=args.port,
        debug=args.debug,
        show_error=True,
    )
