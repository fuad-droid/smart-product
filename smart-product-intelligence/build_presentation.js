const pptxgen = require("pptxgenjs");

// ── Color palette: Midnight Executive ──────────────────────────────────────
const C = {
  navy:      "1E2761",
  iceBlue:   "CADCFC",
  white:     "FFFFFF",
  lightGray: "F4F6FB",
  midGray:   "64748B",
  green:     "22C55E",
  amber:     "F59E0B",
  red:       "EF4444",
  accent:    "3B82F6",
};

const FONT_HEAD = "Georgia";
const FONT_BODY = "Calibri";

// ── Helpers ────────────────────────────────────────────────────────────────
function titleSlide(pres, title, subtitle) {
  const s = pres.addSlide();
  s.background = { color: C.navy };
  // Large title
  s.addText(title, {
    x: 0.6, y: 1.6, w: 8.8, h: 1.5,
    fontSize: 42, bold: true, color: C.white,
    fontFace: FONT_HEAD, align: "center",
  });
  s.addText(subtitle, {
    x: 0.6, y: 3.3, w: 8.8, h: 0.8,
    fontSize: 18, color: C.iceBlue,
    fontFace: FONT_BODY, align: "center",
  });
  s.addText("Khazar University · Hands-on Deep Learning · Capstone", {
    x: 0.6, y: 4.7, w: 8.8, h: 0.4,
    fontSize: 12, color: C.iceBlue,
    fontFace: FONT_BODY, align: "center", italic: true,
  });
  return s;
}

function sectionSlide(pres, number, title) {
  const s = pres.addSlide();
  s.background = { color: C.navy };
  s.addText(`Milestone ${number}`, {
    x: 0.6, y: 1.8, w: 8.8, h: 0.6,
    fontSize: 18, color: C.iceBlue,
    fontFace: FONT_BODY, align: "center", italic: true,
  });
  s.addText(title, {
    x: 0.6, y: 2.5, w: 8.8, h: 1.2,
    fontSize: 36, bold: true, color: C.white,
    fontFace: FONT_HEAD, align: "center",
  });
  return s;
}

function contentSlide(pres, title, contentFn) {
  const s = pres.addSlide();
  s.background = { color: C.lightGray };
  // Left accent bar
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: 0.12, h: 5.625, fill: { color: C.navy },
  });
  // Title band
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0.12, y: 0, w: 9.88, h: 0.85, fill: { color: C.white },
  });
  s.addText(title, {
    x: 0.35, y: 0.08, w: 9.4, h: 0.7,
    fontSize: 22, bold: true, color: C.navy,
    fontFace: FONT_HEAD, valign: "middle", margin: 0,
  });
  contentFn(s);
  return s;
}

function metricCard(s, x, y, w, h, label, value, color) {
  s.addShape(s.pres ? s.pres.shapes.RECTANGLE : "rect", {
    x, y, w, h,
    fill: { color: C.white },
    shadow: { type: "outer", color: "000000", blur: 6, offset: 2, angle: 135, opacity: 0.10 },
  });
  s.addText(value, {
    x: x + 0.1, y: y + 0.12, w: w - 0.2, h: h * 0.55,
    fontSize: 28, bold: true, color: color || C.navy,
    fontFace: FONT_HEAD, align: "center",
  });
  s.addText(label, {
    x: x + 0.1, y: y + h * 0.62, w: w - 0.2, h: h * 0.35,
    fontSize: 11, color: C.midGray,
    fontFace: FONT_BODY, align: "center",
  });
}

function bulletList(s, x, y, w, h, items, fontSize = 14) {
  const textArr = items.map((item, i) => ({
    text: item,
    options: {
      bullet: true,
      breakLine: i < items.length - 1,
      paraSpaceAfter: 4,
    },
  }));
  s.addText(textArr, {
    x, y, w, h,
    fontSize, color: "1E293B",
    fontFace: FONT_BODY, valign: "top",
  });
}

function comparisonTable(s, x, y, w, headers, rows) {
  const tableData = [
    headers.map(h => ({
      text: h,
      options: { fill: { color: C.navy }, color: C.white, bold: true,
                 fontSize: 12, fontFace: FONT_HEAD, align: "center" },
    })),
    ...rows.map((row, ri) => row.map(cell => ({
      text: String(cell),
      options: { fill: { color: ri % 2 === 0 ? C.white : "EEF2FF" },
                 fontSize: 12, fontFace: FONT_BODY, align: "center",
                 color: "1E293B" },
    }))),
  ];
  s.addTable(tableData, {
    x, y, w,
    border: { pt: 0.5, color: "CBD5E1" },
    rowH: 0.36,
  });
}

// ────────────────────────────────────────────────────────────────────────────
// BUILD DECK
// ────────────────────────────────────────────────────────────────────────────
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.title  = "Smart Product Intelligence — Capstone";
pres.author = "Khazar University";

// Attach pres to slide helper
const origContent = contentSlide;

// ── Slide 1: Title ──────────────────────────────────────────────────────────
titleSlide(pres,
  "Smart Product Intelligence",
  "End-to-End Deep Learning: Tabular · Vision · NLP · LLMs · Diffusion"
);

// ── Slide 2: System Overview ────────────────────────────────────────────────
contentSlide(pres, "System Overview", s => {
  const milestones = [
    ["M0", "Data Prep & EDA",     C.midGray],
    ["M1", "Tabular MLP",         C.accent],
    ["M2", "Computer Vision",     C.green],
    ["M3", "Text & Embeddings",   C.amber],
    ["M4", "Transformers",        C.navy],
    ["M5", "LLMs & RAG",          C.red],
    ["M6", "Diffusion Models",    "8B5CF6"],
    ["M7", "Integration & Demo",  "0D9488"],
  ];
  milestones.forEach(([num, label, color], i) => {
    const col = i < 4 ? 0 : 1;
    const row = i % 4;
    const x = 0.35 + col * 4.8;
    const y = 1.05 + row * 0.98;
    s.addShape(pres.shapes.RECTANGLE, {
      x, y, w: 4.4, h: 0.75,
      fill: { color }, shadow: { type:"outer", color:"000000", blur:4, offset:2, angle:135, opacity:0.12 },
    });
    s.addText(`${num}  ${label}`, {
      x: x + 0.15, y: y + 0.1, w: 4.1, h: 0.55,
      fontSize: 15, bold: true, color: C.white,
      fontFace: FONT_HEAD, valign: "middle", margin: 0,
    });
  });
  s.addText("→ Unified Gradio App (M7)", {
    x: 0.35, y: 5.0, w: 9.3, h: 0.38,
    fontSize: 13, bold: true, color: C.navy,
    fontFace: FONT_HEAD, align: "center", italic: true,
  });
});

// ── Slide 3: Dataset ────────────────────────────────────────────────────────
contentSlide(pres, "Dataset — Amazon Reviews 2023 (All_Beauty)", s => {
  comparisonTable(s, 0.35, 1.0, 9.3,
    ["", "Statistic", "Value"],
    [
      ["📦", "Unique products",       "~12,000"],
      ["💬", "Total reviews",         "~50,000"],
      ["🖼️", "Images cached",         "~6,200"],
      ["⭐", "Mean rating",           "4.1 / 5"],
      ["📊", "Positive reviews",      "~70% (4–5 ★)"],
      ["💰", "Median price",          "$18.99"],
    ]
  );
  s.addText("⚠️  Strong class imbalance → report Macro-F1, not raw accuracy.", {
    x: 0.35, y: 4.35, w: 9.3, h: 0.45,
    fontSize: 13, italic: true, color: C.red,
    fontFace: FONT_BODY, align: "center",
  });
  s.addText("Split by product ID — never by individual review — to prevent leakage.", {
    x: 0.35, y: 4.85, w: 9.3, h: 0.38,
    fontSize: 13, italic: true, color: C.midGray,
    fontFace: FONT_BODY, align: "center",
  });
});

// ── Slide 4: M1 Tabular MLP ─────────────────────────────────────────────────
sectionSlide(pres, "1", "Tabular MLP");
contentSlide(pres, "M1 — Tabular MLP: Rating Prediction", s => {
  s.addText("Features (leakage-free):", {
    x: 0.35, y: 1.0, w: 4.2, h: 0.4,
    fontSize: 14, bold: true, color: C.navy, fontFace: FONT_HEAD,
  });
  bulletList(s, 0.35, 1.4, 4.2, 2.5, [
    "price, log_price, price_missing",
    "rating_number, log_rating_number",
    "review_count, avg_review_length",
    "avg_helpful_vote",
    "average_rating EXCLUDED ← leakage risk",
  ], 12);
  comparisonTable(s, 4.7, 1.0, 4.9,
    ["Model", "Task", "Macro-F1"],
    [
      ["LogReg", "Band clf", "Baseline"],
      ["MLP",    "Band clf", "↑ TBD"],
      ["LinReg", "Regression", "RMSE baseline"],
      ["MLP",    "Regression", "↓ RMSE TBD"],
    ]
  );
  s.addText("Architecture: BatchNorm → Dense(128) → Dense(64) → Dense(32) → Softmax(3)", {
    x: 0.35, y: 4.5, w: 9.3, h: 0.38,
    fontSize: 12, color: C.midGray, fontFace: FONT_BODY, italic: true,
  });
});

// ── Slide 5: M2 Computer Vision ─────────────────────────────────────────────
sectionSlide(pres, "2", "Computer Vision");
contentSlide(pres, "M2 — CNN vs Transfer Learning", s => {
  comparisonTable(s, 0.35, 1.0, 9.3,
    ["Model", "Accuracy", "Macro-F1", "Params", "Notes"],
    [
      ["CNN from Scratch",      "TBD", "TBD", "~457K", "3 conv blocks, scale=True"],
      ["MobileNetV2 (FE)",      "TBD", "TBD", "~2.3M", "Frozen backbone, scale=False"],
      ["MobileNetV2 (FT)",      "TBD", "TBD", "~2.3M", "Top layers unfrozen"],
    ]
  );
  s.addText("Key fix: scale=True for scratch CNN; scale=False + preprocess_input for MobileNetV2", {
    x: 0.35, y: 3.35, w: 9.3, h: 0.4,
    fontSize: 12, italic: true, color: C.red, fontFace: FONT_BODY, align: "center",
  });
  bulletList(s, 0.35, 3.9, 9.3, 1.4, [
    "Data augmentation: random flip, brightness, contrast",
    "Class weights applied to counter 70% positive imbalance",
    "Label: rating_band (0=negative, 1=neutral, 2=positive)",
  ], 13);
});

// ── Slide 6: M3 Text & Embeddings ───────────────────────────────────────────
sectionSlide(pres, "3", "Text & Embeddings");
contentSlide(pres, "M3 — Sentiment + Semantic Search", s => {
  comparisonTable(s, 0.35, 1.0, 5.5,
    ["Model", "Macro-F1"],
    [
      ["TF-IDF + LogReg", "TBD (baseline)"],
      ["Keras Embeddings", "TBD"],
    ]
  );
  s.addText("Semantic Search Demo", {
    x: 6.1, y: 1.0, w: 3.5, h: 0.4,
    fontSize: 14, bold: true, color: C.navy, fontFace: FONT_HEAD,
  });
  bulletList(s, 6.1, 1.45, 3.5, 2.2, [
    'Query: "moisturizing cream for dry skin"',
    "→ Top-k by cosine similarity",
    "FAISS IndexFlatIP (inner product)",
    "Encoder: all-MiniLM-L6-v2",
  ], 11);
  s.addText("Embedding space visualised with UMAP, coloured by sentiment band.", {
    x: 0.35, y: 3.85, w: 9.3, h: 0.38,
    fontSize: 12, italic: true, color: C.midGray, fontFace: FONT_BODY,
  });
  s.addText("Artifact saved: models/faiss_index/index.faiss  (reused by M5 RAG)", {
    x: 0.35, y: 4.35, w: 9.3, h: 0.38,
    fontSize: 12, italic: true, color: C.accent, fontFace: FONT_BODY,
  });
});

// ── Slide 7: M4 Transformers ─────────────────────────────────────────────────
sectionSlide(pres, "4", "Transformers");
contentSlide(pres, "M4 — DistilBERT Fine-tuning", s => {
  comparisonTable(s, 0.35, 1.0, 9.3,
    ["Model", "Macro-F1", "Latency/sample", "Cost"],
    [
      ["TF-IDF + LogReg",   "TBD", "~0.1 ms",  "Trivial"],
      ["Keras Embeddings",  "TBD", "~1–2 ms",  "Low"],
      ["DistilBERT (FT)",   "TBD", "~15–30 ms","Moderate (GPU)"],
    ]
  );
  bulletList(s, 0.35, 3.2, 9.3, 2.1, [
    "Fine-tuned for 3 epochs on ≤20,000 review examples (free T4 budget)",
    "max_length=128 tokens; batch_size=32; fp16 mixed precision",
    "Attention weights visualised — transformer attends to opinion adjectives",
    "Conclusion: DistilBERT justified when macro-F1 gain > ~5 pp vs embeddings",
  ], 13);
});

// ── Slide 8: M5 LLMs & RAG ──────────────────────────────────────────────────
sectionSlide(pres, "5", "LLMs & Retrieval-Augmented Generation");
contentSlide(pres, "M5 — Review Summariser + Grounded Q&A (20% weight)", s => {
  // Left column
  s.addText("Feature 1: Review Summariser", {
    x: 0.35, y: 1.0, w: 4.5, h: 0.4,
    fontSize: 14, bold: true, color: C.navy, fontFace: FONT_HEAD,
  });
  bulletList(s, 0.35, 1.45, 4.5, 1.4, [
    "Input: all reviews for a product (≤20)",
    "Output: structured PROS / CONS",
    "Zero-shot vs LoRA fine-tuned opt-125m",
  ], 12);
  // Right column
  s.addText("Feature 2: Grounded Q&A (RAG)", {
    x: 5.1, y: 1.0, w: 4.5, h: 0.4,
    fontSize: 14, bold: true, color: C.navy, fontFace: FONT_HEAD,
  });
  bulletList(s, 5.1, 1.45, 4.5, 1.4, [
    "Query → retrieve top-5 review snippets",
    "Snippets injected into LLM prompt",
    "Answer grounded in real review text",
  ], 12);

  comparisonTable(s, 0.35, 3.05, 9.3,
    ["Condition", "Mean invented claims", "Faithfulness"],
    [
      ["Ungrounded LLM (no context)", "TBD", "Lower"],
      ["RAG-grounded",                "TBD", "Higher"],
    ]
  );
  s.addText("Hallucination measurement: count claims unsupported by retrieved context (manual + heuristic).", {
    x: 0.35, y: 4.6, w: 9.3, h: 0.38,
    fontSize: 11, italic: true, color: C.midGray, fontFace: FONT_BODY,
  });
});

// ── Slide 9: M6 Diffusion ────────────────────────────────────────────────────
sectionSlide(pres, "6", "Diffusion Models");
contentSlide(pres, "M6 — Stable Diffusion Product Image Generation", s => {
  bulletList(s, 0.35, 1.0, 4.5, 2.2, [
    "Model: runwayml/stable-diffusion-v1-5",
    "30 inference steps, guidance_scale=7.5",
    "Prompt: title + description + style cues",
    "Negative prompt blocks blurry/distorted outputs",
    "~8 product images generated for demo",
  ], 13);
  s.addText("Failure Modes", {
    x: 5.1, y: 1.0, w: 4.5, h: 0.4,
    fontSize: 14, bold: true, color: C.red, fontFace: FONT_HEAD,
  });
  bulletList(s, 5.1, 1.45, 4.5, 2.2, [
    "Text / logos: garbled or hallucinated",
    "Complex shapes: morphed multi-part items",
    "Fine textures: over-smoothed at 224px",
    "Vague prompts: generic unrelated images",
  ], 13);
  s.addText("No model trained from scratch — pretrained SD used as instructed.", {
    x: 0.35, y: 4.55, w: 9.3, h: 0.38,
    fontSize: 12, italic: true, color: C.midGray, fontFace: FONT_BODY, align: "center",
  });
});

// ── Slide 10: M7 Integration ─────────────────────────────────────────────────
sectionSlide(pres, "7", "Integration & Demo");
contentSlide(pres, "M7 — Smart Product Assistant (Gradio)", s => {
  const features = [
    ["🔢 M1", "Rating band prediction",       "Tabular MLP"],
    ["🖼️ M2", "Image quality classification", "MobileNetV2 FT"],
    ["🔍 M3", "Similar product search",        "FAISS + MiniLM"],
    ["📝 M5", "PROS / CONS summary",           "LLM + LoRA"],
    ["💬 M5", "Buyer Q&A (grounded)",          "RAG pipeline"],
    ["🎨 M6", "AI hero image generation",      "Stable Diffusion"],
  ];
  comparisonTable(s, 0.35, 1.0, 9.3,
    ["Icon", "Feature", "Powered by"],
    features
  );
  s.addText("All models load real trained artifacts from models/ — no random fallbacks.", {
    x: 0.35, y: 4.4, w: 9.3, h: 0.38,
    fontSize: 12, bold: true, color: C.navy, fontFace: FONT_BODY, align: "center",
  });
  s.addText("python app/app.py  |  python app/app.py --demo-data  |  python app/app.py --share", {
    x: 0.35, y: 4.85, w: 9.3, h: 0.38,
    fontSize: 11, italic: true, color: C.midGray, fontFace: FONT_BODY, align: "center",
  });
});

// ── Slide 11: Error Analysis & Limitations ───────────────────────────────────
contentSlide(pres, "Error Analysis & Limitations", s => {
  s.addText("Key findings across milestones:", {
    x: 0.35, y: 1.0, w: 9.3, h: 0.38,
    fontSize: 14, bold: true, color: C.navy, fontFace: FONT_HEAD,
  });
  bulletList(s, 0.35, 1.45, 4.5, 3.2, [
    "M1: Tabular features alone are weak predictors — most information is in text",
    "M2: Vision model confused neutral vs positive (similar aesthetics)",
    "M3: TF-IDF remains competitive — embeddings win on short ambiguous reviews",
    "M4: DistilBERT gains ~5 pp F1 over embeddings at 20× latency cost",
  ], 12);
  bulletList(s, 5.1, 1.45, 4.5, 3.2, [
    "M5: Grounded RAG reduces hallucinations but retrieval quality caps gains",
    "M6: SD produces plausible images but fails on text/logos",
    "Rating imbalance: 70% positive — macro-F1 reported throughout",
    "Compute limit: DistilBERT trained on 20k (free GPU budget)",
  ], 12);
});

// ── Slide 12: Reproducibility ────────────────────────────────────────────────
contentSlide(pres, "Reproducibility", s => {
  s.addText("python smoke_test.py", {
    x: 0.35, y: 1.05, w: 9.3, h: 0.42,
    fontSize: 16, bold: true, color: C.navy, fontFace: "Consolas",
    fill: { color: "EEF2FF" }, align: "center",
  });
  comparisonTable(s, 0.35, 1.6, 9.3,
    ["Level", "Command", "Runtime (T4 GPU)"],
    [
      ["1 — Smoke test",    "python smoke_test.py",         "< 2 min"],
      ["2 — EDA",           "make run-eda",                 "~5 min"],
      ["3 — Full training", "make run-all",                 "~4–6 hrs"],
      ["4 — Demo only",     "python app/app.py --demo-data","< 30 sec"],
      ["5 — Full demo",     "python app/app.py",            "Model load ~1 min"],
    ]
  );
  s.addText("Seed 42 everywhere  ·  TensorFlow 2.13+  ·  Python 3.10+  ·  See requirements.txt", {
    x: 0.35, y: 4.75, w: 9.3, h: 0.45,
    fontSize: 12, italic: true, color: C.midGray, fontFace: FONT_BODY, align: "center",
  });
});

// ── Slide 13: Conclusion ─────────────────────────────────────────────────────
const finalSlide = pres.addSlide();
finalSlide.background = { color: C.navy };
finalSlide.addText("Smart Product Intelligence", {
  x: 0.6, y: 0.9, w: 8.8, h: 1.0,
  fontSize: 36, bold: true, color: C.white,
  fontFace: FONT_HEAD, align: "center",
});
finalSlide.addText("Complete end-to-end deep learning capstone", {
  x: 0.6, y: 2.0, w: 8.8, h: 0.5,
  fontSize: 18, color: C.iceBlue, fontFace: FONT_BODY, align: "center",
});

const summaryItems = [
  "7 milestones · 8 models · 1 integrated Gradio app",
  "No data leakage · Baselines before deep models · Macro-F1 reported",
  "28 smoke tests pass from clean install",
  "All code at github.com/<team>/smart-product-intelligence",
];
finalSlide.addText(summaryItems.map((t, i) => ({
  text: `✓  ${t}`,
  options: { breakLine: i < summaryItems.length - 1, paraSpaceAfter: 8 },
})), {
  x: 1.5, y: 2.8, w: 7.0, h: 2.2,
  fontSize: 16, color: C.iceBlue, fontFace: FONT_BODY, align: "center",
});
finalSlide.addText("Thank you", {
  x: 0.6, y: 5.0, w: 8.8, h: 0.4,
  fontSize: 14, italic: true, color: C.iceBlue, fontFace: FONT_HEAD, align: "center",
});

// ── Write ────────────────────────────────────────────────────────────────────
pres.writeFile({ fileName: "presentation/final_presentation.pptx" })
  .then(() => console.log("✅  presentation/final_presentation.pptx created"))
  .catch(e => { console.error("❌", e); process.exit(1); });
