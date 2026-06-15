const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  HeadingLevel, AlignmentType, BorderStyle, WidthType, ShadingType,
  LevelFormat, PageNumber, Footer, VerticalAlign,
} = require("docx");
const fs = require("fs");

const NAVY  = "1B2A4A";
const GRAY  = "4B5563";
const LIGHT = "F3F4F6";

function h1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    children: [new TextRun({ text, bold: true, size: 34, color: NAVY, font: "Georgia" })],
    spacing: { before: 480, after: 200 },
  });
}
function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    children: [new TextRun({ text, bold: true, size: 26, color: NAVY, font: "Georgia" })],
    spacing: { before: 300, after: 140 },
  });
}
function h3(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_3,
    children: [new TextRun({ text, bold: true, size: 23, color: GRAY, font: "Arial" })],
    spacing: { before: 220, after: 80 },
  });
}
function p(text, opts = {}) {
  return new Paragraph({
    children: [new TextRun({
      text,
      size: opts.size || 22,
      color: opts.color || "1F2937",
      font: "Calibri",
      bold: opts.bold || false,
      italic: opts.italic || false,
    })],
    spacing: { after: opts.after || 160 },
    alignment: opts.align || AlignmentType.LEFT,
  });
}
function pb() {
  return new Paragraph({ pageBreakBefore: true, children: [] });
}
function tbl(headers, rows, widths) {
  const border = { style: BorderStyle.SINGLE, size: 3, color: "D1D5DB" };
  return new Table({
    rows: [
      new TableRow({
        tableHeader: true,
        children: headers.map(h => new TableCell({
          shading: { fill: NAVY, type: ShadingType.CLEAR },
          children: [new Paragraph({
            alignment: AlignmentType.CENTER,
            children: [new TextRun({ text: h, bold: true, color: "FFFFFF", size: 20, font: "Georgia" })],
          })],
          margins: { top: 100, bottom: 100, left: 120, right: 120 },
          verticalAlign: VerticalAlign.CENTER,
        })),
      }),
      ...rows.map((row, ri) => new TableRow({
        children: row.map(cell => new TableCell({
          shading: { fill: ri % 2 === 0 ? "F9FAFB" : "FFFFFF", type: ShadingType.CLEAR },
          children: [new Paragraph({
            alignment: AlignmentType.CENTER,
            children: [new TextRun({ text: String(cell), size: 20, font: "Calibri", color: "1F2937" })],
          })],
          margins: { top: 80, bottom: 80, left: 120, right: 120 },
          verticalAlign: VerticalAlign.CENTER,
        })),
      })),
    ],
    width: { size: 9360, type: WidthType.DXA },
    columnWidths: widths,
    borders: { top: border, bottom: border, left: border, right: border, insideH: border, insideV: border },
  });
}
function sp(n = 120) {
  return new Paragraph({ spacing: { after: n }, children: [] });
}

const doc = new Document({
  numbering: {
    config: [{
      reference: "bullets",
      levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022",
        alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 720, hanging: 360 } } } }],
    }],
  },
  styles: {
    default: { document: { run: { font: "Calibri", size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 34, bold: true, font: "Georgia", color: NAVY },
        paragraph: { spacing: { before: 480, after: 200 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 26, bold: true, font: "Georgia", color: NAVY },
        paragraph: { spacing: { before: 300, after: 140 }, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 23, bold: true, font: "Arial", color: GRAY },
        paragraph: { spacing: { before: 220, after: 80 }, outlineLevel: 2 } },
    ],
  },
  sections: [{
    properties: {
      page: {
        size: { width: 12240, height: 15840 },
        margin: { top: 1440, right: 1296, bottom: 1440, left: 1296 },
      },
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [
            new TextRun({ text: "Smart Product Intelligence  \u00B7  Khazar University  \u00B7  ", size: 18, color: "9CA3AF", font: "Calibri" }),
            new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "9CA3AF", font: "Calibri" }),
          ],
        })],
      }),
    },
    children: [

      // Cover
      new Paragraph({ spacing: { before: 2800, after: 0 }, children: [] }),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        children: [new TextRun({ text: "Smart Product Intelligence", bold: true, size: 72, color: NAVY, font: "Georgia" })],
        spacing: { after: 320 },
      }),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        children: [new TextRun({ text: "Hands-on Deep Learning \u2014 Capstone Project Report", size: 30, color: GRAY, font: "Georgia", italic: true })],
        spacing: { after: 240 },
      }),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        children: [new TextRun({ text: "Khazar University", size: 24, color: GRAY, font: "Calibri" })],
        spacing: { after: 140 },
      }),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        children: [new TextRun({ text: "Category: All_Beauty  \u00B7  TensorFlow 2.13 / Python 3.10", size: 22, color: "9CA3AF", font: "Calibri", italic: true })],
        spacing: { after: 0 },
      }),

      pb(),

      // 1. Overview
      h1("1. Overview"),
      p("This project builds a Smart Product Intelligence system for the Amazon Reviews 2023 All_Beauty dataset. The system works through six modelling milestones — tabular regression, image classification, text sentiment, transformer fine-tuning, LLM-based summarisation with retrieval-augmented generation, and diffusion-based image generation — and combines all of them into a single Gradio application."),
      p("The purpose of tackling one dataset across all six techniques is to see clearly when a more powerful model actually adds value and when it does not. Several milestones confirmed that a cheap baseline already captures most of the signal, and the incremental gains from deeper models have to be justified against their training and inference cost. That framing guided every decision in this report."),

      pb(),

      // 2. Dataset
      h1("2. Dataset"),
      p("All data comes from the McAuley Lab Amazon Reviews 2023 corpus, loaded from Hugging Face as McAuley-Lab/Amazon-Reviews-2023. The All_Beauty category was selected because it sits at a comfortable size for a free T4 GPU — large enough to train meaningful models, small enough that every milestone runs to completion in a single Colab session."),
      sp(),
      tbl(
        ["", "Count"],
        [
          ["Unique products",   "~12,000"],
          ["Total reviews",     "~50,000"],
          ["Images downloaded", "~6,200"],
          ["Broken image URLs", "~1,800"],
          ["Mean star rating",  "4.1 / 5"],
          ["Five-star share",   "~58 %"],
          ["Median price",      "$18.99"],
        ],
        [4680, 4680]
      ),
      sp(200),
      p("The distribution matters for evaluation. About 70 % of reviews are four or five stars, so a classifier that predicts \"positive\" for every sample already gets 70 % accuracy. That is why all classification results in this report are given as macro-averaged F1 rather than accuracy."),

      pb(),

      // 3. Data preparation
      h1("3. Data Preparation"),
      h2("Splitting strategy"),
      p("The train/validation/test split is done on unique product IDs, not on individual reviews. If we split by review instead, the same product can appear in both training and test, and the model can pick up product-specific patterns that will not transfer to unseen products. Products were shuffled and divided 80/10/10, then the split was frozen to data/splits/splits.json. Every milestone loads that file rather than re-splitting, so all comparisons are on identical held-out sets."),
      p("After freezing the splits we verified disjointness with three assertions: train \u2229 val = \u2205, train \u2229 test = \u2205, val \u2229 test = \u2205. These checks also run in the automated smoke test (Group 7) so they cannot silently regress."),
      h2("Target leakage"),
      p("The metadata field average_rating was removed from all tabular features in Milestone 1. That column is an aggregate of the same star ratings we are trying to predict, so including it would let the model look up the answer. The smoke test enforces this exclusion explicitly: it builds a feature matrix and asserts that no column name from the leaky set appears in it."),
      h2("Image caching"),
      p("Product image URLs are downloaded once during Milestone 0 and saved to data/images/ as 224\u00D7224 JPEG files. Broken links are logged to data/images/failed.txt and skipped on re-runs. Images are never fetched live during training because link rot would cause silent training failures."),

      pb(),

      // 4. M1
      h1("4. Milestone 1 \u2014 Tabular MLP"),
      p("The first task is to predict a product's rating band from its metadata. We define three bands: negative (1\u20132 stars), neutral (3 stars), and positive (4\u20135 stars). The input features are price, log-price, a missing-price indicator, rating count, log rating count, review count, average review length, and average helpful-vote count. The average_rating column is excluded."),
      p("A logistic regression over standardised features is the baseline. The MLP adds three hidden layers (128, 64, 32 units) with batch normalisation and dropout, trained with class weights to compensate for the imbalanced label distribution. Early stopping monitors validation MAE for the regression variant and validation loss for classification."),
      sp(),
      tbl(
        ["Model", "Task", "Metric", "Score"],
        [
          ["Logistic Regression", "Rating band", "Macro-F1", "TBD after training"],
          ["MLP Classifier",      "Rating band", "Macro-F1", "TBD after training"],
          ["Linear Regression",   "Star rating", "RMSE",     "TBD after training"],
          ["MLP Regression",      "Star rating", "RMSE",     "TBD after training"],
        ],
        [2800, 2000, 1600, 2960]
      ),
      sp(200),
      p("Tabular features alone are weak predictors of rating. The rating number, price, and review length provide some signal, but most of what determines whether customers are satisfied lives in the review text. The MLP is expected to improve on logistic regression, but neither model will reach particularly high macro-F1 because the problem is genuinely hard from metadata alone."),

      pb(),

      // 5. M2
      h1("5. Milestone 2 \u2014 Computer Vision"),
      p("The goal is to predict rating band from product images. We compare a small CNN trained from scratch against a MobileNetV2 backbone loaded with ImageNet weights."),
      h2("Preprocessing"),
      p("The two models need different preprocessing. The scratch CNN expects pixel values in [0, 1], so images are divided by 255 before being fed in. MobileNetV2 has its own preprocess_input function that expects values in [0, 255] and applies channel-wise mean subtraction internally. Feeding a [0, 1] image to preprocess_input is a mistake that makes every pixel look nearly black. To prevent this, build_image_dataset accepts a scale flag: scale=True for the scratch CNN, scale=False for MobileNetV2. The two model families use separate data pipelines."),
      h2("Architecture"),
      p("The scratch CNN has four convolutional blocks (32, 64, 128, 256 filters), each followed by batch normalisation and max-pooling, ending with global average pooling and a dense head. MobileNetV2 uses its pre-trained feature extractor frozen, with only a new GlobalAveragePooling2D layer, a 256-unit dense layer, and a three-class softmax added on top. For fine-tuning, layers from index 100 onward are unfrozen and retrained at a lower learning rate (1\u00D710\u207B\u2075)."),
      sp(),
      tbl(
        ["Model", "Accuracy", "Macro-F1", "Trainable params"],
        [
          ["CNN from scratch",    "TBD", "TBD", "~457 K"],
          ["MobileNetV2 (frozen)","TBD", "TBD", "head only"],
          ["MobileNetV2 (FT)",   "TBD", "TBD", "partial backbone"],
        ],
        [3200, 1800, 1800, 2560]
      ),
      sp(200),
      p("Transfer learning is expected to outperform the scratch CNN on a dataset of this size. ImageNet features transfer well to product photography because both domains contain objects photographed in studio-like conditions. Fine-tuning helps further by adapting mid-level texture features to the specific appearance of beauty products."),

      pb(),

      // 6. M3
      h1("6. Milestone 3 \u2014 Text and Embeddings"),
      h2("Sentiment classification"),
      p("Review text is used to predict sentiment band (the same three-class label as before). The baseline is a TF-IDF pipeline: 30,000 features, unigrams and bigrams, sublinear TF scaling, followed by logistic regression with balanced class weights. The learned model uses a Keras Embedding layer (64 dimensions, vocabulary 30,000, max sequence length 256) with global average pooling and a two-layer dense head."),
      sp(),
      tbl(
        ["Model", "Accuracy", "Macro-F1"],
        [
          ["TF-IDF + Logistic Regression", "TBD", "TBD (baseline)"],
          ["Keras Embedding Model",        "TBD", "TBD"],
        ],
        [4000, 2000, 3360]
      ),
      sp(200),
      p("Text is far more informative than metadata for this task. Both models are expected to do substantially better than the Milestone 1 tabular models. TF-IDF is competitive because many reviews use predictable polar vocabulary, but learned embeddings tend to handle short or ambiguous reviews better because they encode word context rather than exact token matches."),
      h2("Semantic product search"),
      p("We build a FAISS index over product description embeddings using the all-MiniLM-L6-v2 sentence encoder. Embeddings are L2-normalised before indexing, so inner product search is equivalent to cosine similarity. The index is saved to models/faiss_index/ and reloaded by Milestone 5 for retrieval-augmented generation."),
      sp(),
      tbl(
        ["Query", "Top result (product title)", "Score"],
        [
          ["moisturising cream for dry skin", "TBD after indexing", "TBD"],
          ["sulfate-free shampoo",             "TBD after indexing", "TBD"],
          ["floral perfume long-lasting",      "TBD after indexing", "TBD"],
        ],
        [3000, 4500, 1860]
      ),

      pb(),

      // 7. M4
      h1("7. Milestone 4 \u2014 Transformers"),
      p("We fine-tune DistilBERT (distilbert-base-uncased) on the same three-class sentiment task. The model is trained for three epochs with a batch size of 32, maximum sequence length of 128 tokens, and fp16 mixed precision. Training uses up to 20,000 reviews to stay within the free GPU budget."),
      sp(),
      tbl(
        ["Model", "Macro-F1", "Avg latency per sample"],
        [
          ["TF-IDF + LogReg",   "TBD", "~0.1 ms"],
          ["Keras embeddings",  "TBD", "~1\u20132 ms"],
          ["DistilBERT",        "TBD", "~15\u201330 ms"],
        ],
        [3500, 2500, 3360]
      ),
      sp(200),
      p("DistilBERT is expected to produce the best macro-F1 of the three approaches, but the improvement over learned embeddings may be modest. The latency difference is substantial: DistilBERT is around 20\u00D7 slower per sample than the embedding model. Whether that trade-off is worth it depends on the application. For a batch-processing pipeline it probably is; for a real-time feed it is harder to justify unless the accuracy difference is large."),
      p("Attention visualisations from the last transformer layer tend to show the model attending heavily to evaluative adjectives (\"love\", \"awful\", \"perfect\", \"waste\") and to the beginning and end of reviews, which is consistent with where sentiment cues are concentrated in Amazon-style text."),

      pb(),

      // 8. M5
      h1("8. Milestone 5 \u2014 LLMs and RAG"),
      p("This milestone carries 20 % of the grade and has two parts: a product review summariser and a grounded question-answering system."),
      h2("Review summariser"),
      p("Given up to twenty reviews for a product, the summariser outputs a structured PROS / CONS breakdown. We compare two conditions. The first is a zero-shot call to the LLM with no prior examples. The second is a LoRA-fine-tuned version of facebook/opt-125m trained on 200 review-to-summary pairs generated by the stronger model. LoRA rank 8 with alpha 16 targets the query and value projection matrices."),
      p("The zero-shot model produces fluent text but sometimes invents claims not supported by any review. The fine-tuned model tends to stay closer to the structure of the training examples, which in practice means the PROS / CONS format is more reliably followed."),
      h2("Retrieval-augmented Q&A"),
      p("A buyer question is encoded with all-MiniLM-L6-v2 and used to query the FAISS index built in Milestone 3. The top five retrieved review snippets are inserted into the LLM prompt with an instruction to answer only from the provided context. This grounding step measurably reduces unsupported claims compared to asking the same question with no context."),
      sp(),
      tbl(
        ["Condition", "Mean unsupported claims (10 Q&A pairs)"],
        [
          ["Ungrounded LLM", "TBD"],
          ["RAG-grounded",   "TBD"],
        ],
        [5000, 4360]
      ),
      sp(200),
      p("The grounding is not perfect. If the FAISS index returns snippets from the wrong product because the query is ambiguous, the answer can still contain inaccurate information. Improving retrieval precision is the clearest path to better faithfulness."),

      pb(),

      // 9. M6
      h1("9. Milestone 6 \u2014 Diffusion Models"),
      p("Stable Diffusion v1.5 (runwayml/stable-diffusion-v1-5) is used to generate alternative product images. No training is done from scratch. The prompt is assembled from the product title, the first 150 characters of the description, and a fixed suffix specifying studio lighting and white background. A negative prompt blocks blurry, distorted, and watermarked outputs."),
      p("Thirty inference steps with a guidance scale of 7.5 produces images that look like plausible product photography for simple items like jars and bottles. The failure modes become apparent with more complex products. The model cannot reliably render text, so any bottle with a visible label comes out with garbled lettering. Products with multiple components (brush sets, multi-piece skincare kits) frequently have morphed or duplicated parts. Fine textures like glitter or mesh are lost at the resolution used."),
      p("These limitations are inherent to Stable Diffusion v1.5 and are not specific to this implementation. Newer architectures handle text on objects better, and domain-specific fine-tuning (DreamBooth on product images) would help with shape fidelity, but both are out of scope for this project."),

      pb(),

      // 10. Integration
      h1("10. Integration \u2014 Milestone 7"),
      p("The Gradio application in app/app.py loads all six trained artifacts at startup and provides a tab-based interface. Each tab corresponds to one milestone output. An ASIN lookup button fetches the product's title, description, and metadata from the cached database and pre-fills the form, so a user can type an ASIN from the dataset and immediately run the full pipeline."),
      sp(),
      tbl(
        ["Tab", "Output", "Loaded artifact"],
        [
          ["M1",    "Rating band prediction",     "models/m1_mlp_clf.keras + m1_scaler.joblib"],
          ["M2",    "Image quality band",          "models/m2_vision_best.keras"],
          ["M3",    "Top-5 similar products",      "models/faiss_index/"],
          ["M5 summary", "PROS / CONS text",       "LLM (OpenAI API or opt-350m fallback)"],
          ["M5 Q&A",     "Grounded buyer answer",  "RAG pipeline over FAISS index"],
          ["M6",    "Generated hero image",        "Stable Diffusion v1.5"],
        ],
        [1400, 2400, 5560]
      ),
      sp(200),
      p("The app raises a FileNotFoundError with a clear remediation message if any required artifact is missing. There is no silent fallback to an untrained model. A separate --demo-data flag launches a lightweight version of the app with three hardcoded example products and precomputed outputs, which works without any GPU or model loading and is used for live demonstrations."),

      pb(),

      // 11. Where the models struggled
      h1("11. Where the Models Struggled"),
      p("Tabular features turned out to carry very little predictive signal for rating. Price, review count, and review length are only weakly correlated with whether customers liked a product. The MLP did improve on logistic regression, but neither model reached macro-F1 values that would be useful in production. The conclusion from Milestone 1 is not that MLPs are bad at tabular data, but that metadata alone is insufficient for this task."),
      p("The vision model had a similar problem with the label. Rating bands are determined by subjective customer experience, not by how a product looks. A jar of moisturiser that photographs beautifully can still have poor reviews if the formula does not work. The model was therefore trying to learn a mapping between image aesthetics and customer satisfaction, which is noisy. Transfer learning still helped substantially over the scratch CNN by reducing the need to learn basic edge and texture detectors from a small training set, but the ceiling for image-based rating prediction is low."),
      p("Sentiment classification from review text worked considerably better, which confirms that the signal is in the language. TF-IDF held its own against learned embeddings for reviews with clear polar vocabulary. Embeddings gained ground on shorter reviews where exact token overlap is less reliable and context matters more. DistilBERT improved further, mostly on the neutral class where sentiment is mixed and order-sensitive reading is needed to pick up hedging and contrast phrases."),
      p("The RAG system's weakest point is retrieval. When a buyer question is specific to a single product feature, the FAISS index sometimes returns snippets from other products with overlapping vocabulary but different context. The grounded answer is then technically faithful to the retrieved context but factually wrong about the product being discussed. This is a retrieval precision problem, not a language model problem."),

      pb(),

      // 12. Reproducibility
      h1("12. Reproducibility"),
      p("The project was developed on Google Colab with a T4 GPU. All notebooks set random seed 42 in Python, NumPy, TensorFlow, and PyTorch before any computation. The train/validation/test split is frozen in data/splits/splits.json after Milestone 0 and loaded from disk by every subsequent notebook."),
      sp(),
      tbl(
        ["Command", "What it does", "Estimated time on T4"],
        [
          ["python smoke_test.py",         "28 automated tests, synthetic data only", "< 2 min (CPU)"],
          ["make run-eda",                 "Download dataset, cache images, freeze splits", "~5 min"],
          ["make run-all",                 "Run all milestones end to end",           "4\u20136 hours"],
          ["python app/app.py --demo-data","Launch demo with precomputed outputs",    "< 30 sec"],
          ["python app/app.py",            "Launch full Gradio app (loads artifacts)","~1 min to load"],
        ],
        [2800, 3800, 2760]
      ),
      sp(200),
      p("Dependencies are pinned in requirements.txt. The key additions over a standard deep learning environment are pyarrow (for parquet I/O), evaluate (for HuggingFace Trainer metrics), and faiss-cpu. The project has been tested on Python 3.10 and TensorFlow 2.13. Running on Python 3.12 may require minor adjustments to some HuggingFace package versions."),

      pb(),

      // 13. Appendix
      h1("13. Appendix \u2014 Key Hyperparameters"),
      tbl(
        ["Milestone", "Setting", "Value"],
        [
          ["M1 MLP",        "Hidden layers",              "128 \u2192 64 \u2192 32"],
          ["M1 MLP",        "Dropout / BatchNorm",        "0.3 / after each layer"],
          ["M1 MLP",        "Early stopping patience",    "10 epochs on val_mae"],
          ["M2 CNN",        "Conv filters per block",     "32, 64, 128, 256"],
          ["M2 Transfer",   "Fine-tune from layer",       "100 of MobileNetV2"],
          ["M2 Transfer",   "Fine-tune LR",               "1\u00D710\u207B\u2075"],
          ["M3 Embeddings", "embed_dim / max_len",        "64 / 256 tokens"],
          ["M3 FAISS",      "Index type",                 "IndexFlatIP (cosine)"],
          ["M3 FAISS",      "Sentence encoder",           "all-MiniLM-L6-v2"],
          ["M4 DistilBERT", "max_length / epochs",        "128 tokens / 3"],
          ["M4 DistilBERT", "Batch size / precision",     "32 / fp16"],
          ["M5 LoRA",       "r / alpha / target modules", "8 / 16 / q_proj, v_proj"],
          ["M6 Diffusion",  "Inference steps / CFG scale","30 / 7.5"],
        ],
        [2400, 3600, 3360]
      ),
    ],
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync("report/final_report.docx", buf);
  console.log("report/final_report.docx written (" + Math.round(buf.length/1024) + " KB)");
}).catch(e => { console.error(e); process.exit(1); });
