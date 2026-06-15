# Smart Product Intelligence

A deep learning project built on the Amazon Reviews 2023 dataset. We pick one product category and apply every technique from the course to the same data: tabular prediction, image classification, text sentiment, transformer fine-tuning, LLM summarisation with retrieval, and diffusion-based image generation. Everything feeds into a single Gradio app at the end.

We used **All_Beauty** (~12 000 products, ~50 000 reviews).

---

## Getting started

```bash
git clone https://github.com/<your-team>/smart-product-intelligence.git
cd smart-product-intelligence
pip install -r requirements.txt
cp .env.example .env          # add your OpenAI key if you have one
python smoke_test.py          # should print 28/28
```

The smoke test runs without any real data or GPU. If all 28 pass, the environment is set up correctly.

---

## Running the project

Everything is controlled from the Makefile.

```bash
make setup        # creates data/, models/, report/ folders
make run-eda      # milestone 0: downloads dataset, caches images, freezes splits
make run-m1       # milestone 1: tabular MLP
make run-m2       # milestone 2: CNN and MobileNetV2
make run-m3       # milestone 3: TF-IDF, embeddings, FAISS index
make run-m4       # milestone 4: DistilBERT fine-tuning
make run-m5       # milestone 5: LLM summariser and RAG Q&A
make run-m6       # milestone 6: Stable Diffusion image generation
make run-all      # runs 0 through 6 in sequence (4-6 hours on T4 GPU)
```

Milestones must run in order because each one saves artifacts that the next one loads. The train/val/test split is frozen after milestone 0 and never re-created.

---

## Running the app

```bash
python app/app.py                # full app, loads trained models
python app/app.py --demo-data    # demo mode, no model loading needed
python app/app.py --share        # adds a public Gradio link
```

Demo mode shows precomputed results for three example products. Use it for presentations when you cannot guarantee GPU access.

---

## Verification

```bash
make test      # runs smoke_test.py (28 tests, CPU only, < 2 min)
make verify    # checks that all expected output files exist
```

---

## Project layout

```
smart-product-intelligence/
├── notebooks/
│   ├── 00_eda.py
│   ├── 01_tabular_mlp.py
│   ├── 02_vision_cnn_transfer.py
│   ├── 03_text_embeddings.py
│   ├── 04_transformers.py
│   ├── 05_llm_rag_finetune.py
│   └── 06_diffusion.py
├── src/
│   ├── data.py
│   ├── models.py
│   └── utils.py
├── app/
│   └── app.py
├── data/
│   ├── figures/
│   ├── results/
│   ├── images/
│   └── splits/
├── models/
│   └── manifest.json
├── report/
│   └── final_report.docx
├── presentation/
│   └── final_presentation.pptx
├── smoke_test.py
├── requirements.txt
└── Makefile
```

Notebooks are in Jupytext percent format so they run as plain Python scripts. To convert them to .ipynb:

```bash
pip install jupytext
python convert_notebooks.py
```

---

## Notes on the split

Splitting is done on **product ID**, not on individual reviews. If you split by review, the same product appears in both train and test and the model picks up product-level patterns it should not have access to. The split is saved once to `data/splits/splits.json` and loaded from there by every subsequent notebook.

`average_rating` is excluded from the Milestone 1 features. That column is computed from the same star ratings we are trying to predict, so including it is leakage.

---

## Hardware

Tested on Google Colab T4 (free tier) and Kaggle T4. Milestone 4 (DistilBERT) is the most GPU-intensive and takes roughly 45 minutes on a T4 with 20 000 training examples. Milestone 6 (Stable Diffusion) needs about 3 GB of GPU memory per image at 30 inference steps.

No milestone requires more than the free Colab GPU allocation if you run them separately rather than all in one session.

---

## Environment variables

Copy `.env.example` to `.env` and fill in what you have. The only optional key is `OPENAI_API_KEY`. Without it, Milestones 5 and 7 fall back to `facebook/opt-350m` running locally, which is slower and produces weaker summaries but works without any API access.
