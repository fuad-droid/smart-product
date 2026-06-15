# ── Smart Product Intelligence — Makefile ────────────────────────────────────
# Usage: make <target>

.PHONY: install setup notebooks app clean test help

# Default
help:
	@echo "Available targets:"
	@echo "  install      Install all Python dependencies"
	@echo "  setup        Create directory structure + copy .env.example"
	@echo "  notebooks    Convert .py notebooks to .ipynb (requires jupytext)"
	@echo "  app          Launch the Gradio demo (port 7860)"
	@echo "  app-share    Launch the Gradio demo with a public link"
	@echo "  run-eda      Run Milestone 0 (EDA)"
	@echo "  run-m1       Run Milestone 1 (Tabular MLP)"
	@echo "  run-m2       Run Milestone 2 (Computer Vision)"
	@echo "  run-m3       Run Milestone 3 (Text & Embeddings)"
	@echo "  run-m4       Run Milestone 4 (Transformers)"
	@echo "  run-m5       Run Milestone 5 (LLMs & RAG)"
	@echo "  run-m6       Run Milestone 6 (Diffusion)"
	@echo "  run-all      Run all milestones in sequence"
	@echo "  clean        Remove cached data and model checkpoints"
	@echo "  test         Run basic import checks"

install:
	pip install -r requirements.txt

setup:
	mkdir -p data/images data/splits data/figures data/generated_images models
	@[ -f .env ] || cp .env.example .env
	@echo "✅  Setup complete. Edit .env if needed."

notebooks:
	python convert_notebooks.py

app:
	python app/app.py --port 7860

app-share:
	python app/app.py --share --port 7860

run-eda:
	cd notebooks && python 00_eda.py

run-m1:
	cd notebooks && python 01_tabular_mlp.py

run-m2:
	cd notebooks && python 02_vision_cnn_transfer.py

run-m3:
	cd notebooks && python 03_text_embeddings.py

run-m4:
	cd notebooks && python 04_transformers.py

run-m5:
	cd notebooks && python 05_llm_rag_finetune.py

run-m6:
	cd notebooks && python 06_diffusion.py

run-all:
	@echo "Running all milestones in sequence …"
	$(MAKE) run-eda
	$(MAKE) run-m1
	$(MAKE) run-m2
	$(MAKE) run-m3
	$(MAKE) run-m4
	$(MAKE) run-m5
	$(MAKE) run-m6
	@echo "✅  All milestones complete."

clean:
	rm -rf data/figures/* data/generated_images/* data/splits/*
	rm -rf models/*.keras models/distilbert_finetuned models/faiss_index
	find . -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete
	@echo "✅  Clean complete."

test:
	python smoke_test.py

verify:
	@echo "Checking required artifacts..."
	@test -f data/results/m1_metrics.json || (echo "MISSING: data/results/m1_metrics.json — run make run-m1"; exit 1)
	@test -f data/results/m2_metrics.json || (echo "MISSING: data/results/m2_metrics.json — run make run-m2"; exit 1)
	@test -f data/results/m3_metrics.json || (echo "MISSING: data/results/m3_metrics.json — run make run-m3"; exit 1)
	@test -f data/results/m4_metrics.json || (echo "MISSING: data/results/m4_metrics.json — run make run-m4"; exit 1)
	@test -f data/results/m5_eval.json    || (echo "MISSING: data/results/m5_eval.json — run make run-m5"; exit 1)
	@test -f data/results/m6_examples.json|| (echo "MISSING: data/results/m6_examples.json — run make run-m6"; exit 1)
	@test -f report/final_report.pdf      || (echo "MISSING: report/final_report.pdf"; exit 1)
	@echo "✅  All required artifacts present."

demo:
	python app/app.py --demo-data --port 7860
