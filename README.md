# M-RAG: Detection and Measurement of Source Manipulation in Multimodal RAG

A research project that **detects and reduces the impact of fake or poisoned content** in AI systems that search over both text and images (Multimodal Retrieval-Augmented Generation). The code compares a **baseline** (search by relevance only) with a **defended** pipeline (Provenance-Aware Retriever + Synthetic Sentinel) and reports metrics you can use in the paper.

**You don’t need to know the codebase.** This README explains what the project does, the folder structure, how to set it up, and exactly which commands to run.

---

## What this project does (in plain words)

1. **Builds a small “knowledge base”**  
   Either from **real data** (your images in `data/raw/images` and PDFs in `data/raw/pdfs`) or from **synthetic text** (built-in examples). Some items are marked “authentic,” others “synthetic/poisoned.”

2. **Runs retrieval**  
   For a set of questions, the system finds the most relevant items.  
   - **Baseline:** ranks only by similarity to the query (like a normal search).  
   - **PAR + Sentinel:** also uses “provenance” (real vs fake) and “cross-modal conflict” (do text and image agree?) so that suspicious items get down-ranked.

3. **Generates answers**  
   A local language model (Ollama) answers each question using the retrieved items. The pipeline then measures how faithful those answers are to the evidence and whether they “hallucinate” (repeat implausible or unsupported claims).

4. **Prints metrics**  
   NDCG, MRR (retrieval quality), fraction of retrieved items that are authentic, mean conflict, faithfulness, hallucination rate, and latency. You can use these in your paper and in the “paper experiments” script for tables.

So: **run the project** = run the pipeline above once and see the metrics in the terminal.

---

## Prerequisites (before you start)

- **Python 3.10+**  
  Check: `python3 --version`

- **Ollama** (for answer generation)  
  - Install: [https://ollama.com](https://ollama.com)  
  - After install, open the Ollama app or run `ollama serve`, then run:  
    `ollama pull qwen2.5-coder`  
  - If you skip Ollama, retrieval and provenance metrics still run; only generation-related numbers will be missing or zero.

- **Hugging Face token (optional but recommended)**  
  For downloading embedding models (e.g. CLIP, MiniLM). Create a token at [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) and put it in a `.env` file (see Setup below).

---

## Folder structure (step by step)

```
AI RAG/
├── run.py                    # Main entry: run the full pipeline (retrieval + generation + metrics)
├── run_paper_experiments.py  # Paper mode: Baseline vs PAR+Sentinel tables for all poison ratios
├── config.py                 # All settings: paths, model names, poison ratios, top-k, etc.
├── requirements.txt          # Python dependencies (install once with pip)
├── setup_and_run.sh          # One script that sets up venv + deps and runs run.py
├── .env                      # Optional: HF_TOKEN=your_token (create this yourself; do not commit)
│
├── data/                     # Data loading and where to put your files
│   ├── __init__.py
│   ├── dataset.py            # Synthetic mode: clean items + poison templates, build_knowledge_base(), inject_poisoning()
│   ├── ingest.py             # Raw mode: load REAL/FAKE images and PDFs (load_raw_corpus)
│   ├── raw/                  # PUT YOUR DATA HERE
│   │   ├── images/           # Put images here; can use subfolder "archive (1)/test/REAL" and "FAKE"
│   │   └── pdfs/             # Put PDF files here
│   ├── DATA_SETUP_GUIDE.md   # Where to download datasets and how to organize them
│   └── DATA_FILES_EXPLANATION.txt
│
├── retrieval/                # Embeddings and ranking
│   ├── embeddings.py         # Encodes text (and images when using CLIP): MiniLM or CLIP
│   ├── par.py                # Provenance-Aware Retriever: rank by relevance + provenance − conflict; rank_relevance_only() for baseline
│   └── vector_db.py          # Optional Chroma vector DB (not required for default run)
│
├── sentinel/                 # Plausibility check
│   └── sentinel.py           # Synthetic Sentinel: rerank by plausibility (downgrade implausible text)
│
├── generation/               # Answer generation
│   └── ollama_generator.py   # Sends query + retrieved text to Ollama (qwen2.5-coder), returns answer + latency
│
├── evaluation/               # Metrics
│   └── metrics.py            # NDCG, MRR, faithfulness, hallucination rate, latency, provenance preservation, mean conflict
│
├── venv/                     # Python virtual environment (created by you during setup)
├── .cache/                   # Hugging Face model cache (created automatically)
│
├── README.md                 # This file
├── RESULTS_FOR_PAPER.md       # Example tables and short explanations for the paper
└── PROJECT_AIM_AND_RESULTS.md
```

- **To run the pipeline:** you only need to run `run.py` or `run_paper_experiments.py`; they use `config.py`, `data/`, `retrieval/`, `sentinel/`, `generation/`, and `evaluation/` automatically.
- **To use your own data:** put images in `data/raw/images/` and PDFs in `data/raw/pdfs/` (see `data/DATA_SETUP_GUIDE.md`). Set `USE_RAW_DATA = True` in `config.py`.
- **To change behavior:** edit `config.py` (paths, model names, poison ratios, top-k, etc.).

---

## Setup (step by step)

Do this once per machine (or after cloning the repo).

### Step 1: Go to the project folder

```bash
cd "/Users/Guhasri/Desktop/College/AI RAG"
```

(Replace with the actual path where your project lives.)

### Step 2: Create a virtual environment

```bash
python3 -m venv venv
```

This creates a `venv` folder. All project dependencies will be installed inside it.

### Step 3: Install dependencies

Always use the Python and pip **inside** `venv` so you don’t mix with system Python:

```bash
./venv/bin/python -m pip install --upgrade pip
./venv/bin/python -m pip install -r requirements.txt
```

If you see an **SSL certificate error**, use:

```bash
./venv/bin/python -m pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt
```

### Step 4 (optional): Hugging Face token for model downloads

Create a file named `.env` in the project root (same folder as `run.py`) with one line:

```
HF_TOKEN=your_hugging_face_token_here
```

Replace with your real token from [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). This helps with downloading embedding models. Do not commit `.env` (it should be in `.gitignore`).

### Step 5: Install and run Ollama (for answer generation)

1. Install Ollama from [https://ollama.com](https://ollama.com) and start it (e.g. open the app or run `ollama serve`).
2. In a terminal:

```bash
ollama pull qwen2.5-coder
ollama run qwen2.5-coder "Hi"
```

If you don’t install Ollama, the pipeline still runs but generation metrics (faithfulness, hallucination) will be missing or zero.

---

## Commands to run

All commands below assume you are in the project root:

```bash
cd "/Users/Guhasri/Desktop/College/AI RAG"
```

### Option A: One-command setup + run (easiest)

Creates `venv` if missing, installs dependencies, then runs the main pipeline:

```bash
./setup_and_run.sh
```

### Option B: Run the main pipeline only (after setup)

Use the Python inside `venv` so the right packages are used:

```bash
./venv/bin/python run.py
```

This will:

- Load data (from `data/raw/` if `USE_RAW_DATA = True` in `config.py`, otherwise synthetic data),
- Run retrieval (PAR + Sentinel when using the defended pipeline),
- Optionally generate answers with Ollama,
- Print metrics (NDCG, MRR, faithfulness, hallucination, latency, etc.) in the terminal.

### Option C: Run paper experiments (Baseline vs PAR+Sentinel tables)

Generates the comparison tables used in the paper (retrieval, provenance, conflict, generation, latency):

```bash
./venv/bin/python run_paper_experiments.py
```

You’ll get:

- **Table 1:** NDCG@k, MRR@k for Baseline and PAR+Sentinel at each poison ratio.
- **Table 2:** Fraction of top-k that are authentic; mean cross-modal conflict.
- **Table 3:** Faithfulness and hallucination rate.
- **Table 4:** Latency.
- Summary statistics and a LaTeX snippet for Table 1.

Make sure `USE_RAW_DATA = False` in `config.py` for the **synthetic** poison-ratio setup used in the paper (the script uses synthetic data regardless; `USE_RAW_DATA` only affects `run.py`).

### Option D: Using the virtual environment “activated”

If you prefer to activate the venv first:

```bash
source venv/bin/activate
python run.py
# or
python run_paper_experiments.py
```

Then `python` and `pip` refer to the venv. If your shell still uses a different `python`, use `./venv/bin/python run.py` as in Option B/C.

---

## What “run” does (pipeline in short)

When you run `run.py`:

1. **Config** is read from `config.py` (paths, `USE_RAW_DATA`, poison ratios, top-k, model names, etc.).
2. **Data**  
   - If `USE_RAW_DATA = True`: loads images from `data/raw/images/` (e.g. `archive (1)/test/REAL` and `FAKE`) and PDFs from `data/raw/pdfs/`, builds a list of items (authentic vs synthetic).  
   - If `USE_RAW_DATA = False`: builds a small synthetic knowledge base and injects poisoned items at 0%, 10%, 20%, 50%.
3. **Embedder** loads (e.g. MiniLM or CLIP), encodes all items and evaluation queries.
4. **Retrieval**  
   - For each evaluation query, the Provenance-Aware Retriever (PAR) ranks items (relevance + provenance − conflict), then Synthetic Sentinel reranks by plausibility.  
   - Top-k items per query are kept.
5. **Generation** (if Ollama is available): for each query, the top-k items are sent to Ollama; it returns an answer and latency.
6. **Evaluation** computes NDCG@k, MRR@k, faithfulness, hallucination rate, and latency, and prints them (and a short summary table).

When you run `run_paper_experiments.py`, the same data and embedder are used, but for each poison ratio it runs both **Baseline** (relevance-only) and **PAR+Sentinel**, then prints the four tables and summary statistics.

---

## Switching between “raw data” and “synthetic” mode

- **Raw data (your images + PDFs):**  
  In `config.py` set:
  - `USE_RAW_DATA = True`
  - Optionally set `MAX_REAL_IMAGES`, `MAX_FAKE_IMAGES`, `MAX_PDFS` (or `None` for no limit).

- **Synthetic (built-in text + poison ratios):**  
  In `config.py` set:
  - `USE_RAW_DATA = False`

Then run:

```bash
./venv/bin/python run.py
```

Paper experiments always use the synthetic setup; they don’t read `USE_RAW_DATA`.

---

## Troubleshooting

| Problem | What to do |
|--------|------------|
| `command not found: pip` or `python` uses system Python | Use `./venv/bin/python` and `./venv/bin/python -m pip` instead of `python` and `pip`. |
| `externally-managed-environment` when running `pip install` | You’re using system pip. Use `./venv/bin/python -m pip install -r requirements.txt`. |
| `No module named 'numpy'` (or similar) when running `run.py` | Dependencies are not installed in the venv. Run Step 3 (Install dependencies) with `./venv/bin/python -m pip install -r requirements.txt`. |
| Ollama connection error or generation fails | Install Ollama, start it, run `ollama pull qwen2.5-coder`. Pipeline still runs without Ollama but won’t produce generation metrics. |
| Permission or 404 errors when downloading Hugging Face models | Create `.env` with `HF_TOKEN=...`. The project also sets `HF_HOME` and `TRANSFORMERS_CACHE` to `.cache/huggingface` in the project so the cache is local. |
| No items loaded (raw mode) | Ensure `data/raw/images/` contains e.g. `archive (1)/test/REAL` and `FAKE` (or the paths configured in `config.py`), and that `data/raw/pdfs/` contains PDFs if you use them. See `data/DATA_SETUP_GUIDE.md`. |

---

## Quick reference: commands only

```bash
# One-time setup
cd "/Users/Guhasri/Desktop/College/AI RAG"
python3 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
ollama pull qwen2.5-coder

# Run main pipeline
./venv/bin/python run.py

# Run paper experiments (tables)
./venv/bin/python run_paper_experiments.py

# Or one-command setup + run
./setup_and_run.sh
```

---

## More detail

- **Data and where to put files:** `data/DATA_SETUP_GUIDE.md`
- **What each file in `data/` does:** `data/DATA_FILES_EXPLANATION.txt`
- **Aim, metrics, and how results match the paper:** `PROJECT_AIM_AND_RESULTS.md`
- **Example tables and wording for the paper:** `RESULTS_FOR_PAPER.md`
