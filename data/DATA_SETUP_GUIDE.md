# Data setup for real multimodal RAG (images, PDFs, vector DB)

**CLIP cache:** If you see permission errors when loading CLIP, set cache inside the project before running:
```bash
export HF_HOME="$(pwd)/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
```

# ---

Use this guide to download and place real data. Once your files are in the folders below, tell me and I’ll implement: ingestion (PDF text extraction, image loading), real image encoding (e.g. CLIP), a proper vector DB, and the full pipeline.

---

## 1. Folder structure – where to save everything

Put all **downloaded** content under `data/raw/`:

```
AI RAG/
  data/
    raw/                    ← YOU PUT FILES HERE
      images/               ← Images (jpg, png, webp, etc.)
      pdfs/                 ← PDF documents
    # existing: dataset.py, __init__.py, DATA_FILES_EXPLANATION.txt, etc.
```

- **Images**: any mix of `.jpg`, `.jpeg`, `.png`, `.webp`. You can use subfolders (e.g. `images/cats/`, `images/documents/`) if you want; the ingestion script can walk subdirs.
- **PDFs**: any `.pdf` files. Text will be extracted automatically; we can optionally link pages to images if you add page-rendered images later.

I will add (when implementing):
- `data/processed/` – optional cache for extracted text, image thumbnails, etc.
- Vector DB storage – either under `data/vector_db/` or `.cache/vector_db/` (e.g. Chroma, FAISS, or Qdrant).

---

## 2. Where to download images

Pick one or more sources and save into `data/raw/images/`.

### Option A – Image + caption datasets (best for multimodal RAG)

| Dataset | What it is | Where to get it | Save to |
|--------|------------|------------------|--------|
| **COCO (subset)** | Photos + captions (objects, scenes) | [COCO 2017](https://cocodataset.org/#download) → “2017 Train images” (18GB) or “2017 Val images” (1GB). Captions: [annotations](https://cocodataset.org/#download) → “2017 Train/Val annotations” (instances + captions). | Unzip so images are in `data/raw/images/coco/` (or `coco/train2017/`) and put the annotation JSON in `data/raw/images/coco/annotations/`. |
| **Flickr30k** | 31k images + 5 captions each | [Flickr30k](https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset) or [official](https://www.kaggle.com/datasets/adrianmcmahon/flickr30k). | Extract images into `data/raw/images/flickr30k/` and captions file in same folder or `data/raw/images/flickr30k/captions.csv` (or .txt). |
| **Conceptual Captions (CC)** | Web images + short text | [Conceptual Captions](https://github.com/google-research-datasets/conceptual-captions) (TFRecord or CSV with URLs). You’d download images from URLs. | Save images to `data/raw/images/conceptual_captions/` and keep the CSV/TSV that maps filename → caption in that folder. |

### Option B – Simple image sets (no captions; we’ll use a vision model to describe or embed only)

| Source | Use case | Save to |
|--------|----------|--------|
| **Unsplash / Pexels** | Free high-res photos (search e.g. “cat”, “office”, “document”) | `data/raw/images/unsplash/` or `data/raw/images/pexels/`. |
| **Your own screenshots** | UI, documents, diagrams | `data/raw/images/screenshots/`. |
| **Wikipedia / Wikimedia** | Topic images with captions in HTML | Download images and optionally keep a CSV: `filename, caption`. Put in `data/raw/images/wikipedia/`. |

### Recommendation

- For **reproducible experiments**: use **COCO val** (smaller) or **Flickr30k** so we have image + caption pairs and can simulate “authentic” vs “poisoned” captions.
- For **quick start**: put 20–50 of your own images (or from Unsplash/Pexels) into `data/raw/images/` and, if you have any, a few PDFs into `data/raw/pdfs/`.

---

## 3. Where to download PDFs

| Source | What to do | Save to |
|--------|------------|--------|
| **Your own PDFs** | Reports, papers, manuals | `data/raw/pdfs/`. |
| **arXiv** | [arXiv.org](https://arxiv.org) → “Download PDF” on any paper | Save into `data/raw/pdfs/arxiv/` (or flat `data/raw/pdfs/`). |
| **Gov / public** | e.g. [SEC filings](https://www.sec.gov/company/), [PubMed Central](https://www.ncbi.nlm.nih.gov/pmc/) | Save to `data/raw/pdfs/` or a subfolder like `data/raw/pdfs/reports/`. |

No strict naming rule. The ingestion script will:
- Extract text per page (or per document).
- Optionally use the first page as an “image” (rendered page) for multimodal encoding.

---

## 4. Checklist before you tell me to implement

Do this, then say “data is ready” or “implement the vector DB and pipeline”:

1. **Create the folders** (if not already there):
   - `data/raw/`
   - `data/raw/images/`
   - `data/raw/pdfs/`
2. **Put at least some files in place**:
   - **Images**: e.g. 20+ image files in `data/raw/images/` (or in subfolders like `data/raw/images/coco/`).
   - **PDFs** (optional): one or more PDFs in `data/raw/pdfs/`.
3. **If you use COCO / Flickr30k / Conceptual Captions**: keep the annotation or caption file (JSON, CSV, or TSV) in the same folder as the images or in a clear path (e.g. `data/raw/images/coco/annotations/captions_*.json`).

---

## 5. What I’ll implement after you’re ready

Once you confirm data is in place, I will:

1. **Ingestion**
   - Scan `data/raw/images/` (and subfolders), support common formats (jpg, png, webp, etc.).
   - If a caption file exists (COCO JSON, Flickr CSV, or a simple `captions.csv` with `filename, text`), use it; otherwise use filenames or a vision model to generate a short description for text.
   - Scan `data/raw/pdfs/`, extract text with PyMuPDF or pdfplumber, and build one “document” per PDF or per page (configurable).

2. **Encoding**
   - **Text**: keep using SentenceTransformer (e.g. MiniLM) for query and document text.
   - **Images**: use a **real image encoder** (e.g. **CLIP** or SigLIP) so we have true image vectors for cross-modal conflict and retrieval.

3. **Vector DB**
   - Implement a proper store (e.g. **Chroma**, **FAISS**, or **Qdrant**) with:
   - One collection for **text** embeddings (for retrieval and PAR relevance).
   - One for **image** embeddings (for cross-modal conflict and optional image retrieval).
   - Metadata: source path, authenticity flag (for poisoning), caption/text.

4. **Pipeline**
   - Build the knowledge base from `data/raw/` (images + PDFs).
   - Inject poisoned/synthetic items (e.g. wrong or synthetic captions, or synthetic images) with an `is_authentic=False` flag.
   - Run PAR + Sentinel on the vector DB retrieval results; then generation (Ollama) and evaluation as now, but with real embeddings and DB.

5. **Config**
   - Add paths for `data/raw/images/`, `data/raw/pdfs/`, vector DB path, and model names (text encoder, image encoder) in `config.py`.

---

## 6. Quick start (minimal data)

If you want to test quickly without a big download:

1. Create `data/raw/images/` and `data/raw/pdfs/`.
2. Copy or download **10–20 images** (e.g. from the web or your existing `data/*.jpg`) into `data/raw/images/`.
3. Optionally add **1–2 PDFs** into `data/raw/pdfs/`.
4. Tell me: “Data is ready in `data/raw/`, implement the vector DB and pipeline.”

I’ll then add the ingestion, real image encoding, vector DB, and wire everything to the existing PAR + Sentinel + evaluation flow.
