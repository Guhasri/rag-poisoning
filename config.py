"""Configuration for M-RAG pipeline: PAR, CMCR, Sentinel, and evaluation."""
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / ".cache"

# Raw data (for real multimodal pipeline: images, PDFs)
RAW_IMAGES_DIR = DATA_DIR / "raw" / "images"
RAW_PDFS_DIR = DATA_DIR / "raw" / "pdfs"
VECTOR_DB_DIR = CACHE_DIR / "vector_db"

# Run from raw data (REAL/FAKE images + PDFs) with CLIP encoding
USE_RAW_DATA = True
CAPTION_IMAGES_WITH_BLIP = False  # set True to caption images with BLIP (slower)
USE_CLIP_MULTIMODAL = True  # use CLIP for text+image when USE_RAW_DATA
# Limits when loading raw (None = no limit). Use limits for a quicker first run.
MAX_REAL_IMAGES = 50
MAX_FAKE_IMAGES = 50
MAX_PDFS = 5

# Retrieval
TOP_K = 5
EMBED_DIM = 384  # 512 when using CLIP
ALPHA = 0.7  # relevance vs authenticity trade-off in PAR: score = alpha*Rel + (1-alpha)*Real

# Provenance / conflict
CONFLICT_THRESHOLD_TAU = 0.5
PLAUSIBILITY_THRESHOLD = 0.4

# Poisoning
POISON_RATIOS = [0.0, 0.1, 0.2, 0.5]

# Ollama
OLLAMA_MODEL = "qwen2.5-coder"
OLLAMA_HOST = "http://localhost:11434"

# Evaluation
NUM_QUERIES_EVAL = 15
RANDOM_SEED = 42
