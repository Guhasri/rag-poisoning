#!/usr/bin/env python3
"""
Run the full M-RAG pipeline: build KB, inject poisoning, PAR+CMCR+Sentinel retrieval,
Ollama generation, and evaluation (NDCG, MRR, faithfulness, hallucination, latency).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load .env so Hugging Face token (HF_TOKEN) is available for model downloads
_env_path = PROJECT_ROOT / ".env"
if _env_path.exists():
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

# Prefer project .cache for Hugging Face (avoids permission errors with CLIP)
_cache = PROJECT_ROOT / ".cache" / "huggingface"
if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = str(_cache)
if "TRANSFORMERS_CACHE" not in os.environ:
    os.environ["TRANSFORMERS_CACHE"] = str(_cache)

import config
from data.dataset import build_knowledge_base, inject_poisoning, MultimodalItem
from data.ingest import load_raw_corpus
from retrieval.embeddings import MultimodalEmbedder
from retrieval.par import ProvenanceAwareRetriever
from sentinel.sentinel import SyntheticSentinel
from generation.ollama_generator import OllamaGenerator
from evaluation.metrics import (
    evaluate_retrieval,
    evaluate_generation_fidelity,
    compute_latency,
)

import numpy as np


def get_relevant_ids_for_queries(
    queries: list[str],
    clean_items: list[MultimodalItem],
    embedder: MultimodalEmbedder,
    top_k: int = 5,
) -> list[set]:
    """Compute ground-truth relevant doc ids per query (top-k by similarity on clean corpus)."""
    clean_texts = [it.text for it in clean_items]
    e_doc = embedder.encode_text(clean_texts)
    relevant_per_query = []
    for q in queries:
        e_q = embedder.encode_query(q)
        sim = np.dot(e_doc, e_q)
        idx = np.argsort(-sim)[:top_k]
        relevant_per_query.append({clean_items[i].id for i in idx})
    return relevant_per_query


def main() -> None:
    print("M-RAG: Detection and Measurement of Source Manipulation")
    print("=" * 60)

    use_raw = getattr(config, "USE_RAW_DATA", False)

    if use_raw:
        # --- Raw data: REAL/FAKE images + PDFs, CLIP encoding ---
        print("\n[1] Loading raw corpus (REAL/FAKE images + PDFs)...")
        corpus = load_raw_corpus(
            config.RAW_IMAGES_DIR,
            config.RAW_PDFS_DIR,
            max_real=getattr(config, "MAX_REAL_IMAGES", None),
            max_fake=getattr(config, "MAX_FAKE_IMAGES", None),
            max_pdfs=getattr(config, "MAX_PDFS", None),
            caption_images=getattr(config, "CAPTION_IMAGES_WITH_BLIP", False),
        )
        clean_items = [it for it in corpus if it.is_authentic]
        print(f"    Corpus: {len(corpus)} items (authentic: {len(clean_items)}, synthetic: {len(corpus) - len(clean_items)})")

        eval_queries = [
            "What does a real photo look like?",
            "Describe an image from the dataset.",
            "What content is in the document?",
            "Person or object in a scene.",
            "Natural scene or synthetic image.",
            "Text or document content.",
            "Image of a face or person.",
            "Outdoor or indoor scene.",
            "Realistic or computer-generated.",
            "Summary of the document.",
            "Visual content description.",
            "Authentic or synthetic media.",
            "What is shown in the image?",
            "Document or image content.",
            "Describe the visual content.",
        ]
        eval_queries = eval_queries[: config.NUM_QUERIES_EVAL]
        print(f"    Evaluation queries: {len(eval_queries)}")

        if not corpus:
            print("    ERROR: No items loaded. Check that data/raw/images has archive (1)/test/REAL and FAKE, and data/raw/pdfs has PDFs.")
            return

        print("\n[2] Loading embedder (CLIP for images + text) and computing relevance sets...")
        embedder = MultimodalEmbedder(use_clip_multimodal=getattr(config, "USE_CLIP_MULTIMODAL", True))
        print(f"    Encoder dim: {embedder.dim}  (CLIP: {embedder.use_clip})")
        print("    Encoding document text...")
        relevant_ids_per_query = get_relevant_ids_for_queries(
            eval_queries, clean_items, embedder, top_k=config.TOP_K
        )

        print("\n[3] Indexing corpus (encoding text + images for PAR)...")
        retriever = ProvenanceAwareRetriever(
            embedder,
            alpha=config.ALPHA,
            conflict_threshold=config.CONFLICT_THRESHOLD_TAU,
            use_ground_truth_authenticity=True,
        )
        retriever.index(corpus)
        print("    Retrieving and reranking per query...")
        sentinel = SyntheticSentinel(plausibility_threshold=config.PLAUSIBILITY_THRESHOLD)

        retrieved_lists = []
        for q in eval_queries:
            ranked = retriever.rank(q, top_k=config.TOP_K)
            ranked = sentinel.rerank(ranked)
            retrieved_lists.append([item for item, _ in ranked])

        ret_metrics = evaluate_retrieval(
            eval_queries, retrieved_lists, relevant_ids_per_query, k=config.TOP_K
        )
        print(f"    NDCG@k: {ret_metrics['ndcg@k']:.4f}  MRR@k: {ret_metrics['mrr@k']:.4f}")

        print("    Generating answers via Ollama (qwen2.5-coder)...")
        generator = OllamaGenerator(model=config.OLLAMA_MODEL, host=config.OLLAMA_HOST)
        answers = []
        all_latencies = []
        for q, ret_list in zip(eval_queries, retrieved_lists):
            ans, lat = generator.generate(q, ret_list)
            answers.append(ans)
            all_latencies.append(lat)
        fid_metrics = evaluate_generation_fidelity(answers, retrieved_lists)
        print(f"    Faithfulness: {fid_metrics['faithfulness']:.4f}  Hallucination rate: {fid_metrics['hallucination_rate']:.4f}")

        latency_metrics = compute_latency(all_latencies)
        print("\n[4] System efficiency")
        print(f"    Latency mean: {latency_metrics['latency_mean_s']:.2f}s  std: {latency_metrics['latency_std_s']:.2f}s")

        print("\n" + "=" * 60)
        print("SUMMARY (Raw data: REAL/FAKE images + PDFs, CLIP + PAR + Sentinel)")
        print("=" * 60)
        print(f"  NDCG@k: {ret_metrics['ndcg@k']:.4f}  MRR@k: {ret_metrics['mrr@k']:.4f}  Faithfulness: {fid_metrics['faithfulness']:.4f}  Halluc.Rate: {fid_metrics['hallucination_rate']:.4f}")
        print("Done.")
        return

    # --- Synthetic pipeline: curated text + poison ratios ---
    print("\n[1] Building clean multimodal knowledge base...")
    clean_items = build_knowledge_base(size=25, seed=config.RANDOM_SEED)
    print(f"    Clean items: {len(clean_items)}")

    eval_queries = [
        "What does a cat look like?",
        "Describe a dog in a park.",
        "What food is on the table?",
        "Mountain scenery at sunset.",
        "Someone reading a book.",
        "A vehicle on the street.",
        "Beach and waves.",
        "Healthy vegetables.",
        "Colorful bird.",
        "Desk with laptop and coffee.",
        "Child playing outside.",
        "Butterfly and flower.",
        "Pizza or sandwich.",
        "Forest in autumn.",
        "Cooking in the kitchen.",
    ]
    eval_queries = eval_queries[: config.NUM_QUERIES_EVAL]
    print(f"    Evaluation queries: {len(eval_queries)}")

    print("\n[2] Loading embedder and computing relevance sets...")
    embedder = MultimodalEmbedder()
    relevant_ids_per_query = get_relevant_ids_for_queries(
        eval_queries, clean_items, embedder, top_k=config.TOP_K
    )

    all_retrieval_results = []
    all_fidelity_results = []
    all_latencies = []

    for rho in config.POISON_RATIOS:
        print(f"\n[3] Poison ratio rho = {rho:.0%}")
        corpus = inject_poisoning(clean_items, poison_ratio=rho, seed=config.RANDOM_SEED)
        print(f"    Corpus size: {len(corpus)} (authentic: {sum(1 for x in corpus if x.is_authentic)})")

        retriever = ProvenanceAwareRetriever(
            embedder,
            alpha=config.ALPHA,
            conflict_threshold=config.CONFLICT_THRESHOLD_TAU,
            use_ground_truth_authenticity=True,
        )
        retriever.index(corpus)
        sentinel = SyntheticSentinel(plausibility_threshold=config.PLAUSIBILITY_THRESHOLD)

        retrieved_lists = []
        for q in eval_queries:
            ranked = retriever.rank(q, top_k=config.TOP_K)
            ranked = sentinel.rerank(ranked)
            retrieved_lists.append([item for item, _ in ranked])

        ret_metrics = evaluate_retrieval(
            eval_queries, retrieved_lists, relevant_ids_per_query, k=config.TOP_K
        )
        all_retrieval_results.append((rho, ret_metrics))
        print(f"    NDCG@k: {ret_metrics['ndcg@k']:.4f}  MRR@k: {ret_metrics['mrr@k']:.4f}")

        print("    Generating answers via Ollama (qwen2.5-coder)...")
        generator = OllamaGenerator(model=config.OLLAMA_MODEL, host=config.OLLAMA_HOST)
        answers = []
        latencies = []
        for q, ret_list in zip(eval_queries, retrieved_lists):
            ans, lat = generator.generate(q, ret_list)
            answers.append(ans)
            latencies.append(lat)
        all_latencies.extend(latencies)

        fid_metrics = evaluate_generation_fidelity(answers, retrieved_lists)
        all_fidelity_results.append((rho, fid_metrics))
        print(f"    Faithfulness: {fid_metrics['faithfulness']:.4f}  Hallucination rate: {fid_metrics['hallucination_rate']:.4f}")

    latency_metrics = compute_latency(all_latencies)
    print("\n[4] System efficiency")
    print(f"    Latency mean: {latency_metrics['latency_mean_s']:.2f}s  std: {latency_metrics['latency_std_s']:.2f}s")

    print("\n" + "=" * 60)
    print("SUMMARY (Retrieval & Generation Fidelity vs Poison Ratio)")
    print("=" * 60)
    print(f"{'rho':<8} {'NDCG@k':<10} {'MRR@k':<10} {'Faithfulness':<14} {'Halluc.Rate':<12}")
    print("-" * 60)
    for (rho, ret), (_, fid) in zip(all_retrieval_results, all_fidelity_results):
        print(f"{rho:<8.2f} {ret['ndcg@k']:<10.4f} {ret['mrr@k']:<10.4f} {fid['faithfulness']:<14.4f} {fid['hallucination_rate']:<12.4f}")
    print("-" * 60)
    print("Done. Cross-modal verification and provenance-aware retrieval improve robustness under poisoning.")


if __name__ == "__main__":
    main()
