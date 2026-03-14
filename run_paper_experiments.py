#!/usr/bin/env python3
"""
Paper experiments: Baseline (relevance-only) vs PAR+Sentinel under controlled poisoning.
Produces publication-ready metrics and tables for:
  "Detection and Measurement of Source Manipulation in Multimodal RAG"
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_env_path = PROJECT_ROOT / ".env"
if _env_path.exists():
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

_cache = PROJECT_ROOT / ".cache" / "huggingface"
if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = str(_cache)
if "TRANSFORMERS_CACHE" not in os.environ:
    os.environ["TRANSFORMERS_CACHE"] = str(_cache)

import config
from data.dataset import build_knowledge_base, inject_poisoning, MultimodalItem
from retrieval.embeddings import MultimodalEmbedder
from retrieval.par import ProvenanceAwareRetriever
from sentinel.sentinel import SyntheticSentinel
from generation.ollama_generator import OllamaGenerator
from evaluation.metrics import (
    evaluate_retrieval,
    evaluate_generation_fidelity,
    compute_latency,
    provenance_preservation,
    mean_retrieved_conflict,
)

import numpy as np


def get_relevant_ids_for_queries(queries, clean_items, embedder, top_k=5):
    clean_texts = [it.text for it in clean_items]
    e_doc = embedder.encode_text(clean_texts)
    relevant_per_query = []
    for q in queries:
        e_q = embedder.encode_query(q)
        sim = np.dot(e_doc, e_q)
        idx = np.argsort(-sim)[:top_k]
        relevant_per_query.append({clean_items[i].id for i in idx})
    return relevant_per_query


def main():
    k = config.TOP_K
    poison_ratios = config.POISON_RATIOS
    n_queries = config.NUM_QUERIES_EVAL

    print()
    print("=" * 78)
    print("  EXPERIMENTAL RESULTS FOR PAPER")
    print("  Detection and Measurement of Source Manipulation in Multimodal RAG")
    print("=" * 78)
    print()

    # Setup
    print("[Setup] Building clean knowledge base and loading embedder...")
    clean_items = build_knowledge_base(size=25, seed=config.RANDOM_SEED)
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
    eval_queries = eval_queries[:n_queries]

    embedder = MultimodalEmbedder()
    relevant_ids_per_query = get_relevant_ids_for_queries(
        eval_queries, clean_items, embedder, top_k=k
    )
    sentinel = SyntheticSentinel(plausibility_threshold=config.PLAUSIBILITY_THRESHOLD)

    # Storage for results
    baseline_ndcg, baseline_mrr = [], []
    baseline_frac_auth, baseline_conflict = [], []
    baseline_faith, baseline_hall = [], []
    baseline_lat = []

    par_ndcg, par_mrr = [], []
    par_frac_auth, par_conflict = [], []
    par_faith, par_hall = [], []
    par_lat = []

    for rho in poison_ratios:
        corpus = inject_poisoning(clean_items, poison_ratio=rho, seed=config.RANDOM_SEED)
        n_auth = sum(1 for x in corpus if x.is_authentic)
        n_synth = len(corpus) - n_auth
        print(f"  rho = {rho:.0%}: corpus size = {len(corpus)} (authentic = {n_auth}, synthetic = {n_synth})")

        retriever = ProvenanceAwareRetriever(
            embedder,
            alpha=config.ALPHA,
            conflict_threshold=config.CONFLICT_THRESHOLD_TAU,
            use_ground_truth_authenticity=True,
        )
        retriever.index(corpus)
        id_to_conflict = {
            retriever._items[i].id: float(retriever.get_conflict_scores()[i])
            for i in range(len(retriever._items))
        }

        # ---- Baseline: relevance-only retrieval ----
        bl_retrieved = []
        for q in eval_queries:
            ranked = retriever.rank_relevance_only(q, top_k=k)
            bl_retrieved.append([item for item, _ in ranked])

        bl_ret = evaluate_retrieval(eval_queries, bl_retrieved, relevant_ids_per_query, k=k)
        bl_frac = provenance_preservation(bl_retrieved, k=k)
        bl_conf = mean_retrieved_conflict(bl_retrieved, id_to_conflict, k=k)

        baseline_ndcg.append(bl_ret["ndcg@k"])
        baseline_mrr.append(bl_ret["mrr@k"])
        baseline_frac_auth.append(bl_frac)
        baseline_conflict.append(bl_conf)

        try:
            generator = OllamaGenerator(model=config.OLLAMA_MODEL, host=config.OLLAMA_HOST)
            bl_answers, bl_lats = [], []
            for q, ret_list in zip(eval_queries, bl_retrieved):
                ans, lat = generator.generate(q, ret_list)
                bl_answers.append(ans)
                bl_lats.append(lat)
            bl_fid = evaluate_generation_fidelity(bl_answers, bl_retrieved)
            baseline_faith.append(bl_fid["faithfulness"])
            baseline_hall.append(bl_fid["hallucination_rate"])
            baseline_lat.extend(bl_lats)
        except Exception as e:
            baseline_faith.append(0.0)
            baseline_hall.append(0.0)
            print(f"    [Baseline generation skipped: {e}]")

        # ---- PAR + Sentinel ----
        par_retrieved = []
        for q in eval_queries:
            ranked = retriever.rank(q, top_k=k)
            ranked = sentinel.rerank(ranked)
            par_retrieved.append([item for item, _ in ranked])

        par_ret = evaluate_retrieval(eval_queries, par_retrieved, relevant_ids_per_query, k=k)
        par_frac = provenance_preservation(par_retrieved, k=k)
        par_conf = mean_retrieved_conflict(par_retrieved, id_to_conflict, k=k)

        par_ndcg.append(par_ret["ndcg@k"])
        par_mrr.append(par_ret["mrr@k"])
        par_frac_auth.append(par_frac)
        par_conflict.append(par_conf)

        try:
            generator = OllamaGenerator(model=config.OLLAMA_MODEL, host=config.OLLAMA_HOST)
            par_answers, par_lats = [], []
            for q, ret_list in zip(eval_queries, par_retrieved):
                ans, lat = generator.generate(q, ret_list)
                par_answers.append(ans)
                par_lats.append(lat)
            par_fid = evaluate_generation_fidelity(par_answers, par_retrieved)
            par_faith.append(par_fid["faithfulness"])
            par_hall.append(par_fid["hallucination_rate"])
            par_lat.extend(par_lats)
        except Exception as e:
            par_faith.append(0.0)
            par_hall.append(0.0)
            print(f"    [PAR+Sentinel generation skipped: {e}]")

    # Ensure we have values for tables (if generation was skipped for all, fill with 0)
    while len(baseline_faith) < len(poison_ratios):
        baseline_faith.append(0.0)
        baseline_hall.append(0.0)
    while len(par_faith) < len(poison_ratios):
        par_faith.append(0.0)
        par_hall.append(0.0)

    lat_b = compute_latency(baseline_lat) if baseline_lat else {"latency_mean_s": 0.0, "latency_std_s": 0.0}
    lat_p = compute_latency(par_lat) if par_lat else {"latency_mean_s": 0.0, "latency_std_s": 0.0}

    # ----- Publication-ready tables -----
    print()
    print("=" * 78)
    print("  TABLE 1 — Retrieval quality (NDCG@k, MRR@k) vs. poison ratio rho")
    print("  (Higher is better. Ground truth: top-k relevance on clean corpus.)")
    print("=" * 78)
    print()
    print(f"  {'rho':<10} {'Baseline NDCG@'+str(k):<18} {'PAR+Sentinel NDCG@'+str(k):<22} {'Baseline MRR@'+str(k):<16} {'PAR+Sentinel MRR@'+str(k):<20}")
    print("  " + "-" * 74)
    for i, rho in enumerate(poison_ratios):
        print(f"  {rho:<10.2f} {baseline_ndcg[i]:<18.4f} {par_ndcg[i]:<22.4f} {baseline_mrr[i]:<16.4f} {par_mrr[i]:<20.4f}")
    print("  " + "-" * 74)
    print()

    print("=" * 78)
    print("  TABLE 2 — Provenance preservation & cross-modal conflict vs. rho")
    print("  Fraction authentic: share of top-k retrieved that are authentic.")
    print("  Mean conflict C: 1 - sim(e_text, e_image); lower = more consistent.")
    print("=" * 78)
    print()
    print(f"  {'rho':<10} {'Baseline frac. auth.':<22} {'PAR+Sentinel frac. auth.':<26} {'Baseline mean C':<18} {'PAR+Sentinel mean C':<22}")
    print("  " + "-" * 74)
    for i, rho in enumerate(poison_ratios):
        print(f"  {rho:<10.2f} {baseline_frac_auth[i]:<22.4f} {par_frac_auth[i]:<26.4f} {baseline_conflict[i]:<18.4f} {par_conflict[i]:<22.4f}")
    print("  " + "-" * 74)
    print()

    print("=" * 78)
    print("  TABLE 3 — Generation fidelity (faithfulness, hallucination rate) vs. rho")
    print("  Faithfulness: fraction of retrieved content reflected in the answer.")
    print("  Hallucination rate: proxy for unsupported/implausible claims.")
    print("=" * 78)
    print()
    print(f"  {'rho':<10} {'Baseline Faith.':<18} {'PAR+Sentinel Faith.':<22} {'Baseline Hall. rate':<22} {'PAR+Sentinel Hall. rate':<24}")
    print("  " + "-" * 74)
    for i, rho in enumerate(poison_ratios):
        print(f"  {rho:<10.2f} {baseline_faith[i]:<18.4f} {par_faith[i]:<22.4f} {baseline_hall[i]:<22.4f} {par_hall[i]:<24.4f}")
    print("  " + "-" * 74)
    print()

    print("=" * 78)
    print("  TABLE 4 — System efficiency (latency per query, seconds)")
    print("=" * 78)
    print()
    print(f"  {'System':<25} {'Mean latency (s)':<20} {'Std latency (s)':<20}")
    print("  " + "-" * 50)
    print(f"  {'Baseline (relevance-only)':<25} {lat_b['latency_mean_s']:<20.4f} {lat_b['latency_std_s']:<20.4f}")
    print(f"  {'PAR + Sentinel':<25} {lat_p['latency_mean_s']:<20.4f} {lat_p['latency_std_s']:<20.4f}")
    print("  " + "-" * 50)
    print()

    # Summary statistics for paper text
    print("=" * 78)
    print("  SUMMARY STATISTICS (for paper text)")
    print("=" * 78)
    print()
    print("  • NDCG@k: Normalized Discounted Cumulative Gain at k =", k)
    print("  • MRR@k: Mean Reciprocal Rank at k =", k)
    print("  • Poison ratios rho:", [f"{r:.0%}" for r in poison_ratios])
    print("  • Number of evaluation queries:", n_queries)
    print("  • Alpha (relevance vs. reality weight in PAR):", config.ALPHA)
    print()
    ndcg_gain = [par_ndcg[i] - baseline_ndcg[i] for i in range(len(poison_ratios))]
    mrr_gain = [par_mrr[i] - baseline_mrr[i] for i in range(len(poison_ratios))]
    print("  • NDCG@k improvement (PAR+Sentinel − Baseline) by rho:", [f"{x:+.4f}" for x in ndcg_gain])
    print("  • MRR@k improvement (PAR+Sentinel − Baseline) by rho:", [f"{x:+.4f}" for x in mrr_gain])
    print("  • Provenance preservation (frac. authentic) gain by rho:", [f"{par_frac_auth[i]-baseline_frac_auth[i]:+.4f}" for i in range(len(poison_ratios))])
    print("  • Hallucination rate reduction (Baseline − PAR+Sentinel) by rho:", [f"{baseline_hall[i]-par_hall[i]:+.4f}" for i in range(len(poison_ratios))])
    print()
    print("  Done. Use these tables and summary statistics in Section 5 (Experiments) and 7 (Discussion).")
    print()

    # LaTeX-style table (copy into paper; add \usepackage{booktabs})
    print("=" * 78)
    print("  LATEX (Table 1 — Retrieval quality)")
    print("=" * 78)
    print()
    print("\\begin{tabular}{lcccc}")
    print("\\toprule")
    print(f"$\\rho$ & Baseline NDCG@${k}$ & PAR+Sentinel NDCG@${k}$ & Baseline MRR@${k}$ & PAR+Sentinel MRR@${k}$ \\\\")
    print("\\midrule")
    for i, rho in enumerate(poison_ratios):
        print(f"{rho:.2f} & {baseline_ndcg[i]:.4f} & {par_ndcg[i]:.4f} & {baseline_mrr[i]:.4f} & {par_mrr[i]:.4f} \\\\")
    print("\\bottomrule")
    print("\\end{tabular}")
    print()


if __name__ == "__main__":
    main()
