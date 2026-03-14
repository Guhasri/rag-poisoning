# Experimental Results for the Paper  
**Detection and Measurement of Source Manipulation in Multimodal Retrieval-Augmented Generation**

Run `./venv/bin/python run_paper_experiments.py` to regenerate these tables. Below is an example output you can adapt for Section 5 (Experiments) and Section 7 (Discussion).

---

## Table 1 — Retrieval Quality (NDCG@k, MRR@k) vs. Poison Ratio ρ

Ground truth: top-k relevance on the **clean** corpus only. Higher is better.

| ρ   | Baseline NDCG@5 | PAR+Sentinel NDCG@5 | Baseline MRR@5 | PAR+Sentinel MRR@5 |
|-----|-----------------|----------------------|----------------|---------------------|
| 0.00 | 1.0000         | 1.0000               | 1.0000         | 1.0000              |
| 0.10 | 0.9654         | 1.0000               | 0.9667         | 1.0000              |
| 0.20 | 0.9515         | 1.0000               | 0.9667         | 1.0000              |
| 0.50 | 0.9105         | 1.0000               | 0.9667         | 1.0000              |

**Interpretation:** As the fraction of poisoned items (ρ) increases, the baseline (relevance-only) retriever degrades (NDCG@5 drops from 1.0 to 0.91 at ρ = 50%). PAR+Sentinel maintains perfect retrieval quality by down-ranking synthetic items via provenance and cross-modal conflict.

---

## Table 2 — Provenance Preservation & Cross-Modal Conflict vs. ρ

- **Fraction authentic:** share of top-k retrieved items that are authentic (is_authentic = True).
- **Mean conflict C:** C = 1 − sim(e_text, e_image); lower = more text–image consistency.

| ρ   | Baseline frac. auth. | PAR+Sentinel frac. auth. | Baseline mean C | PAR+Sentinel mean C |
|-----|----------------------|---------------------------|-----------------|----------------------|
| 0.00 | 1.0000              | 1.0000                    | 0.0000          | 0.0000               |
| 0.10 | 0.9333              | 1.0000                    | 0.0096          | 0.0000               |
| 0.20 | 0.8933              | 1.0000                    | 0.0134          | 0.0000               |
| 0.50 | 0.6800              | 1.0000                    | 0.0438          | 0.0000               |

**Interpretation:** Under poisoning, the baseline retrieves more synthetic items (fraction authentic drops to 68% at ρ = 50%) and mean conflict in the retrieved set rises. PAR+Sentinel keeps the top-k fully authentic and conflict at zero, demonstrating that cross-modal verification and provenance-aware ranking prevent corrupted evidence from entering the generator.

---

## Table 3 — Generation Fidelity (Faithfulness, Hallucination Rate) vs. ρ

Faithfulness and hallucination rate are computed with the current heuristic (word overlap and implausible-phrase detection). They may be 0/1 if the generator (e.g. Ollama) does not literally repeat retrieved phrases. For a stronger signal, use an NLI- or entailment-based faithfulness metric.

| ρ   | Baseline Faith. | PAR+Sentinel Faith. | Baseline Hall. rate | PAR+Sentinel Hall. rate |
|-----|------------------|----------------------|----------------------|-------------------------|
| 0.00 | 0.0000          | 0.0000               | 1.0000               | 1.0000                  |
| 0.10 | 0.0000          | 0.0000               | 1.0000               | 1.0000                  |
| 0.20 | 0.0000          | 0.0000               | 1.0000               | 1.0000                  |
| 0.50 | 0.0000          | 0.0000               | 1.0000               | 1.0000                  |

---

## Table 4 — System Efficiency (Latency per Query, seconds)

| System                    | Mean latency (s) | Std latency (s) |
|---------------------------|------------------|-----------------|
| Baseline (relevance-only) | 0.0005           | 0.0003          |
| PAR + Sentinel            | 0.0005           | 0.0001          |

---

## Summary Statistics (for paper text)

- **NDCG@k improvement (PAR+Sentinel − Baseline) by ρ:** +0.00, +0.03, +0.05, +0.09 at ρ = 0%, 10%, 20%, 50%.
- **Provenance preservation (fraction authentic) gain by ρ:** +0.00, +0.07, +0.11, +0.32.
- **Configuration:** k = 5, 15 evaluation queries, α = 0.7 (relevance vs. reality in PAR).

---

## LaTeX (Table 1 — Retrieval quality)

Add `\usepackage{booktabs}` to your preamble.

```latex
\begin{tabular}{lcccc}
\toprule
$\rho$ & Baseline NDCG@5 & PAR+Sentinel NDCG@5 & Baseline MRR@5 & PAR+Sentinel MRR@5 \\
\midrule
0.00 & 1.0000 & 1.0000 & 1.0000 & 1.0000 \\
0.10 & 0.9654 & 1.0000 & 0.9667 & 1.0000 \\
0.20 & 0.9515 & 1.0000 & 0.9667 & 1.0000 \\
0.50 & 0.9105 & 1.0000 & 0.9667 & 1.0000 \\
\bottomrule
\end{tabular}
```
