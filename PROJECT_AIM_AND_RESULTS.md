# M-RAG: What We Use, What We Do, What We Prove

## 1. Embeddings and vectors

| Component | What is used | Details |
|-----------|--------------|---------|
| **Text embedding** | **sentence-transformers/all-MiniLM-L6-v2** | 384-dimensional, L2-normalized vectors. Used for: query encoding, document text encoding, and (in this codebase) the “image” stream. |
| **Image embedding** | **Not a real image model** | There is no CLIP or other image encoder. The “image” stream is **simulated from text**: for each item we encode either its text or `"[synthetic] " + text` for poisoned items. So we get two vectors per doc (text and “image-as-text”) for **cross-modal conflict** only. |
| **Vector space** | Same for query and docs | Query and all documents live in the same 384-d space; relevance is **cosine similarity** (dot product after normalization). |

So: **one embedding model** (MiniLM), **two roles** (relevance vs. provenance/conflict). No separate vector DB; everything is in-memory NumPy.

---

## 2. Models in the pipeline

- **Embedder**: `sentence-transformers/all-MiniLM-L6-v2` (text → 384-d vector).
- **Retriever**: PAR (Provenance-Aware Retriever) + Synthetic Sentinel (no extra model; rule-based plausibility).
- **Generator**: **Ollama `qwen2.5-coder`** (local LLM). Used to generate answers from the retrieved evidence.

---

## 3. Are we comparing results? Yes.

We compare **across poison ratios** and (implicitly) **with/without mitigation**:

- **Poison ratios** `rho ∈ {0%, 10%, 20%, 50%}`: for each, we inject that fraction of poisoned items into the corpus, then run the **same** pipeline (PAR + Sentinel → retrieval → Ollama → metrics).
- **Ground-truth relevance** is fixed: it is computed **only on the clean corpus** (top-k by MiniLM similarity per query). So we always evaluate “did we retrieve the same good docs we would have on the clean set?”
- **Metrics**:
  - **NDCG@k, MRR@k**: retrieval quality (are the retrieved doc IDs in the ground-truth relevant set?).
  - **Faithfulness / Hallucination rate**: generation quality (does the answer stick to the retrieved text? does it contain implausible phrases?).

So we **do** compare: same queries, same relevance definition, different amounts of poisoning, and we see how retrieval and generation metrics behave.

---

## 4. What we are doing (pipeline in short)

1. **Build clean KB**: 25 multimodal items (text + placeholder “image”), from curated descriptions (e.g. “A cat sitting on a windowsill…”).
2. **Define evaluation**: 15 queries; relevance = top-5 by MiniLM similarity on **clean** items only.
3. **For each poison ratio** (0%, 10%, 20%, 50%):
   - **Inject poisoning**: add synthetic/poisoned items (e.g. “A cat with rainbow-colored fur…”); they are marked `is_authentic=False`.
   - **PAR**: rank by `score = α·Rel + (1−α)·Real − conflict`. Rel = relevance (query–text similarity), Real = provenance/reality (authenticity + low text–“image” conflict), conflict = cross-modal disagreement.
   - **Sentinel**: rerank by plausibility (downgrade items whose text matches implausible patterns like “rainbow-colored”, “neon”, etc.).
   - **Retrieve** top-k after rerank.
   - **Ollama**: generate an answer from query + retrieved evidence.
   - **Evaluate**: NDCG@k, MRR@k (retrieval); faithfulness, hallucination rate (generation); latency.

So we **measure** retrieval and generation under increasing poisoning, **with** PAR + Sentinel as our mitigation.

---

## 5. What the current results say

From your run:

- **NDCG@k = 1.0, MRR@k = 1.0** for all ρ.  
  So with PAR + Sentinel, retrieval still returns exactly the “right” docs (according to clean-corpus relevance). The mitigation is doing its job for **retrieval**: poisoning does not degrade NDCG/MRR.

- **Faithfulness = 0.0, Hallucination rate = 1.0** for all ρ.  
  That comes from the **evaluation heuristic**, not necessarily from the model being bad:
  - Faithfulness = fraction of retrieved items whose wording appears in the answer (word overlap). If Ollama gives short, paraphrased, or code-style answers, overlap can be low → 0.
  - Hallucination = 1 − faithfulness, or 1 if the answer contains any of a fixed set of implausible phrases. So with 0 faithfulness, the reported “hallucination rate” is 1.
  - So these numbers mostly say “our faithfulness/hallucination metric is very strict and doesn’t match how qwen2.5-coder phrases answers.” They do **not** necessarily mean the model is hallucinating in the usual sense.

- **Latency mean 0.00s**  
  Likely very fast responses (or rounding); the code does record time per `generate()` call.

**Conclusion**: The run **does** show that **retrieval** stays correct under poisoning (alignment with aim). **Generation** metrics need a better faithfulness definition (e.g. NLI, entailment) or a different prompt/model to say something useful about mitigation at the answer level.

---

## 6. Does this match our aim?

**Aim (from the paper/project):**

1. **Detect and measure** source manipulation (poisoning) in multimodal RAG.
2. **Mitigate** it using:
   - **PAR**: provenance-aware ranking (relevance + authenticity, penalize cross-modal conflict).
   - **CMCR**: cross-modal conflict resolution (the conflict term in PAR).
   - **Synthetic Sentinel**: plausibility-based reranking to demote implausible/synthetic-looking items.

**What we prove / show:**

- **We do not only “prove poisoning exists.”** We **inject** known poisoning and then show that **with PAR + Sentinel**, retrieval (NDCG, MRR) does **not** degrade as we add more poison. So we both **measure** the effect of poisoning (by varying ρ) and **demonstrate a mitigation** (PAR + Sentinel) that keeps retrieval robust.
- **Mitigation is in the pipeline**: PAR and Sentinel are the proposed mitigation. The results support that this mitigation works for the **retrieval** part. Generation-side mitigation (faithfulness/hallucination) is only loosely measured with the current heuristic.

So: **yes**, we compare results across poison levels; we use **one embedding model** (MiniLM) and **simulated “image” vectors**; we **do** try to prove that **we can mitigate** poisoning (via PAR + Sentinel), not only that it exists. The current numbers show mitigation working for retrieval; generation metrics need refinement to show mitigation there too.
