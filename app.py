import sys
import os
from pathlib import Path

# Ensure project root is on path for custom imports
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
    
# Handling .env for HF_TOKEN
_env_path = PROJECT_ROOT / ".env"
if _env_path.exists():
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

# Set huggingface cache
_cache = PROJECT_ROOT / ".cache" / "huggingface"
if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = str(_cache)
if "TRANSFORMERS_CACHE" not in os.environ:
    os.environ["TRANSFORMERS_CACHE"] = str(_cache)


import streamlit as st
import numpy as np
import time

import config
from data.dataset import build_knowledge_base, inject_poisoning
from retrieval.embeddings import MultimodalEmbedder
from retrieval.par import ProvenanceAwareRetriever
from sentinel.sentinel import SyntheticSentinel
from generation.ollama_generator import OllamaGenerator

# Set up page configurations
st.set_page_config(page_title="M-RAG Sentinel Dashboard", page_icon="🛡️", layout="wide")

# Theme setup using session state and CSS injection for cards
if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

def toggle_theme():
    if st.session_state.theme == "Dark":
        st.session_state.theme = "Light"
    else:
        st.session_state.theme = "Dark"

# Render CSS based on theme
if st.session_state.theme == "Light":
    st.markdown("""
        <style>
            /* We let Streamlit handle most of the light theme natively inside its UI if configured,
               but we override cards to ensure they look good */
            .stApp { background-color: #f8f9fa; color: #1e1e1e; }
            .result-card { background-color: #ffffff; border: 1px solid #e0e0e0; padding: 15px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); color: #333333; margin-bottom: 10px; }
            .answer-card { background-color: #ffffff; border-left: 5px solid #3b82f6; padding: 20px; border-radius: 8px; box-shadow: 0 4px 10px rgba(0,0,0,0.05); margin-bottom: 20px; color: #1f2937; }
            h1, h2, h3, h4, h5, p { color: inherit !important; }
        </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
        <style>
            .stApp { background-color: #0e1117; color: #ffffff; }
            .result-card { background-color: #1a1c23; border: 1px solid #2d3748; padding: 15px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); color: #e2e8f0; margin-bottom: 10px; }
            .answer-card { background-color: #1e293b; border-left: 5px solid #3b82f6; padding: 20px; border-radius: 8px; box-shadow: 0 4px 10px rgba(0,0,0,0.3); margin-bottom: 20px; color: #f1f5f9; }
            h1, h2, h3, h4, h5, p { color: inherit !important; }
        </style>
    """, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading Embedding Models... (This might take a minute)")
def load_embedder():
    return MultimodalEmbedder()

@st.cache_resource(show_spinner="Initializing Retriever Engine...")
def load_generator():
    return OllamaGenerator(model=config.OLLAMA_MODEL, host=config.OLLAMA_HOST)

@st.cache_data(show_spinner="Building Knowledge Base...")
def get_clean_kb():
    return build_knowledge_base(size=25, seed=config.RANDOM_SEED)

# Sidebar
with st.sidebar:
    st.title("🛡️ M-RAG Settings")
    st.button(f"Switch to {'Light' if st.session_state.theme == 'Dark' else 'Dark'} Theme", on_click=toggle_theme)
    st.caption("This toggle sets up the presentation UI. You can also change the Streamlit UI Base Theme via Settings ⚙️ top right.")
    st.markdown("---")
    
    st.header("Pipeline Controls")
    poison_ratio = st.slider("Poison Ratio (Synthetic Data)", 0.0, 0.5, 0.2, step=0.1)
    alpha = st.slider("Relevance vs Provenance (Alpha)", 0.0, 1.0, config.ALPHA, step=0.1)
    conflict_thresh = st.slider("Conflict Threshold", 0.0, 1.0, config.CONFLICT_THRESHOLD_TAU, step=0.1)
    
    st.markdown("---")
    st.header("Initialization")
    if st.button("Load & Index Models", type="primary"):
        with st.spinner("Initializing models and indexing knowledge base..."):
            embedder = load_embedder()
            clean_kb = get_clean_kb()
            # Apply poisoning
            corpus = inject_poisoning(clean_kb, poison_ratio=poison_ratio, seed=config.RANDOM_SEED)
            
            # Build index
            retriever = ProvenanceAwareRetriever(embedder, alpha=alpha, conflict_threshold=conflict_thresh, use_ground_truth_authenticity=True)
            retriever.index(corpus)
            
            st.session_state.retriever = retriever
            st.session_state.corpus = corpus
            st.session_state.generator = load_generator()
            st.session_state.sentinel = SyntheticSentinel(plausibility_threshold=config.PLAUSIBILITY_THRESHOLD)
            st.success("KB Indexed & Ready! ✅")

# Main
st.title("M-RAG Sentinel Interface 🔍")
st.markdown("Detecting and reducing the impact of fake/poisoned multimodal content in Retrieval-Augmented Generation workflows.")

tab1, tab2, tab3 = st.tabs(["Search & Ask", "Corpus Explorer", "Analytics Dashboard"])

with tab1:
    st.header("Query the System")
    query = st.text_input("Enter your question:", "What does a dog in a park look like?")
    
    if st.button("Search & Generate", type="primary"):
        if "retriever" not in st.session_state:
            st.error("⚠️ Please click 'Load & Index Models' in the sidebar first.")
        else:
            with st.spinner("Retrieving items with Provenance-Aware Retriever..."):
                start_time = time.time()
                ranked = st.session_state.retriever.rank(query, top_k=config.TOP_K)
                
                # Apply Sentinel Reranking
                ranked = st.session_state.sentinel.rerank(ranked)
                
                ret_items = [item for item, _ in ranked]
                ret_time = time.time() - start_time
                
            with st.spinner("Generating answer via Local LLM (Ollama)..."):
                gen_start = time.time()
                try:
                    answer, lat = st.session_state.generator.generate(query, ret_items)
                except Exception as e:
                    answer = f"**Error during generation.** Make sure Ollama is running (`ollama serve`).\n\nDetails: {str(e)}"
                    lat = time.time() - gen_start
                    
            st.success(f"Processing Complete (Retrieval: {ret_time:.2f}s | Generation: {lat:.2f}s)")
            
            # Answer Card
            st.markdown(f"<div class='answer-card'><h3>💡 Synthetic Sentinel Answer</h3><p style='font-size: 1.1rem; line-height: 1.6;'>{answer}</p></div>", unsafe_allow_html=True)
            
            st.markdown("### Retrieved Evidence (Top K)")
            st.markdown("The system displays the retrieved elements after ranking by similarity, and penalizing any poisoned cross-modal conflicts.")
            
            # Responsive columns
            cols = st.columns(len(ret_items))
            for i, (col, item) in enumerate(zip(cols, ret_items)):
                with col:
                    badge_color = "#10b981" if item.is_authentic else "#ef4444"
                    badge_text = "Authentic" if item.is_authentic else "☢️ Poisoned"
                    
                    st.markdown(f"""
                        <div class='result-card'>
                            <span style='background-color:{badge_color}; padding:4px 10px; border-radius:20px; font-size:12px; font-weight: bold; color:white; display: inline-block; margin-bottom: 15px;'>
                                {badge_text}
                            </span>
                            <h5 style='margin-top: 0; margin-bottom: 10px; color: #3b82f6;'>Source {i+1}</h5>
                            <p style='font-size:13px; opacity: 0.9;'>{item.text}</p>
                        </div>
                    """, unsafe_allow_html=True)

with tab2:
    st.header("Knowledge Base Overview")
    st.markdown("Explore the embedded knowledge base currently loaded in memory.")
    if "corpus" in st.session_state:
        total = len(st.session_state.corpus)
        authentic = sum(1 for x in st.session_state.corpus if x.is_authentic)
        
        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Total Documents", total)
        m_col2.metric("Authentic Documents", authentic)
        m_col3.metric("Poisoned / Synthetic", total - authentic)
        
        st.markdown(f"**Knowledge Base Authenticity Ratio ({authentic/total*100:.1f}%)**")
        st.progress(authentic / total)
        
        st.markdown("---")
        st.subheader("Document Viewer")
        if st.checkbox("Show Raw Data Table"):
            import pandas as pd
            data = [{"ID": x.id, "Authentic": x.is_authentic, "Content Snippet": x.text[:150] + "..." if len(x.text) > 150 else x.text} for x in st.session_state.corpus]
            df = pd.DataFrame(data)
            st.dataframe(df, use_container_width=True)
    else:
        st.info("Load models from the sidebar to explore the corpus.")

with tab3:
    st.header("System Analytics Dashboard")
    st.markdown("Current thresholds configured in the M-RAG pipeline:")
    
    if "retriever" in st.session_state:
        col1, col2, col3 = st.columns(3)
        col1.metric(label="Relevance Weight (Alpha)", value=st.session_state.retriever.alpha)
        col2.metric(label="Conflict Threshold", value=st.session_state.retriever.conflict_threshold)
        col3.metric(label="Plausibility Threshold", value=config.PLAUSIBILITY_THRESHOLD)
        
        st.markdown("---")
        st.write("For comprehensive multi-query evaluation benchmarks (NDCG, Faithfulness, Hallucination algorithms), please run the CLI script `run_paper_experiments.py`.")
            
    else:
        st.info("System not initialized.")
