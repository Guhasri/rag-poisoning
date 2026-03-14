"""Dual-stream embeddings: semantic (relevance) and provenance-aware (authenticity) signals."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from data.dataset import MultimodalItem


def _normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n = np.where(n > 1e-12, n, 1.0)
    return x / n


class MultimodalEmbedder:
    """
    Produces text and image embeddings for relevance and provenance (cross-modal conflict).
    - use_clip_multimodal=False: MiniLM for text, simulated image-from-text (original).
    - use_clip_multimodal=True: CLIP for both text and real images (same vector space).
    """

    def __init__(
        self,
        text_model_name: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,
        use_clip_multimodal: bool = False,
        clip_model_name: str = "clip-ViT-B-32",
    ):
        from sentence_transformers import SentenceTransformer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_clip = False
        if use_clip_multimodal:
            try:
                self.text_encoder = SentenceTransformer(clip_model_name, device=self.device)
                self.use_clip = True
            except Exception as e:
                import warnings
                warnings.warn(
                    f"CLIP model '{clip_model_name}' failed to load ({e}). "
                    "Using text-only encoder; image stream will be simulated from text."
                )
                self.text_encoder = SentenceTransformer(text_model_name, device=self.device)
        else:
            self.text_encoder = SentenceTransformer(text_model_name, device=self.device)
        self.dim = self.text_encoder.get_sentence_embedding_dimension()
        if self.dim is None and self.use_clip:
            self.dim = 512  # CLIP ViT-B/32 default

    def encode_text(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        out = self.text_encoder.encode(texts, batch_size=batch_size, convert_to_numpy=True)
        return _normalize(np.asarray(out, dtype=np.float32))

    def encode_image_as_text(self, items: List[MultimodalItem]) -> np.ndarray:
        """
        When not using CLIP: simulate image embedding from text (poisoned -> [synthetic] prefix).
        When using CLIP: not used; encode_documents uses real image encoding.
        """
        texts = []
        for it in items:
            if not it.is_authentic:
                texts.append("[synthetic] " + it.text)
            else:
                texts.append(it.text)
        return self.encode_text(texts)

    def _encode_images_from_paths(self, items: List[MultimodalItem], batch_size: int = 16) -> np.ndarray:
        """Load images from item.image_path and encode with CLIP. Items without image use text as fallback."""
        result = np.zeros((len(items), self.dim), dtype=np.float32)
        image_list: List[Image.Image] = []
        image_indices: List[int] = []
        for j, it in enumerate(items):
            if it.image_path and Path(it.image_path).exists():
                try:
                    img = Image.open(it.image_path).convert("RGB")
                    image_list.append(img)
                    image_indices.append(j)
                except Exception:
                    pass
        if image_list:
            try:
                from tqdm import tqdm
                it_range = tqdm(
                    range(0, len(image_list), batch_size),
                    desc="Encoding images",
                    unit="batch",
                )
            except ImportError:
                it_range = range(0, len(image_list), batch_size)
            for start in it_range:
                batch = image_list[start : start + batch_size]
                vecs = self.text_encoder.encode(
                    batch, convert_to_numpy=True, show_progress_bar=False
                )
                for k in range(len(batch)):
                    result[image_indices[start + k]] = vecs[k]
        no_image = [j for j in range(len(items)) if j not in image_indices]
        if no_image:
            text_emb = self.encode_text([items[j].text for j in no_image])
            for k, j in enumerate(no_image):
                result[j] = text_emb[k]
        return _normalize(result)

    def encode_documents(
        self,
        items: List[MultimodalItem],
        batch_size: int = 32,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (text_embeddings, image_embeddings), both (N, dim).
        With CLIP: image_embeddings from real images when image_path set, else from text.
        """
        texts = [it.text for it in items]
        e_t = self.encode_text(texts, batch_size=batch_size)
        if self.use_clip and any(it.has_image() for it in items):
            e_i = self._encode_images_from_paths(items, batch_size=min(16, batch_size))
        else:
            e_i = self.encode_image_as_text(items)
        return e_t, e_i

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_text([query])[0]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N, D), b: (D,) or (M, D). Returns (N,) or (N, M)."""
    if b.ndim == 1:
        return np.dot(a, b)
    return np.dot(a, b.T)
