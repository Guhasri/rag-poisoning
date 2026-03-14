"""
Vector DB wrapper (Chroma) for text embeddings. Used for scalable retrieval when enabled.
Image embeddings stay in-memory for PAR conflict scoring.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


class ChromaVectorDB:
    """
    Persist text embeddings in Chroma; optional image-embedding side storage by id.
    """

    def __init__(self, persist_dir: Path, collection_name: str = "mrag_text"):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._collection = None
        self._id_to_image_embedding: Dict[str, np.ndarray] = {}

    def _get_collection(self):
        if self._collection is not None:
            return self._collection
        try:
            import chromadb
            from chromadb.config import Settings
            client = chromadb.PersistentClient(path=str(self.persist_dir), settings=Settings(anonymized_telemetry=False))
            self._collection = client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "M-RAG text embeddings"},
            )
            return self._collection
        except ImportError as e:
            raise RuntimeError("Install chromadb: pip install chromadb") from e

    def add(
        self,
        ids: List[str],
        embeddings: np.ndarray,
        metadatas: Optional[List[dict]] = None,
    ) -> None:
        """Add text embeddings to Chroma."""
        coll = self._get_collection()
        coll.add(
            ids=ids,
            embeddings=embeddings.astype(np.float32).tolist(),
            metadatas=metadatas or [{}] * len(ids),
        )

    def set_image_embeddings(self, id_to_embedding: Dict[str, np.ndarray]) -> None:
        """Store image embeddings by id (in-memory, for PAR conflict)."""
        self._id_to_image_embedding = dict(id_to_embedding)

    def get_image_embedding(self, id: str) -> Optional[np.ndarray]:
        return self._id_to_image_embedding.get(id)

    def query(
        self,
        query_embedding: np.ndarray,
        n_results: int = 20,
    ) -> List[str]:
        """Return document ids sorted by similarity (highest first)."""
        coll = self._get_collection()
        result = coll.query(
            query_embeddings=[query_embedding.astype(np.float32).tolist()],
            n_results=n_results,
        )
        if result and result["ids"] and len(result["ids"]) > 0:
            return list(result["ids"][0])
        return []

    def clear(self) -> None:
        """Delete collection and re-create (for rebuild)."""
        try:
            import chromadb
            client = chromadb.PersistentClient(path=str(self.persist_dir))
            try:
                client.delete_collection(self.collection_name)
            except Exception:
                pass
            self._collection = None
            self._id_to_image_embedding.clear()
        except ImportError:
            pass
