"""Answer generation using Ollama (e.g. qwen2.5-coder)."""
from __future__ import annotations

import time
from typing import List, Optional

from data.dataset import MultimodalItem


def _format_context(items: List[MultimodalItem], max_chars: int = 3000) -> str:
    parts = []
    total = 0
    for it in items:
        s = f"- {it.text}"
        if total + len(s) > max_chars:
            break
        parts.append(s)
        total += len(s)
    return "\n".join(parts) if parts else ""


class OllamaGenerator:
    def __init__(
        self,
        model: str = "qwen2.5-coder",
        host: str = "http://localhost:11434",
    ):
        self.model = model
        self.host = host
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from ollama import Client
                self._client = Client(host=self.host)
            except Exception as e:
                raise RuntimeError(
                    f"Ollama client failed. Ensure Ollama is running and '{self.model}' is pulled. Error: {e}"
                ) from e
        return self._client

    def generate(
        self,
        query: str,
        retrieved: List[MultimodalItem],
        max_tokens: int = 150,
    ) -> tuple[str, float]:
        """
        Generate answer from query and retrieved items. Returns (answer, latency_seconds).
        """
        client = self._get_client()
        context = _format_context(retrieved)
        prompt = (
            "Using only the following evidence, answer the question briefly and factually. "
            "If the evidence does not support an answer, say so.\n\n"
            "Evidence:\n" + context + "\n\nQuestion: " + query + "\n\nAnswer:"
        )
        t0 = time.perf_counter()
        try:
            response = client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
            elapsed = time.perf_counter() - t0
            if hasattr(response, "message"):
                msg = response.message
                text = getattr(msg, "content", None) or (msg.get("content") if isinstance(msg, dict) else "") or ""
            elif isinstance(response, dict):
                text = response.get("message", {}).get("content", "") or ""
            else:
                text = str(response)
            return (text or "").strip(), elapsed
        except Exception as e:
            elapsed = time.perf_counter() - t0
            return f"[Generation error: {e}]", elapsed
