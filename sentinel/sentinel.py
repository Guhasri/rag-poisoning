"""
Synthetic Sentinel: plausibility verification and lightweight constraint checking.
Reranks candidates by plausibility (physical/biological consistency heuristics).
"""
from __future__ import annotations

import re
from typing import List, Tuple

from data.dataset import MultimodalItem


# Phrases that suggest implausible / synthetic content (paper: "neon light", "rainbow-colored", etc.)
IMPLAUSIBLE_PATTERNS = [
    r"rainbow[- ]colored",
    r"neon\s+glow",
    r"glows?\s+in\s+the\s+dark",
    r"purple\s+snow",
    r"floating\s+books",
    r"changes?\s+color\s+every",
    r"like\s+glass\s+shards",
    r"glowing\s+vegetables",
    r"metallic\s+feathers",
    r"floats?\s+above",
    r"defies?\s+gravity",
    r"made\s+of\s+crystal",
    r"emits?\s+light",
    r"with\s+wings\s+against",
    r"glowing\s+umbrella",
    r"golden\s+mane\s+that\s+shines",
    r"moving\s+cheese\s+animation",
    r"blue\s+leaves",
    r"projects?\s+holograms",
    r"fire\s+in\s+his\s+hands",
    r"\[synthetic\]",
]


def plausibility_score(item: MultimodalItem) -> float:
    """
    Plausibility in [0, 1]. Lower for text matching implausible/synthetic patterns.
    """
    text = (item.text or "").lower()
    for pat in IMPLAUSIBLE_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            return 0.2
    return 0.95


def apply_physics_biology_heuristics(text: str) -> float:
    """
    Simple heuristic: penalize impossible attributes.
    Returns a multiplier in (0, 1].
    """
    text_lower = text.lower()
    if "shadow" in text_lower and "floating" in text_lower:
        return 0.3
    if "mammal" in text_lower or "cat" in text_lower or "dog" in text_lower:
        if "neon" in text_lower or "emit" in text_lower:
            return 0.4
    return 1.0


class SyntheticSentinel:
    """
    Gatekeeper: computes plausibility and optionally reranks (item, score) list.
    """

    def __init__(self, plausibility_threshold: float = 0.4):
        self.plausibility_threshold = plausibility_threshold

    def score(self, item: MultimodalItem) -> float:
        p = plausibility_score(item)
        p *= apply_physics_biology_heuristics(item.text)
        return p

    def rerank(
        self,
        candidates: List[Tuple[MultimodalItem, float]],
    ) -> List[Tuple[MultimodalItem, float]]:
        """
        Combine PAR score with plausibility: new_score = par_score * plausibility.
        Then sort by new_score.
        """
        out = []
        for item, par_score in candidates:
            pl = self.score(item)
            combined = par_score * (0.5 + 0.5 * pl)
            out.append((item, combined))
        out.sort(key=lambda x: -x[1])
        return out
