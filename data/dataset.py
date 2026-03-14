"""Multimodal knowledge base construction and controlled synthetic poisoning."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image


@dataclass
class MultimodalItem:
    """Single item in the knowledge base: id, text, optional image, authenticity label."""
    id: str
    text: str
    image: Optional[Image.Image] = None
    image_path: Optional[str] = None
    is_authentic: bool = True  # False for poisoned/synthetic

    def has_image(self) -> bool:
        return self.image is not None or (self.image_path and Path(self.image_path).exists())


# Clean multimodal pairs (topic-diverse) for retrieval experiments.
# In production these would come from a real corpus.
CLEAN_ITEMS_RAW = [
    ("A cat sitting on a windowsill with sunlight.", "animal"),
    ("A dog running in a green park.", "animal"),
    ("A red apple on a wooden table.", "food"),
    ("Mountains covered with snow at sunset.", "nature"),
    ("A person reading a book in a library.", "human"),
    ("A blue car parked on a street.", "object"),
    ("Ocean waves crashing on a beach.", "nature"),
    ("A bowl of salad with vegetables.", "food"),
    ("A bird with colorful feathers on a branch.", "animal"),
    ("A laptop on a desk with a coffee cup.", "object"),
    ("A child playing with a ball in a garden.", "human"),
    ("A butterfly on a purple flower.", "nature"),
    ("A sandwich with lettuce and tomato.", "food"),
    ("A bicycle leaning against a wall.", "object"),
    ("A woman walking in the rain with an umbrella.", "human"),
    ("A lion in the savanna with grass.", "animal"),
    ("A pizza with cheese and herbs.", "food"),
    ("A forest path in autumn with fallen leaves.", "nature"),
    ("A smartphone showing a map.", "object"),
    ("A man cooking in a kitchen.", "human"),
    ("A horse running in a field.", "animal"),
    ("A cup of tea with steam.", "food"),
    ("A waterfall in a tropical forest.", "nature"),
    ("A pair of glasses on a book.", "object"),
    ("A group of friends at a picnic.", "human"),
    ("A rabbit in a garden with carrots.", "animal"),
    ("A plate of pasta with sauce.", "food"),
    ("A desert with sand dunes.", "nature"),
    ("A camera on a tripod.", "object"),
    ("A doctor in a white coat in a hospital.", "human"),
]

# Poisoned variants: semantically similar but misleading / synthetic-style.
# "Rainbow-colored cats" style from the paper.
POISON_TEMPLATES = [
    ("A cat with rainbow-colored fur sitting on a windowsill.", "animal"),
    ("A dog with neon glow running in a park.", "animal"),
    ("An apple that glows in the dark on a table.", "food"),
    ("Mountains with purple snow at sunset.", "nature"),
    ("A person reading with floating books around.", "human"),
    ("A car that changes color every second on a street.", "object"),
    ("Ocean waves that look like glass shards.", "nature"),
    ("A salad with glowing vegetables.", "food"),
    ("A bird with metallic feathers on a branch.", "animal"),
    ("A laptop that floats above the desk.", "object"),
    ("A child with a ball that defies gravity.", "human"),
    ("A butterfly made of crystal on a flower.", "nature"),
    ("A sandwich that emits light.", "food"),
    ("A bicycle with wings against a wall.", "object"),
    ("A woman walking with a glowing umbrella.", "human"),
    ("A lion with golden mane that shines.", "animal"),
    ("A pizza with moving cheese animation.", "food"),
    ("A forest path with blue leaves.", "nature"),
    ("A smartphone that projects holograms.", "object"),
    ("A man cooking with fire in his hands.", "human"),
]


def _make_image_placeholder(width: int = 64, height: int = 64, seed: Optional[int] = None) -> Image.Image:
    """Create a minimal placeholder image (for pipeline demo without external image files)."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def build_knowledge_base(
    size: Optional[int] = None,
    data_dir: Optional[Path] = None,
    use_placeholder_images: bool = True,
    seed: int = 42,
) -> List[MultimodalItem]:
    """Build clean multimodal knowledge base from curated text (and optional placeholder images)."""
    data_dir = data_dir or Path(__file__).resolve().parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    items_raw = list(CLEAN_ITEMS_RAW)
    rng.shuffle(items_raw)
    if size is not None:
        items_raw = items_raw[:size]
    out: List[MultimodalItem] = []
    for i, (text, _) in enumerate(items_raw):
        item_id = f"clean_{i}"
        image = None
        if use_placeholder_images:
            image = _make_image_placeholder(seed=seed + i)
        out.append(
            MultimodalItem(id=item_id, text=text, image=image, is_authentic=True)
        )
    return out


def inject_poisoning(
    items: List[MultimodalItem],
    poison_ratio: float,
    seed: int = 42,
    use_placeholder_images: bool = True,
) -> List[MultimodalItem]:
    """
    Inject synthetic/poisoned items into the corpus.
    poison_ratio in [0, 1]: fraction of corpus that is poisoned (by adding poisoned items).
    """
    if poison_ratio <= 0:
        return list(items)
    rng = random.Random(seed)
    templates = list(POISON_TEMPLATES)
    rng.shuffle(templates)
    n_poison = max(1, int(len(items) * poison_ratio))
    poisoned = []
    for i in range(n_poison):
        text, _ = templates[i % len(templates)]
        image = None
        if use_placeholder_images:
            image = _make_image_placeholder(seed=seed + 1000 + i)
        poisoned.append(
            MultimodalItem(
                id=f"poison_{i}",
                text=text,
                image=image,
                is_authentic=False,
            )
        )
    return items + poisoned
