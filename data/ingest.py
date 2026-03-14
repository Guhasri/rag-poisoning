"""
Ingest real data: REAL/FAKE images from archive (1)/test, and PDFs from data/raw/pdfs.
Produces MultimodalItem list for the pipeline.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from data.dataset import MultimodalItem


# Image extensions we accept
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _find_archive_test_dir(images_dir: Path) -> Optional[Path]:
    """Find archive (1)/test or archive/test under images_dir."""
    for name in ("archive (1)", "archive(1)", "archive"):
        candidate = images_dir / name / "test"
        if candidate.is_dir():
            return candidate
    return None


def load_real_fake_images(
    images_dir: Path,
    max_real: Optional[int] = None,
    max_fake: Optional[int] = None,
) -> List[MultimodalItem]:
    """
    Load images from archive (1)/test/REAL and test/FAKE.
    REAL -> is_authentic=True, FAKE -> is_authentic=False.
    """
    items: List[MultimodalItem] = []
    archive_test = _find_archive_test_dir(images_dir)
    if not archive_test:
        return items

    for label, is_authentic in (("REAL", True), ("FAKE", False)):
        folder = archive_test / label
        if not folder.is_dir():
            continue
        max_n = max_real if is_authentic else max_fake
        paths: List[Path] = []
        for p in folder.iterdir():
            if p.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(p)
        paths.sort(key=lambda p: p.name)
        if max_n is not None:
            paths = paths[:max_n]
        for i, p in enumerate(paths):
            item_id = f"img_{label.lower()}_{i}"
            # Use filename as placeholder text; can be replaced by BLIP caption later
            text = f"Image from {'real' if is_authentic else 'synthetic'} set: {p.stem}"
            items.append(
                MultimodalItem(
                    id=item_id,
                    text=text,
                    image_path=str(p.resolve()),
                    is_authentic=is_authentic,
                )
            )
    return items


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract text from a PDF file. Uses PyMuPDF if available, else pypdf."""
    text_parts: List[str] = []
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(pdf_path)
        for page in doc:
            text_parts.append(page.get_text())
        doc.close()
        return "\n\n".join(text_parts).strip()
    except ImportError:
        try:
            from pypdf import PdfReader
            reader = PdfReader(pdf_path)
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    text_parts.append(t)
            return "\n\n".join(text_parts).strip()
        except ImportError:
            return f"[PDF: {pdf_path.name}]"


def load_pdfs(
    pdfs_dir: Path,
    max_pdfs: Optional[int] = None,
    min_text_len: int = 50,
) -> List[MultimodalItem]:
    """Load PDFs, extract text, one MultimodalItem per PDF (no image)."""
    items: List[MultimodalItem] = []
    if not pdfs_dir.is_dir():
        return items
    paths = sorted(pdfs_dir.glob("*.pdf"))
    if max_pdfs is not None:
        paths = paths[:max_pdfs]
    for i, p in enumerate(paths):
        text = extract_text_from_pdf(p)
        if len(text) < min_text_len:
            text = f"Document {p.stem} (extracted text too short)."
        item_id = f"pdf_{i}"
        items.append(
            MultimodalItem(
                id=item_id,
                text=text[:20000],  # cap length for embedding
                image_path=None,
                is_authentic=True,
            )
        )
    return items


def caption_images_with_blip(items: List[MultimodalItem]) -> None:
    """
    In-place: set item.text from BLIP caption when item has image_path.
    Requires transformers and a small BLIP model.
    """
    try:
        from transformers import pipeline
        from PIL import Image
    except ImportError:
        return
    try:
        pipe = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")
    except Exception:
        return
    for it in items:
        if not it.image_path or not Path(it.image_path).exists():
            continue
        try:
            img = Image.open(it.image_path).convert("RGB")
            out = pipe(img, max_new_tokens=30)
            if out and isinstance(out, list) and len(out) > 0:
                cap = out[0].get("generated_text") or str(out[0])
                it.text = cap
        except Exception:
            pass


def load_raw_corpus(
    images_dir: Path,
    pdfs_dir: Path,
    max_real: Optional[int] = None,
    max_fake: Optional[int] = None,
    max_pdfs: Optional[int] = None,
    caption_images: bool = False,
) -> List[MultimodalItem]:
    """
    Build full corpus from raw data: REAL + FAKE images and PDFs.
    If caption_images=True, run BLIP on image items to set text (slower).
    """
    items: List[MultimodalItem] = []
    items.extend(load_real_fake_images(images_dir, max_real=max_real, max_fake=max_fake))
    items.extend(load_pdfs(pdfs_dir, max_pdfs=max_pdfs))
    if caption_images:
        caption_images_with_blip(items)
    return items
