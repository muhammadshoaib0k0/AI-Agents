from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader


def load_text_file(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def load_pdf_file(file_obj: BinaryIO) -> str:
    reader = PdfReader(file_obj)
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split on paragraph boundaries first; only fall back to fixed-size windows
    for paragraphs that exceed chunk_size on their own.

    Overlap exists so a sentence near a chunk boundary isn't stranded without the
    context that comes right before it.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    for paragraph in paragraphs:
        if len(paragraph) <= chunk_size:
            chunks.append(paragraph)
            continue
        start = 0
        while start < len(paragraph):
            end = start + chunk_size
            chunks.append(paragraph[start:end])
            start = end - overlap
    return chunks
