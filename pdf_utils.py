# pdf_utils.py

from typing import List, Dict, Any
from PyPDF2 import PdfReader
import re
import uuid


def read_pdf_text(file) -> List[Dict[str, Any]]:
    """
    Read a PDF file-like object and return list of
    {page_number, text} entries.
    """
    reader = PdfReader(file)
    pages = []
    for i, page in enumerate(reader.pages):
        raw_text = page.extract_text() or ""
        cleaned = normalize_whitespace(raw_text)
        pages.append({"page_number": i + 1, "text": cleaned})
    return pages


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{2,}", "\n\n", text)  # collapse many newlines
    text = re.sub(r"[ \t]+", " ", text)    # collapse spaces
    return text.strip()


def chunk_pages(
    pages: List[Dict[str, Any]],
    max_chars: int = 800,
    overlap: int = 100,
) -> List[Dict[str, Any]]:
    """
    Very simple chunking:
    - Walk through each page
    - Split by double newline (paragraphs)
    - Merge paragraphs up to max_chars with overlap
    Return list of {chunk_id, text, order, page_number}
    """
    chunks: List[Dict[str, Any]] = []
    order = 0

    for page in pages:
        page_number = page["page_number"]
        text = page["text"]
        if not text:
            continue

        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        buffer = ""
        for para in paragraphs:
            if not buffer:
                buffer = para
            elif len(buffer) + len(para) + 1 <= max_chars:
                buffer = buffer + "\n\n" + para
            else:
                # flush buffer as chunk
                if buffer.strip():
                    order += 1
                    chunks.append(
                        {
                            "chunk_id": f"{page_number}_{order}_{uuid.uuid4().hex[:8]}",
                            "text": buffer.strip(),
                            "order": order,
                            "page_number": page_number,
                        }
                    )
                # start new buffer with some overlap (take tail of previous)
                if overlap > 0 and len(buffer) > overlap:
                    tail = buffer[-overlap:]
                    buffer = tail + "\n\n" + para
                else:
                    buffer = para

        # flush last buffer on page
        if buffer.strip():
            order += 1
            chunks.append(
                {
                    "chunk_id": f"{page_number}_{order}_{uuid.uuid4().hex[:8]}",
                    "text": buffer.strip(),
                    "order": order,
                    "page_number": page_number,
                }
            )
            buffer = ""

    return chunks
