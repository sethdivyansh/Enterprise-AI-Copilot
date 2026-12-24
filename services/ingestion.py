
"""Offline parsing and incremental synchronization; no API key required."""

import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import fitz


@dataclass(frozen=True)
class ParsedPDF:
    document: str
    file_hash: str
    pages: tuple[str, ...]


def parse_pdf(path: Path) -> ParsedPDF:
    path = Path(path)
    raw = path.read_bytes()
    pages = []

    with fitz.open(stream=raw, filetype="pdf") as pdf:
        if pdf.needs_pass or len(pdf) == 0:
            raise ValueError(f"Encrypted or empty PDF: {path.name}")

        for page_number, page in enumerate(pdf, start=1):
            # Preserve line and paragraph boundaries; normalize horizontal whitespace.
            text = page.get_text("text", sort=True)
            text = text.replace("\r\n", "\n").replace("\r", "\n")

            lines = [
                re.sub(r"[^\S\n]+", " ", line).strip()
                for line in text.split("\n")
            ]

            text = "\n".join(lines).strip()

            if not text:
                raise ValueError(
                    f"{path.name} page {page_number}: "
                    "no extractable text; OCR or explicit handling required"
                )

            pages.append(text)

    return ParsedPDF(
        document=path.name,
        file_hash=sha256(raw).hexdigest(),
        pages=tuple(pages),
    )


def build_chunks(pdf: ParsedPDF, chunker) -> list:
    return [
        chunk
        for page_number, text in enumerate(pdf.pages, start=1)
        for chunk in chunker.split(pdf.document, page_number, text)
    ]


def plan_sync(existing: dict, desired: dict):
    """Both maps: point ID -> payload. No writes here."""

    changed = {
        key: value
        for key, value in desired.items()
        if existing.get(key) != value
    }

    stale = sorted(existing.keys() - desired.keys())
    unchanged = len(desired) - len(changed)

    return changed, stale, unchanged


def unique_texts(payloads: list) -> list[str]:
    # Exact strings preserve punctuation/case and avoid theoretical hash collisions.
    return list(dict.fromkeys(payload["text"] for payload in payloads))


def sync_pdf(path: Path, chunker, store) -> dict:
    # Finish parsing and chunking before touching the store.
    pdf = parse_pdf(path)
    chunks = build_chunks(pdf, chunker)

    desired = {
        chunk.id: chunk.payload(store.embedder.model_name)
        for chunk in chunks
    }

    if len(desired) != len(chunks) or not desired:
        raise ValueError("Invalid desired chunk set")

    current = store.document_payloads(pdf.document)

    changed, stale, unchanged = plan_sync(current, desired)

    if changed:
        store.upsert_payloads(changed)

    # If embedding/upsert raises, stale deletion is not attempted.
    if stale:
        store.delete_ids(stale)

    return {
        "document": pdf.document,
        "file_hash": pdf.file_hash,
        "pages": len(pdf.pages),
        "chunks": len(chunks),
        "upserted": len(changed),
        "unique_texts_embedded": len(unique_texts(list(changed.values()))),
        "unchanged": unchanged,
        "deleted": len(stale),
    }
