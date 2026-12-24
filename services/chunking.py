
"""Page-local token windows with optional sentence/paragraph boundary preference."""

import json
from dataclasses import dataclass
from hashlib import sha256
from uuid import NAMESPACE_URL, uuid5

VERSION = "page-token-v1"


def digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Chunk:
    document: str
    page: int
    ordinal: int
    start: int
    end: int
    text: str
    token_count: int

    @property
    def id(self) -> str:
        identity = json.dumps(
            [VERSION, self.document, self.page, self.ordinal],
            ensure_ascii=False,
        )

        return str(uuid5(NAMESPACE_URL, identity))

    def payload(self, model_name: str) -> dict:
        return {
            "document": self.document,
            "page": self.page,
            "chunk_index": self.ordinal,
            "start_char": self.start,
            "end_char": self.end,
            "text": self.text,
            "token_count": self.token_count,
            "content_hash": digest(self.text),
            "embedding_model": model_name,
            "chunking_version": VERSION,
        }


class TokenChunker:
    def __init__(
        self,
        tokenizer,
        max_seq_length: int,
        size: int = 160,
        overlap: int = 32,
    ):
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError(
                "A fast tokenizer with source offsets is required"
            )

        if not 0 <= overlap < size or size < 1:
            raise ValueError("Require 0 <= overlap < size")

        special_tokens = tokenizer.num_special_tokens_to_add(pair=False)

        if size + special_tokens > max_seq_length:
            raise ValueError("Chunk size exceeds model input budget")

        self.tokenizer = tokenizer
        self.size = size
        self.overlap = overlap
        self.max_seq_length = max_seq_length

    def split(self, document: str, page: int, text: str) -> list[Chunk]:
        if not text.strip():
            raise ValueError(f"Empty text: {document} page {page}")

        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
            verbose=False,
        )

        offsets = encoded["offset_mapping"]

        if not offsets or any(
            not 0 <= start < end <= len(text)
            for start, end in offsets
        ):
            raise ValueError("Missing or invalid token offsets")

        if any(
            start < prev_start or end < prev_end
            for (prev_start, prev_end), (start, end)
            in zip(offsets, offsets[1:])
        ):
            raise ValueError("Nonmonotonic token offsets")

        chunks = []
        start = 0

        while start < len(offsets):
            end = min(start + self.size, len(offsets))

            # Prefer a nearby paragraph or sentence boundary, but never shrink
            # a window to <= overlap tokens. Keep full final window.
            if end < len(offsets):
                lower = start + max(
                    self.overlap + 1,
                    (self.size * 2 + 2) // 3,
                )

                for boundary in range(end, lower - 1, -1):
                    gap = text[
                        offsets[boundary - 1][1]:offsets[boundary][0]
                    ]

                    tail = text[
                        max(0, offsets[boundary - 1][1] - 1):
                        offsets[boundary - 1][1]
                    ]

                    if "\n\n" in gap or (
                        tail in ".!?" and gap.isspace()
                    ):
                        end = boundary
                        break

            while end > start:
                char_start = offsets[start][0]
                char_end = offsets[end - 1][1]

                passage = text[char_start:char_end]

                # Subword tokenization can change when slicing source text.
                count = len(
                    self.tokenizer(
                        passage,
                        add_special_tokens=False,
                        truncation=False,
                        verbose=False,
                    )["input_ids"]
                )

                full_count = len(
                    self.tokenizer(
                        passage,
                        add_special_tokens=True,
                        truncation=False,
                        verbose=False,
                    )["input_ids"]
                )

                if (
                    0 < count <= self.size
                    and full_count <= self.max_seq_length
                ):
                    break

                end -= 1

            if end == start:
                raise ValueError("Unable to fit a nonempty source span")

            chunks.append(
                Chunk(
                    document=document,
                    page=page,
                    ordinal=len(chunks),
                    start=char_start,
                    end=char_end,
                    text=passage,
                    token_count=count,
                )
            )

            if end == len(offsets):
                break

            start = max(start + 1, end - self.overlap)

        return chunks
