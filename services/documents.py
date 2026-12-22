from dataclasses import dataclass
from pathlib import Path

import fitz

from data_config import POLICY_DIR


@dataclass(frozen=True)
class DocumentPage:

    document: str

    page: int

    text: str


def load_policy_pages(
    directory: Path = POLICY_DIR
) -> list[DocumentPage]:

    pages = []

    for path in sorted(directory.glob("*.pdf")):

        with fitz.open(path) as pdf:

            for index, page in enumerate(pdf):

                text = page.get_text().strip()

                if not text:
                    continue

                pages.append(
                    DocumentPage(
                        document=path.name,
                        page=index + 1,
                        text=text
                    )
                )

    if not pages:
        raise RuntimeError(
            "No searchable PDF pages found"
        )

    return pages