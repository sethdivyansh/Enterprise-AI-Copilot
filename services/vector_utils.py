
from hashlib import sha256
from uuid import NAMESPACE_URL, uuid5


def collection_name(model_name: str) -> str:
    key = sha256(model_name.encode()).hexdigest()[:12]

    return f"enterprise_policies_pages_v1_{key}"


def page_id(document: str, page: int) -> str:
    if not document or page < 1:
        raise ValueError(
            "Expected a filename and a one-based page number"
        )

    return str(
        uuid5(
            NAMESPACE_URL,
            f"copilot:pages:v1:{document}:{page}",
        )
    )


def ann_recall(exact_ids, approximate_ids) -> float:
    truth = set(exact_ids)

    if not truth:
        raise ValueError("No exact neighbors to compare")

    return len(truth.intersection(approximate_ids)) / len(truth)
