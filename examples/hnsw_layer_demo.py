
from heapq import heappush, heappop
from math import dist


def search_layer(graph, vectors, query, entry, ef):
    """
    Teaching implementation of one HNSW-like layer,
    minimizing distance.
    """
    if ef < 1:
        raise ValueError("ef must be positive")

    d = dist(vectors[entry], query)

    candidates = [(d, entry)]  # Min-heap
    best = [(-d, entry)]       # Max-heap via negative distance

    visited = {entry}
    expanded = []

    while candidates:
        d, node = heappop(candidates)

        if len(best) == ef and d > -best[0][0]:
            break

        expanded.append(node)

        for neighbor in graph[node]:
            if neighbor in visited:
                continue

            visited.add(neighbor)
            nd = dist(vectors[neighbor], query)

            if len(best) < ef or nd < -best[0][0]:
                heappush(candidates, (nd, neighbor))
                heappush(best, (-nd, neighbor))

                if len(best) > ef:
                    heappop(best)

    return (
        sorted((-d, node) for d, node in best),
        expanded,
        len(visited),
    )


GRAPH = {
    "A": ["B", "C"],
    "B": ["A"],
    "C": ["A", "E"],
    "E": ["C"],
}

VECTORS = {
    "A": (8, 0),
    "B": (4, 0),
    "C": (0, 6),
    "E": (0, 1),
}


if __name__ == "__main__":
    for ef in (1, 2):
        best, expanded, evaluated = search_layer(
            GRAPH,
            VECTORS,
            (0, 0),
            "A",
            ef,
        )

        print(
            f"ef={ef}: nearest={best[0]}, "
            f"expanded={expanded}, "
            f"distance_evaluations={evaluated}"
        )
