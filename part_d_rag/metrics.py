"""Section 3.4 retrieval metrics, averaged over questions."""


def hit_at_k(ranked: list, relevant: set, k: int) -> float:
    return float(any(r in relevant for r in ranked[:k]))


def recall_at_k(ranked: list, relevant: set, k: int) -> float:
    """|top_k & R| / min(k, |R|): share of the relevant abstracts that could fit in k."""
    return len(set(ranked[:k]) & relevant) / min(k, len(relevant))


def mrr_at_k(ranked: list, relevant: set, k: int = 10) -> float:
    for rank, r in enumerate(ranked[:k], start=1):
        if r in relevant:
            return 1.0 / rank
    return 0.0


def evaluate(rankings: list[list], relevants: list, ks=(1, 5, 10)) -> dict:
    n = len(rankings)
    rel = [set(r) for r in relevants]
    out = {}
    for k in ks:
        out[f"hit@{k}"] = sum(hit_at_k(r, R, k) for r, R in zip(rankings, rel)) / n
        out[f"recall@{k}"] = sum(recall_at_k(r, R, k) for r, R in zip(rankings, rel)) / n
    out["mrr@10"] = sum(mrr_at_k(r, R, 10) for r, R in zip(rankings, rel)) / n
    return out


def curves(rankings: list[list], relevants: list, kmax: int = 20) -> dict:
    rel = [set(r) for r in relevants]
    n = len(rankings)
    return {
        "recall": [sum(recall_at_k(r, R, k) for r, R in zip(rankings, rel)) / n for k in range(1, kmax + 1)],
        "hit": [sum(hit_at_k(r, R, k) for r, R in zip(rankings, rel)) / n for k in range(1, kmax + 1)],
    }
