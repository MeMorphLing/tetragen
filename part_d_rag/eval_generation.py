"""Section 3.5 - ROUGE-L, citation precision and "I don't know" rate on the 100 generated answers.

Run: python -m part_d_rag.eval_generation
"""

from rouge_score import rouge_scorer

from common.utils import update_metrics
from part_d_rag.generate import ANSWERS, read_jsonl, strip_citations


def citation_precision(rows) -> tuple[float, int, int]:
    """Over all cited numbers in all answers: share pointing to a chunk whose abstract is in R.
    Numbers outside 1..5 count as wrong."""
    good = total = 0
    for r in rows:
        by_n = {p["n"]: p for p in r["passages"]}
        for n in r["cited"]:
            total += 1
            good += n in by_n and by_n[n]["relevant"]
    return (good / total if total else 0.0), good, total


def main():
    rows = read_jsonl(ANSWERS)
    # Citation markers like "[2]" are not answer content, so they are removed before ROUGE-L.
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge = [scorer.score(r["reference"], strip_citations(r["answer"]))["rougeL"].fmeasure for r in rows]
    prec, good, total = citation_precision(rows)
    idk = sum(r["idk"] for r in rows) / len(rows)
    answered = [r for r in rows if not r["idk"]]
    result = {
        "n_answers": len(rows),
        "rougeL_f": sum(rouge) / len(rows),
        "rougeL_f_answered_only": (
            sum(x for x, r in zip(rouge, rows) if not r["idk"]) / len(answered) if answered else 0.0
        ),
        "citation_precision": prec,
        "citations_correct": good,
        "citations_total": total,
        "idk_rate": idk,
        "answers_with_citation": sum(bool(r["cited"]) for r in answered) / max(1, len(answered)),
    }
    for k, v in result.items():
        print(f"{k:>24}: {v:.4f}" if isinstance(v, float) else f"{k:>24}: {v}")
    update_metrics("part_d", generation=result)


if __name__ == "__main__":
    main()
