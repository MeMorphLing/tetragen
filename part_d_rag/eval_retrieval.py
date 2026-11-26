"""D.4 - Retrieval on all test questions: Hit/Recall@{1,5,10}, MRR@10 and Recall@k for k = 1..20.

Run: python -m part_d_rag.eval_retrieval
"""

import json

from common.data import load_bioasq
from common.paths import RESULTS
from common.plots import line_plot
from common.utils import get_device, update_metrics
from part_d_rag import models
from part_d_rag.config import CFG
from part_d_rag.embed import encode
from part_d_rag.metrics import curves, evaluate
from part_d_rag.search import Retriever

RANKINGS = RESULTS / "rag_retrieval_rankings.jsonl"


def main():
    device = get_device()
    corpus, questions = load_bioasq("test")
    tok, enc = models.load_encoder(device)
    q_emb = encode([q["question"] for q in questions], tok, enc, device)  # same encoder + pooling
    retriever = Retriever(device)
    ranked, scores = retriever.top_abstracts(q_emb, CFG.k_curve)
    relevants = [q["relevant_ids"] for q in questions]

    m = evaluate(ranked, relevants, CFG.ks)
    c = curves(ranked, relevants, CFG.k_curve)
    for k, v in m.items():
        print(f"{k:>10}: {v:.4f}")

    with RANKINGS.open("w", encoding="utf-8") as f:
        for q, r, s in zip(questions, ranked, scores):
            rel = set(q["relevant_ids"])
            f.write(
                json.dumps(
                    {
                        "qid": q["qid"],
                        "question": q["question"],
                        "relevant_ids": q["relevant_ids"],
                        "top20": r,
                        "scores": [round(x, 4) for x in s],
                        "hit@10": any(p in rel for p in r[:10]),
                    }
                )
                + "\n"
            )

    ks = list(range(1, CFG.k_curve + 1))
    line_plot(
        {"Recall@k": c["recall"], "Hit@k": c["hit"]},
        "d_rag_recall_at_k.png",
        xlabel="k",
        ylabel="score",
        title=f"Retrieval on {len(questions)} BioASQ test questions",
        xs=ks,
    )
    failures = sum(1 for r, q in zip(ranked, questions) if not set(r[:10]) & set(q["relevant_ids"]))
    update_metrics(
        "part_d",
        retrieval=m,
        recall_curve=c["recall"],
        hit_curve=c["hit"],
        retrieval_failures_at_10=failures,
        n_eval_questions=len(questions),
    )


if __name__ == "__main__":
    main()
