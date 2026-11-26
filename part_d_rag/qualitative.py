"""Section 4.7 + E.6 - results/samples.md (5 questions) and results/rag_failure_cases.json.

The 5 samples always include >= 1 retrieval failure and >= 1 "I don't know". If the first 100
answers contain none of a kind, answers are generated for further test questions that are
retrieval failures (Hit@10 = 0) until one is found; they are stored in rag_extra_answers.jsonl.

Run: python -m part_d_rag.qualitative
"""

from rouge_score import rouge_scorer

from common.data import load_bioasq
from common.paths import RESULTS
from common.utils import get_device, write_json
from part_d_rag.eval_retrieval import RANKINGS
from part_d_rag.generate import ANSWERS, RAG, read_jsonl, records, strip_citations, write_jsonl

EXTRA = RESULTS / "rag_extra_answers.jsonl"
SAMPLES = RESULTS / "samples.md"
FAILURES = RESULTS / "rag_failure_cases.json"


def main():
    rows = read_jsonl(ANSWERS)
    hit10 = {x["qid"]: x["hit@10"] for x in read_jsonl(RANKINGS)}
    for r in rows:
        r["hit@10"] = hit10[r["qid"]]

    fails = [r for r in rows if not r["hit@10"]]
    idks = [r for r in rows if r["idk"]]
    if len(fails) < 3 or not idks:  # top up with further failed questions
        _, questions = load_bioasq("test")
        done = {r["qid"] for r in rows}
        extra_q = [q for q in questions if q["qid"] not in done and not hit10[q["qid"]]][:24]
        if extra_q:
            extra = records(RAG(get_device()), extra_q)
            for r in extra:
                r["hit@10"] = False
            write_jsonl(extra, EXTRA)
            fails += extra
            idks += [r for r in extra if r["idk"]]

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    for r in rows:
        r["rougeL"] = scorer.score(r["reference"], strip_citations(r["answer"]))["rougeL"].fmeasure

    picks, seen = [], set()

    def add(r, why):
        if r and r["qid"] not in seen:
            picks.append((r, why))
            seen.add(r["qid"])

    add(fails[0] if fails else None, "retrieval failure (no relevant abstract in the top 10)")
    add(next((r for r in idks if r["qid"] not in seen), None), 'model said "I don\'t know"')
    good = sorted((r for r in rows if r["hit@10"] and not r["idk"] and r["cited"]), key=lambda r: -r["rougeL"])
    for r in good:
        if len(picks) == 5:
            break
        add(r, f"successful answer (ROUGE-L {r['rougeL']:.2f})")

    lines = ["# RAG qualitative samples", "", "> For educational use only. Not medical advice.", ""]
    for i, (r, why) in enumerate(picks, start=1):
        cited = set(r["cited"])
        lines += [
            f"## {i}. {why}",
            "",
            f"**Question (qid {r['qid']}):** {r['question']}",
            "",
            f"**Generated answer:** {r['answer']}",
            "",
            f"**Reference answer:** {r['reference']}",
            "",
            f"**Relevant abstracts:** {r['relevant_ids']}",
            "",
            "**Cited passages:**",
            "",
        ]
        shown = [p for p in r["passages"] if p["n"] in cited] or r["passages"][:2]
        lines += [
            f"- [{p['n']}] abstract {p['pid']} ({'relevant' if p['relevant'] else 'not relevant'}, "
            f"score {p['score']}): {p['text']}"
            for p in shown
        ]
        lines += ["", "---", ""]
    SAMPLES.write_text("\n".join(lines), encoding="utf-8")
    write_json(
        [
            {k: r[k] for k in ("qid", "question", "relevant_ids", "answer", "reference", "idk", "cited", "passages")}
            for r in fails[:10]
        ],
        FAILURES,
    )
    print(f"wrote {SAMPLES} ({len(picks)} samples) and {FAILURES} ({min(10, len(fails))} failure cases)")


if __name__ == "__main__":
    main()
