"""Section 3.5 - human check of 20 of the 100 answers (fixed seed): supported? correct?

  python -m part_d_rag.human_review make    # review sheet + label template
  python -m part_d_rag.human_review score   # after filling the labels

See MARKING_RULES below.
"""

import random
import sys

from common.human_eval import MEMBERS, read_labels, write_label_template, write_section
from common.paths import HUMAN
from common.utils import update_metrics
from part_d_rag.config import CFG
from part_d_rag.generate import ANSWERS, read_jsonl

SECTION = "rag"
SHEET = HUMAN / "rag_review_sheet.md"
MARKING_RULES = """Marking rules - write 1 or 0 in rag_labels_member1.csv:
- supported = 1 if EVERYTHING the answer states is found in its five passages
  ("I don't know" counts as supported when the passages really lack the answer)
- correct = 1 if the answer agrees with the reference answer"""


def selected():
    rows = read_jsonl(ANSWERS)
    idx = sorted(random.Random(CFG.human_seed).sample(range(len(rows)), CFG.n_human))
    return [rows[i] for i in idx]


def make():
    rows = selected()
    lines = [f"# RAG human review - {len(rows)} answers (seed {CFG.human_seed})", "", MARKING_RULES, ""]
    for i, r in enumerate(rows, start=1):
        lines += [
            f"## {i}. qid {r['qid']}",
            "",
            f"**Question:** {r['question']}",
            "",
            f"**Generated answer:** {r['answer']}",
            "",
            f"**Reference answer:** {r['reference']}",
            "",
            "**Passages given to the model:**",
            "",
        ]
        lines += [f"- [{p['n']}] (abstract {p['pid']}) {p['text']}" for p in r["passages"]]
        lines += ["", "---", ""]
    SHEET.write_text("\n".join(lines), encoding="utf-8")
    print(f"review sheet: {SHEET}")
    write_label_template(SECTION, [r["qid"] for r in rows], ["supported", "correct"])


def score():
    rows = selected()
    labels = {m: read_labels(SECTION, m) for m in MEMBERS}
    out, totals = [], {m: {"supported": 0, "correct": 0} for m in MEMBERS}
    for r in rows:
        row = {"item": r["qid"], "truth": r["reference"]}
        for m in MEMBERS:
            lab = labels[m][str(r["qid"])]
            s, c = int(lab["supported"]), int(lab["correct"])
            totals[m]["supported"] += s
            totals[m]["correct"] += c
            row |= {f"{m}_supported": s, f"{m}_correct": c}
        out.append(row)
    write_section(SECTION, out)
    update_metrics("part_d", human={m: totals[m] | {"n": len(rows)} for m in MEMBERS})
    for m in MEMBERS:
        print(f"{m}: supported {totals[m]['supported']}/{len(rows)}, correct {totals[m]['correct']}/{len(rows)}")


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "make"]()
