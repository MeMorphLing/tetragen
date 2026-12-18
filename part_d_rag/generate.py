"""D.5 / D.6 - Grounded answers with numbered citations for the first 100 test questions.

Run: python -m part_d_rag.generate      ->  results/rag_answers.jsonl
"""

import json
import re
import sys

import torch

from common.data import load_bioasq
from common.paths import RESULTS
from common.utils import get_device, timer, update_metrics
from part_d_rag import models
from part_d_rag.config import CFG
from part_d_rag.embed import encode
from part_d_rag.search import Retriever

ANSWERS = RESULTS / "rag_answers.jsonl"
IDK = "I don't know."

SYSTEM_PROMPT = (
    "You are a biomedical research assistant. Answer the question using ONLY the numbered passages "
    "provided by the user; do not use any other knowledge.\n"
    "Rules:\n"
    "1. After every statement, cite the passage(s) that support it with their numbers in square "
    "brackets, e.g. [1] or [2][4]. Cite only passages that actually contain the information.\n"
    f"2. If the passages do not contain the answer, reply with exactly: {IDK}\n"
    "3. Answer directly in one to three sentences. For a yes/no question, start with Yes or No."
)


# v1: rules in the system message only.
# v2: the same rules, plus a short reminder after the question (small models follow instructions
#     placed at the end of the prompt more reliably). Chosen on training-split questions only.
REMINDER = (
    "\n\nAnswer in one to three sentences using only the passages above, and cite the supporting "
    f"passage numbers in square brackets, e.g. [1] or [2][3]. If they do not contain the answer, reply exactly: {IDK}"
)
PROMPT_VERSIONS = ("v1", "v2")


def build_messages(question: str, passages: list[dict], version: str = CFG.prompt_version) -> list[dict]:
    context = "\n\n".join(f"[{i}] {p['text']}" for i, p in enumerate(passages, start=1))
    user = f"Passages:\n{context}\n\nQuestion: {question}" + (REMINDER if version == "v2" else "")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


_CITE = re.compile(r"\[(\d+(?:\s*(?:,|-|–)\s*\d+)*)\]")


def parse_citations(answer: str) -> list[int]:
    """All cited passage numbers in order of appearance: [1], [1, 3], [2-4] are all understood."""
    out = []
    for group in _CITE.findall(answer):
        for part in re.split(r"\s*,\s*", group):
            if re.search(r"[-–]", part):
                a, b = (int(x) for x in re.split(r"\s*[-–]\s*", part))
                out += list(range(a, b + 1))
            else:
                out.append(int(part))
    return out


_IDK = re.compile(r"\bi (?:do not|don't|dont) know\b|passages? (?:do|does) not (?:contain|mention|provide)", re.I)


def is_idk(answer: str) -> bool:
    return bool(_IDK.search(answer.replace("’", "'")))


def strip_citations(answer: str) -> str:
    return re.sub(r"\s*" + _CITE.pattern, "", answer).strip()


class RAG:
    """Retriever + generator. Used by the evaluation scripts and by the web app."""

    def __init__(self, device, prompt_version: str = CFG.prompt_version):
        self.device = device
        self.prompt_version = prompt_version
        self.enc_tok, self.encoder = models.load_encoder(device)
        self.retriever = Retriever(device)
        self.gen_tok, self.generator = models.load_generator(device)

    def retrieve(self, questions: list[str]) -> list[list[dict]]:
        q = encode(questions, self.enc_tok, self.encoder, self.device)
        return self.retriever.top_chunks(q, CFG.top_chunks)

    @torch.no_grad()
    def generate(self, questions: list[str], passages: list[list[dict]]) -> list[str]:
        prompts = [
            self.gen_tok.apply_chat_template(
                build_messages(q, p, self.prompt_version), tokenize=False, add_generation_prompt=True
            )
            for q, p in zip(questions, passages)
        ]
        answers = []
        for i in range(0, len(prompts), CFG.gen_batch):
            enc = self.gen_tok(prompts[i : i + CFG.gen_batch], return_tensors="pt", padding=True).to(self.device)
            out = self.generator.generate(
                **enc,
                max_new_tokens=CFG.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.gen_tok.pad_token_id or self.gen_tok.eos_token_id,
            )
            new = out[:, enc["input_ids"].shape[1] :]
            answers += [a.strip() for a in self.gen_tok.batch_decode(new, skip_special_tokens=True)]
        return answers

    def answer(self, questions: list[str]):
        passages = self.retrieve(questions)
        return self.generate(questions, passages), passages


def records(rag: RAG, qs: list[dict]) -> list[dict]:
    answers, passages = rag.answer([q["question"] for q in qs])
    out = []
    for q, a, ps in zip(qs, answers, passages):
        rel = set(q["relevant_ids"])
        cited = parse_citations(a)
        out.append(
            {
                "qid": q["qid"],
                "question": q["question"],
                "reference": q["answer"],
                "answer": a,
                "cited": cited,
                "idk": is_idk(a),
                "relevant_ids": q["relevant_ids"],
                "passages": [
                    {
                        "n": i,
                        "pid": p["pid"],
                        "score": round(p["score"], 4),
                        "relevant": p["pid"] in rel,
                        "text": p["text"],
                    }
                    for i, p in enumerate(ps, start=1)
                ],
            }
        )
    return out


def write_jsonl(rows, path):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def dev_path(version: str):
    return RESULTS / f"rag_answers_dev_{version}.jsonl"


def main(argv=None):
    """python -m part_d_rag.generate                  -> first 100 TEST questions (D.6), CFG.prompt_version
    python -m part_d_rag.generate --dev v1|v2       -> first 100 TRAIN questions, for choosing the prompt"""
    argv = sys.argv[1:] if argv is None else argv
    device = get_device()
    if argv[:1] == ["--dev"]:
        version = argv[1]
        assert version in PROMPT_VERSIONS, version
        _, questions = load_bioasq("train")
        rows = records(RAG(device, version), questions[: CFG.n_dev])
        write_jsonl(rows, dev_path(version))
        print(f"wrote {len(rows)} dev answers (train split, prompt {version}) to {dev_path(version)}")
        return
    _, questions = load_bioasq("test")
    qs = questions[: CFG.n_generate]  # the first 100 test questions
    rag = RAG(device)
    with timer() as t:
        rows = records(rag, qs)
    write_jsonl(rows, ANSWERS)
    print(f"wrote {len(rows)} answers to {ANSWERS} with prompt {CFG.prompt_version} ({t['minutes']} min)")
    update_metrics("part_d", generation_minutes=t["minutes"], prompt_version=CFG.prompt_version)


if __name__ == "__main__":
    main()
