"""Correctness checks (Section 3.6): chunks <= 150 words, unit-norm embeddings, and a perfect
retriever scores Hit@k = Recall@k = MRR@10 = 1.

Run: python -m part_d_rag.checks   (after part_d_rag.embed)
"""

import torch

from common.data import load_bioasq
from common.utils import load_ckpt
from part_d_rag.chunking import build_chunks, chunk_words
from part_d_rag.config import CFG
from part_d_rag.embed import INDEX_PATH, mean_pool
from part_d_rag.metrics import evaluate


def main():
    # 1) chunking: <= 150 words, 30-word overlap, nothing lost
    corpus, questions = load_bioasq("test")
    texts, _ = build_chunks(corpus)
    longest = max(len(t.split()) for t in texts)
    assert longest <= CFG.chunk_words
    words = [f"w{i}" for i in range(400)]
    ch = [c.split() for c in chunk_words(" ".join(words))]
    assert all(a[-30:] == b[:30] for a, b in zip(ch, ch[1:])) and ch[-1][-1] == "w399"

    # 2) every stored embedding has unit norm; padding does not change mean pooling
    emb = load_ckpt(INDEX_PATH)["emb"]
    norms = emb.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
    h = torch.randn(1, 5, 8)
    padded = torch.cat([h, torch.randn(1, 3, 8) * 100], dim=1)
    assert torch.allclose(mean_pool(h, torch.ones(1, 5)), mean_pool(padded, torch.tensor([[1] * 5 + [0] * 3])))

    # 3) perfect retriever (relevant ids first) -> every metric is exactly 1
    rel = [q["relevant_ids"] for q in questions]
    perfect = [r + [-1] * 20 for r in rel]
    m = evaluate(perfect, rel, (1, 5, 10))
    assert all(abs(v - 1.0) < 1e-12 for v in m.values()), m

    print(
        f"[RAG] {len(texts)} chunks, longest = {longest} words (<= 150): True; "
        "consecutive chunks share exactly 30 words: True"
    )
    print(
        f"[RAG] embedding norms: min={norms.min().item():.6f} max={norms.max().item():.6f} "
        f"over {len(norms)} chunks: all 1: True; padding ignored by mean pooling: True"
    )
    print("[RAG] perfect retriever: " + ", ".join(f"{k}={v:.1f}" for k, v in m.items()))


if __name__ == "__main__":
    main()
