"""D.2 - Encode every chunk with MiniLM (mean pooling over real tokens + L2 norm) and save the index.

Run: python -m part_d_rag.embed
"""

import torch
import torch.nn.functional as F

from common.data import load_bioasq
from common.paths import RAG_INDEX
from common.utils import get_device, timer, update_metrics
from part_d_rag import models
from part_d_rag.chunking import build_chunks
from part_d_rag.config import CFG

INDEX_PATH = RAG_INDEX / "index.pt"


def mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Average the token vectors over real tokens only (padding excluded via the attention mask)."""
    m = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)


@torch.no_grad()
def encode(texts: list[str], tok, model, device, batch: int = CFG.embed_batch) -> torch.Tensor:
    """(N, dim) float32, unit L2 norm. Texts are processed sorted by length to minimise padding."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = torch.empty(len(texts), model.config.hidden_size)
    for s in range(0, len(order), batch):
        idx = order[s : s + batch]
        enc = tok(
            [texts[i] for i in idx], padding=True, truncation=True, max_length=CFG.max_tokens, return_tensors="pt"
        ).to(device)
        hidden = model(**enc).last_hidden_state
        out[idx] = F.normalize(mean_pool(hidden, enc["attention_mask"]), dim=-1).float().cpu()
    return out


def main():
    device = get_device()
    corpus, questions = load_bioasq("test")
    texts, abs_ids = build_chunks(corpus)
    n_words = [len(t.split()) for t in texts]
    print(f"{len(corpus)} abstracts -> {len(texts)} chunks (max {max(n_words)} words)")

    tok, model = models.load_encoder(device)
    with timer() as t:
        emb = encode(texts, tok, model, device)
    torch.save({"emb": emb, "abs_ids": torch.tensor(abs_ids), "texts": texts, "retriever": CFG.retriever}, INDEX_PATH)
    print(f"saved index {tuple(emb.shape)} to {INDEX_PATH} in {t['minutes']} min")
    update_metrics(
        "part_d",
        n_abstracts=len(corpus),
        n_chunks=len(texts),
        max_chunk_words=max(n_words),
        mean_chunks_per_abstract=len(texts) / len(corpus),
        n_test_questions=len(questions),
        mean_relevant_per_question=sum(len(q["relevant_ids"]) for q in questions) / len(questions),
        index_minutes=t["minutes"],
        gpu=t["gpu"],
    )


if __name__ == "__main__":
    main()
