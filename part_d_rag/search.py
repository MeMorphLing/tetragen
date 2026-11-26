"""D.3 - Exact cosine search as one matrix multiplication; abstract score = max over its chunks."""

import torch

from common.utils import load_ckpt
from part_d_rag.embed import INDEX_PATH


class Retriever:
    def __init__(self, device, index_path=INDEX_PATH):
        index = load_ckpt(index_path, "cpu")
        self.device = device
        self.emb = index["emb"].to(device)  # (C, 384), unit norm
        self.texts: list[str] = index["texts"]
        self.chunk_pid = index["abs_ids"]  # passage id of every chunk
        self.pids, inverse = torch.unique(self.chunk_pid, return_inverse=True)
        self.chunk2abs = inverse.to(device)  # chunk -> abstract position

    @torch.no_grad()
    def chunk_scores(self, q: torch.Tensor) -> torch.Tensor:
        """q: (nq, 384) unit vectors -> cosine similarity to every chunk (nq, C)."""
        return q.to(self.device) @ self.emb.T

    @torch.no_grad()
    def abstract_scores(self, q: torch.Tensor) -> torch.Tensor:
        s = self.chunk_scores(q)
        out = torch.full((s.shape[0], len(self.pids)), float("-inf"), device=self.device)
        return out.scatter_reduce(1, self.chunk2abs.expand_as(s), s, reduce="amax", include_self=True)

    @torch.no_grad()
    def top_abstracts(self, q: torch.Tensor, k: int, batch: int = 128):
        """Top-k abstracts per question -> (list of passage-id lists, list of score lists)."""
        ids, scores = [], []
        for i in range(0, len(q), batch):
            val, pos = self.abstract_scores(q[i : i + batch]).topk(k, dim=1)
            ids += self.pids[pos.cpu()].tolist()
            scores += val.cpu().tolist()
        return ids, scores

    @torch.no_grad()
    def top_chunks(self, q: torch.Tensor, k: int):
        """Top-k chunks per question -> list of [{chunk, pid, score, text}]."""
        val, pos = self.chunk_scores(q).topk(k, dim=1)
        return [
            [
                {"chunk": int(c), "pid": int(self.chunk_pid[c]), "score": float(v), "text": self.texts[c]}
                for c, v in zip(row_c.tolist(), row_v.tolist())
            ]
            for row_c, row_v in zip(pos.cpu(), val.cpu())
        ]
