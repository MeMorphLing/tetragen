"""Part D settings - verbatim from the assignment (Section 2.5) unless marked."""

from dataclasses import dataclass

from common.utils import smoke


@dataclass(frozen=True)
class RAGConfig:
    retriever: str = "sentence-transformers/all-MiniLM-L6-v2"  # 384-d, loaded with AutoModel
    generator: str = "Qwen/Qwen2.5-1.5B-Instruct"  # float16 on the GPU
    chunk_words: int = 150
    overlap_words: int = 30
    max_tokens: int = 256  # MiniLM truncation
    ks: tuple = (1, 5, 10)
    k_curve: int = 20  # Recall@k plotted for k = 1..20
    top_chunks: int = 5  # D.5 passages in the prompt
    max_new_tokens: int = 256
    n_generate: int = 100  # D.6 first 100 test questions
    n_human: int = 20  # 3.5 human check
    human_seed: int = 42
    # engineering choices (not in the brief)
    embed_batch: int = 256
    gen_batch: int = 8
    prompt_version: str = "v1"  # chosen on training-split questions (see generate --dev)
    n_dev: int = 100  # training questions used to choose the prompt


CFG = smoke(RAGConfig(), n_generate=12, n_human=4, gen_batch=4, max_new_tokens=24, n_dev=6)
NOTICE = "For educational use only. Not medical advice."
