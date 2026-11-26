"""D.1 - Split every abstract into chunks of at most 150 words with a 30-word overlap."""

from part_d_rag.config import CFG


def chunk_words(text: str, size: int = CFG.chunk_words, overlap: int = CFG.overlap_words) -> list[str]:
    """Windows of `size` words starting every size-overlap words; consecutive chunks share `overlap`.

    The last window ends exactly at the end of the text, so no chunk is a pure duplicate tail."""
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def build_chunks(corpus: dict[int, str]):
    """Returns (chunk texts, abstract id of every chunk), abstracts in ascending id order."""
    texts, abs_ids = [], []
    for pid in sorted(corpus):
        for c in chunk_words(corpus[pid]):
            texts.append(c)
            abs_ids.append(pid)
    return texts, abs_ids
