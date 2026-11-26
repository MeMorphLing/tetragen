"""Cached access to the three datasets through the unchanged starter loaders.

The first call converts each split to a tensor file in .cache/ (EuroSAT decoding of 27k
PIL images is slow); later calls load the tensors directly.
With A04_SMOKE=1, small synthetic stand-ins with the same shapes are returned instead.
"""

import eurosat  # noqa: E402  (starter, on sys.path via common.paths)
import torch
import uhat  # noqa: E402

from common.paths import CACHE, SMOKE, UHAT_ROOT

EUROSAT_CLASSES = eurosat.CLASS_NAMES


def _cached(name: str, build):
    path = CACHE / f"{name}.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    obj = build()
    torch.save(obj, path)
    return obj


# ---------------------------------------------------------------- Part A
def load_eurosat(split: str):
    """(images (N,3,64,64) in [0,1], labels (N,))."""
    if SMOKE:
        g = torch.Generator().manual_seed(0 if split == "train" else 1)
        n = 400 if split == "train" else 200
        return torch.rand(n, 3, 64, 64, generator=g), torch.arange(n) % 10
    return _cached(f"eurosat_{split}", lambda: eurosat.load_eurosat_split(split))


# ---------------------------------------------------------------- Parts B and C
def load_uhat(split: str):
    """(images (N,1,28,28) in [0,1] white-on-black, labels (N,), class_names).

    Test labels always use the training class order."""
    if SMOKE:
        g = torch.Generator().manual_seed(0 if split == "train" else 1)
        n = 400 if split == "train" else 160
        names = [f"char{i:02d}" for i in range(40)]
        return (torch.rand(n, 1, 28, 28, generator=g) > 0.8).float(), torch.arange(n) % 40, names

    def build():
        _, _, names = uhat.load_uhat_characters(root=UHAT_ROOT, split="train")
        return uhat.load_uhat_characters(root=UHAT_ROOT, split=split, class_names=names)

    return _cached(f"uhat_{split}", build)


# ---------------------------------------------------------------- Part D
def load_bioasq(split: str = "test"):
    """(corpus {id: text}, questions [{qid, question, answer, relevant_ids}])."""
    if SMOKE:
        from tests.fakes import fake_bioasq

        return fake_bioasq()
    import bioasq

    corpus = _cached("bioasq_corpus", bioasq.load_corpus)
    questions = _cached(f"bioasq_{split}", lambda: bioasq.load_questions(split, corpus))
    return corpus, questions
