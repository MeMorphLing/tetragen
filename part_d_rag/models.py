"""The two fixed pretrained models, loaded with plain `transformers` (no sentence-transformers)."""

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from part_d_rag.config import CFG


def load_encoder(device):
    tok = AutoTokenizer.from_pretrained(CFG.retriever)
    model = AutoModel.from_pretrained(CFG.retriever).to(device).eval()
    return tok, model


def load_generator(device):
    tok = AutoTokenizer.from_pretrained(CFG.generator)
    tok.padding_side = "left"  # batched generation with a decoder-only model
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(CFG.generator, dtype=dtype).to(device).eval()
    return tok, model
