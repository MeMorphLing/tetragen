"""Offline stand-ins used only by tests/smoke.py (A04_SMOKE=1): a synthetic BioASQ and tiny,
randomly initialised encoder / generator with a word-level tokenizer and a chat template."""

import random

import torch

VOCAB = (
    "gene protein cell mutation cancer therapy drug receptor kinase disease patient trial "
    "expression pathway tumor brain heart liver enzyme antibody virus bacteria dose risk "
    "syndrome inhibitor signal binding variant clinical mouse human blood immune"
).split()


def fake_bioasq():
    rnd = random.Random(0)
    corpus = {}
    for pid in range(1000, 1300):  # 300 abstracts of 10..400 words
        corpus[pid] = " ".join(rnd.choice(VOCAB) for _ in range(rnd.randint(10, 400)))
    questions = []
    for qid in range(30):
        rel = rnd.sample(sorted(corpus), rnd.randint(1, 3))
        words = corpus[rel[0]].split()
        questions.append(
            {
                "qid": qid,
                "question": "What about " + " ".join(words[:12]) + "?",
                "answer": " ".join(words[:20]),
                "relevant_ids": rel,
            }
        )
    return corpus, questions


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "<|im_start|>", "<|im_end|>"]
    extra = "system user assistant passages question what about".split()
    words = specials + sorted(set(VOCAB + extra + [str(i) for i in range(10)] + list("[]?:.,")))
    tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        eos_token="<|im_end|>",
    )
    tok.chat_template = (
        "{% for m in messages %}<|im_start|> {{ m['role'] }} {{ m['content'] }} <|im_end|> "
        "{% endfor %}{% if add_generation_prompt %}<|im_start|> assistant {% endif %}"
    )
    return tok


def tiny_encoder(device):
    from transformers import BertConfig, BertModel

    tok = _tokenizer()
    cfg = BertConfig(
        vocab_size=len(tok),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=512,
    )
    torch.manual_seed(0)
    return tok, BertModel(cfg).to(device).eval()


def tiny_generator(device):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    tok = _tokenizer()
    tok.padding_side = "left"
    cfg = Qwen2Config(
        vocab_size=len(tok),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=64,
        max_position_embeddings=4096,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    torch.manual_seed(0)
    return tok, Qwen2ForCausalLM(cfg).to(device).eval()
