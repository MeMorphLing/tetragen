"""Static check of the assignment's allowed/forbidden list. Exit code 1 on any violation.

Run: python -m common.guard
"""

import re
import sys

from common.paths import ROOT

SCAN = ["common", "part_a_mae", "part_b_vae", "part_c_diffusion", "part_d_rag", "app"]

BANNED = {
    r"^\s*(import|from)\s+timm\b": "timm",
    r"^\s*(import|from)\s+sentence_transformers\b": "sentence-transformers",
    r"^\s*(import|from)\s+sklearn\b": "scikit-learn",
    r"^\s*(import|from)\s+(faiss|chromadb|qdrant_client|pinecone|weaviate|pymilvus)\b": "vector database",
    r"^\s*(import|from)\s+(langchain\w*|llama_index)\b": "LangChain / LlamaIndex",
    r"\bViT(MAE)?(Model|ForPreTraining|ForImageClassification|Config)\b": "transformers ViT/ViTMAE",
    r"\b\w*Scheduler\b(?!\s*=\s*None)": "diffusers scheduler",
    r"\b\w*Pipeline\b": "diffusers pipeline",
    r"\bAutoencoder(KL|Tiny)\b|\bVQModel\b": "diffusers autoencoder",
}
# allowed libraries, but only in specific parts (the app re-uses the part modules)
ONLY_IN = {
    "diffusers": ("part_c_diffusion",),
    "transformers": ("part_d_rag",),
}
# pretrained weights are forbidden in Parts A-C
NO_PRETRAINED = ("part_a_mae", "part_b_vae", "part_c_diffusion")


def scan() -> list[str]:
    errors = []
    for pkg in SCAN:
        for f in sorted((ROOT / pkg).rglob("*.py")):
            if f.name == "guard.py":
                continue
            src = f.read_text(encoding="utf-8")
            rel = f.relative_to(ROOT)
            code = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("#"))
            for pat, what in BANNED.items():
                if re.search(pat, code, re.M):
                    errors.append(f"{rel}: forbidden {what}")
            for lib, ok in ONLY_IN.items():
                if re.search(rf"^\s*(import|from)\s+{lib}\b", code, re.M) and pkg not in ok:
                    errors.append(f"{rel}: '{lib}' is only allowed in {ok}")
            if pkg in NO_PRETRAINED and re.search(r"from_pretrained|pretrained\s*=\s*True", code):
                errors.append(f"{rel}: pretrained weights are forbidden in Parts A-C")
    return errors


if __name__ == "__main__":
    errs = scan()
    print("\n".join(errs) if errs else "guard: OK - no forbidden libraries, classes or pretrained weights")
    sys.exit(1 if errs else 0)
