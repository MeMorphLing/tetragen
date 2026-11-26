"""End-to-end smoke test of every pipeline on synthetic data, CPU, ~10 min, no downloads.

Run: A04_SMOKE=1 python -m tests.smoke      (or: make smoke)
Outputs go to .smoke/, never to results/ or checkpoints/.
"""

import importlib
import os
import sys
import time

assert os.environ.get("A04_SMOKE") == "1", "run with A04_SMOKE=1"

from part_d_rag import models  # noqa: E402
from tests import fakes  # noqa: E402

models.load_encoder = fakes.tiny_encoder  # no Hugging Face downloads in the smoke test
models.load_generator = fakes.tiny_generator

STEPS = [
    ("part_a_mae.checks", None),
    ("part_a_mae.pretrain", None),
    ("part_a_mae.reconstruct", None),
    ("part_a_mae.classifier", None),
    ("part_b_vae.checks", None),
    ("part_b_vae.train", None),
    ("part_b_vae.visualize", None),
    ("part_c_diffusion.checks", None),
    ("part_c_diffusion.train", None),
    ("part_c_diffusion.sample", None),
    ("part_c_diffusion.blind_test", "make"),
    ("part_d_rag.embed", None),
    ("part_d_rag.checks", None),
    ("part_d_rag.eval_retrieval", None),
    ("part_d_rag.generate", None),
    ("part_d_rag.eval_generation", None),
    ("part_d_rag.qualitative", None),
    ("part_d_rag.human_review", "make"),
    ("common.report", None),
]


def main():
    for module, arg in STEPS:
        t0 = time.time()
        print(f"\n=== {module} {arg or ''}", flush=True)
        mod = importlib.import_module(module)
        if arg:
            getattr(mod, arg)()
        else:
            mod.main()
        print(f"--- ok ({time.time() - t0:.1f}s)")

    # the web app builds and every tab callback runs
    from app import app

    app.build()
    app.mae_run(3, 0)
    app.vae_samples(0)
    names = app.vae_bundle()[1]
    app.vae_interp(names[0], names[5], 0.3)
    app.rag_run("What about gene protein cell?")
    print("\n=== app: build + MAE/VAE/RAG callbacks ok")
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    sys.exit(main())
