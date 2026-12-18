# TetraGen: four ways to generate (MAE · VAE · DDPM · RAG)

Assignment 04 (Generative AI) as one Python monorepo: a masked autoencoder on satellite images, a VAE and a
class-conditional DDPM on handwritten Urdu characters, retrieval-augmented generation on BioASQ, and one
Gradio app that runs all four.

| Part | Model (written from scratch) | Data | Headline metric |
|---|---|---|---|
| A | MAE, 75 % masking, frozen encoder + linear probe | EuroSAT RGB | test accuracy with 160 labels |
| B | Convolutional VAE, Bernoulli decoder, d = 16 | UHaT (40 characters) | test negative ELBO (nats) |
| C | DDPM: own schedule, L_simple training, Algorithm-2 sampling; `UNet2DModel` architecture only | UHaT | blind recognisability test |
| D | MiniLM bi-encoder (own pooling, own index, matmul search) + Qwen2.5-1.5B-Instruct | BioASQ mini | Hit/Recall@k, MRR@10, ROUGE-L, citation precision |

**Trained weights:** https://huggingface.co/latent-hassan/tetragen (not committed to git).
**Blog:** _<Medium link>_ · **LinkedIn:** _<post link>_
**Team:** Muhammad Hassan Tahir (22F-3177), single-member project. Both human evaluations (diffusion blind test, RAG answer check) were rated by an AI rater (Claude) and are reported as such; "member 2" fields are n/a.

---

## Repository layout

```
starter/            given files, unchanged (eurosat.py, uhat.py, bioasq.py, viz.py, check_starter.py)
common/             shared code: paths, cached data access, utils, plots, report, human-eval CSV, import guard
part_a_mae/         config · model · pretrain (A.1) · reconstruct (A.2) · classifier (A.3-A.4) · checks
part_b_vae/         config · model · train (B.3) · visualize (B.4) · checks
part_c_diffusion/   config · model (U-Net constructor) · schedule (C.1, C.2, C.4) · train (C.3) · sample (C.5) · blind_test · checks
part_d_rag/         config · models · chunking (D.1) · embed (D.2) · search (D.3) · metrics · eval_retrieval (D.4)
                    generate (D.5-D.6) · eval_generation · qualitative (4.7, E.6) · human_review · checks
results/            figures/, tables.md, checks.txt, rag_answers.jsonl, human_eval.csv, analysis.md, samples.md, metrics/
app/                Gradio front end (F.1)
tests/              offline end-to-end smoke test (synthetic data, tiny models)
notebooks/          run_kaggle.ipynb - full GPU run + weight upload
```

Conventions:
- Hyperparameters live only in each part's `config.py`, copied from the brief.
- Every script runs from the repo root as `python -m <part>.<script>`.
- All outputs go to `results/` (figures ≥ 2160 px wide) and `checkpoints/`.
- Every number in `results/tables.md` is read from `results/metrics/*.json`, which the runs write themselves.

## Setup

```bash
git clone https://github.com/MeMorphLing/tetragen.git && cd tetragen
pip install -r requirements.txt      # or: pip install -e ".[dev]" (adds the ruff linter)
# UHaT: download data.zip (https://zenodo.org/records/3670611) and unzip into starter/data/uhat/
# EuroSAT and BioASQ download automatically from Hugging Face.
```

## Run everything

| Command | What it does | Approx. time on a T4 |
|---|---|---|
| `make task0` | Task 0: unchanged `check_starter.py`, output in `results/task0_output.txt` | a few minutes (first download) |
| `make a` | MAE pre-training (100 ep) → reconstructions → few-label probe + confusion matrix | 3.2 min training |
| `make b` | VAE training (30 ep), loss curves → reconstructions, 64 samples, interpolation | 0.4 min training |
| `make c` | DDPM training (40 ep) → forward noising, 40 × 8 grid, denoising → blind-test sheet | 20.2 min training + sampling |
| `make d` | chunk + embed → retrieval metrics → 100 answers → generation metrics → samples → review sheet | 3.1 min index + 1.6 min generation |
| `make checks` | correctness checks of Section 3.6 → `results/checks.txt` | seconds |
| `make report` | Tables 1–5 → `results/tables.md`, numbers for the analysis → `results/analysis_evidence.md` | seconds |
| `make app` | Gradio app (`make app APP_ARGS=--share` for a public link) | |
| `make smoke` | full pipeline on synthetic data with tiny models, CPU, no downloads | ~15 min CPU |

The easiest path is `notebooks/run_kaggle.ipynb` (GPU T4, Internet on), which runs all of the above and uploads `checkpoints/` to Hugging Face. To run only the app with the published weights:

```bash
hf download latent-hassan/tetragen --local-dir . --include "checkpoints/*"
python -m part_d_rag.embed   # rebuilds the retrieval index (~minutes)
make app
```

### Human evaluation (Sections 3.3 and 3.5)
```bash
# diffusion blind test - label without opening results/human_eval/diffusion_answer_key.json
#   reference of all 40 classes: results/human_eval/diffusion_reference.png
#   sheet to label:              results/human_eval/diffusion_blind_sheet.png
#   write labels into:           results/human_eval/diffusion_blind_labels_member1.csv
python -m part_c_diffusion.blind_test score

# RAG: read results/human_eval/rag_review_sheet.md, write 1/0 into rag_labels_member1.csv
python -m part_d_rag.human_review score
make report
```
Both write into the single `results/human_eval.csv`.

## Results

See [`results/tables.md`](results/tables.md) (Tables 1–5), [`results/analysis.md`](results/analysis.md) (E.1–E.7),
and [`results/samples.md`](results/samples.md) (five RAG examples).

| | Headline result |
|---|---|
| MAE | Few-label probe (160 labels): **48.7 %** test accuracy (52.9 % on standardised features), chance 10 % |
| VAE | Test negative ELBO **133.6 nats** = 110.8 reconstruction + 22.8 KL |
| DDPM | Blind recognisability test (AI rater, Claude): **25 / 40** characters identified (chance 1 / 40) |
| RAG retrieval | Hit@10 **0.861**, Recall@10 **0.602**, MRR@10 **0.706** (707 test questions) |
| RAG generation | ROUGE-L **0.268**, citation precision **0.671**, "I don't know" rate 14 % (100 questions); answer check (AI rater): 13 / 20 supported, 11 / 20 correct |

### Part A – Masked autoencoder
<img src="results/figures/a_mae_reconstructions.png" width="100%">
<p float="left">
  <img src="results/figures/a_mae_pretrain_loss.png" width="49%">
  <img src="results/figures/a_mae_confusion_matrix.png" width="49%">
</p>

### Part B – Variational autoencoder
<img src="results/figures/b_vae_reconstructions.png" width="100%">
<p float="left">
  <img src="results/figures/b_vae_samples.png" width="49%">
  <img src="results/figures/b_vae_loss.png" width="49%">
</p>
<img src="results/figures/b_vae_interpolation.png" width="100%">

### Part C – Diffusion
<img src="results/figures/c_ddpm_forward_noising.png" width="100%">
<img src="results/figures/c_ddpm_denoising.png" width="100%">
<details><summary>40 × 8 sample grid (click to expand)</summary>
<img src="results/figures/c_ddpm_samples_40x8.png" width="70%">
</details>

### Part D – RAG
<img src="results/figures/d_rag_recall_at_k.png" width="70%">

### App screenshots
| MAE | VAE |
|---|---|
| <img src="results/figures/app_mae.png" width="100%"> | <img src="results/figures/app_vae.png" width="100%"> |
| **Diffusion** | **RAG** |
| <img src="results/figures/app_diffusion.png" width="100%"> | <img src="results/figures/app_rag.png" width="100%"> |
## Correctness checks (Section 3.6)

Output of `make checks` (full file: `results/checks.txt`):

```
guard: OK - no forbidden libraries, classes or pretrained weights
[MAE] masked patches per image: min=48 max=48 (all 512 images), 512/512 distinct masks, new mask every call: True
[MAE] loss on masked patches only: changing visible predictions by 1e3 changes loss by 0.0e+00; matches manual masked mean: True
[VAE] KL over 100,000 random (mu, log s^2): min=4.932e-08 >= 0: True
[VAE] KL at mu=0, log s^2=0: [0.0, 0.0, 0.0, 0.0] (exactly 0): True
[VAE] shapes: x (8,1,28,28) -> mu, logvar (8,16) -> logits (8,1,28,28): True
[DDPM] alpha_bar_T = 4.036e-05 (expected ~4e-5); sqrt(alpha_bar_T) = 0.0064
[DDPM] x_999 statistics: mean=-0.0076, std=1.0002, corr(x_999, x_0)=+0.0055, corr(x_999, eps)=1.0000 -> pure noise: True
[DDPM] forward-noising figure: results/figures/c_ddpm_forward_noising.png (t=999 panel)
[RAG] 79332 chunks, longest = 150 words (<= 150): True; consecutive chunks share exactly 30 words: True
[RAG] embedding norms: min=1.000000 max=1.000000 over 79332 chunks: all 1: True; padding ignored by mean pooling: True
[RAG] perfect retriever: hit@1=1.0, recall@1=1.0, hit@5=1.0, recall@5=1.0, hit@10=1.0, recall@10=1.0, mrr@10=1.0
```

## Compliance with the allowed / forbidden list

`python -m common.guard` runs before every `make a|b|c|d`. It statically fails the build on:
- timm, sentence-transformers, scikit-learn, any vector database, LangChain/LlamaIndex
- transformers ViT/ViTMAE classes, and any diffusers scheduler, pipeline or autoencoder
- `from_pretrained` anywhere in Parts A–C
- `diffusers` outside Part C, and `transformers` outside Part D

Specifically:
- The confusion matrix, all retrieval metrics and the top-k search are plain torch.
- MiniLM is loaded with `AutoModel`, and mean pooling is our own.
- The U-Net is built from the exact constructor in the brief, with random initialisation.

## Implementation decisions (all inside the spec)

| Where | Decision | Why |
|---|---|---|
| A | `TransformerEncoderLayer(norm_first=True, activation="gelu", dropout=0)` | ViT/MAE design. The brief's "followed by LayerNorm" is the pre-norm layout. MAE uses no dropout. |
| A | decoder feed-forward width 512 | not given in the brief; standard 4 × width |
| A | MSE in fp32, AMP fp16 elsewhere | stable loss under mixed precision |
| B | KL written as ½Σ(μ² + expm1(log σ²) − log σ²) | identical to the brief's formula, but never returns tiny negative values from float32 cancellation (check: KL ≥ 0) |
| B | test ELBO: single-sample estimate with a fixed noise seed; reconstructions decode μ | reproducible numbers; standard visualisation |
| C | schedule tables indexed by the real step t = 0..T (ᾱ₀ = 1) | code reads exactly like the equations; t ∈ {1..T} is fed to the U-Net |
| C | EMA of weights (decay 0.999) used for sampling | from Ho et al. (2020). It changes neither the architecture, the loss nor Algorithms 1–2; set `ema_decay=0` to disable. |
| D | chunks are 150-word windows, stride 120; the last window ends at the end of the abstract | at most 150 words, exactly 30 shared words, no duplicate tails |
| D | citation markers like `[2]` are removed before ROUGE-L (with stemming) | they are not answer content |
| D | answer counted as "I don't know" if it says so or says the passages do not contain the answer | Section 3.5 definition |
| D | batched greedy decoding, left padding, at most 256 new tokens, chat template | D.5 |
| D | prompt v2: the citation rule is repeated after the question; chosen over v1 on 100 **training-split** questions (citing answers 46% → 98%, correct citations 53 → 100), test set untouched | small models follow end-of-prompt instructions more reliably |
| A | extra probe on standardised features (BatchNorm without affine, as in the MAE paper App. A.2); the spec-literal probe stays the primary result | conditioning of the 200-step linear probe |

All four parts are independent: Part A uses `seed=42` and the fixed 160-image subset from `few_label_indices`, and Parts B–D are fully seeded.

> **Medical notice:** Part D answers research questions for learning purposes only. *For educational use only. Not medical advice.*