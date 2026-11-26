# Analysis (E.1â€“E.7)

> Draft. Lines marked âŸ¨â€¦âŸ© must be filled from `results/analysis_evidence.md`, `results/tables.md` and the figures
> after the full run. Every claim must be checked against your own figures.

## E.1 â€“ Why does the MAE mask 75 % of an image when BERT masks only 15 % of a sentence?

Language is dense and every word carries a lot of meaning. Hiding 15 % of the tokens already makes the task hard,
because a missing word usually can't be guessed from its neighbours alone. Images are highly redundant: neighbouring
8 Ã— 8 patches of a field, a forest or the sea are nearly identical. With a low masking ratio, a masked patch could be
filled in by copying or interpolating its visible neighbours, and the encoder would learn little more than local
texture. Masking 75 % (48 of 64 patches, so only 16 visible) removes that shortcut. The model has to infer the
global layout of the tile from scattered evidence: where the river or road runs, where field boundaries are, which
land-cover type the colours imply.

Our reconstructions (`a_mae_reconstructions.png`) show exactly this. âŸ¨describe 2â€“3 tiles: e.g. the highway/river
course and the field stripes are continued correctly across masked regions, the colour of water/vegetation is
rightâŸ©. Fine texture is lost and predicted patches are blurry, because MSE averages over all plausible fillings.
So the model learned the *structure* of a scene rather than its pixels. That is the semantic information the
linear probe later uses (âŸ¨accuracyâŸ© with only 160 labels, against 10 % chance).

## E.2 â€“ Which classes are confused most often, and why?

âŸ¨From `analysis_evidence.md`: the top confusions, e.g. PermanentCrop â†” AnnualCrop / HerbaceousVegetation,
Pasture â†” HerbaceousVegetation, Highway â†” River, and the worst per-class accuracies.âŸ©

At 10 m Sentinel-2 resolution these classes share colour and texture statistics:
- **Vegetation types** (annual crop, permanent crop, pasture, herbaceous vegetation) are all green or brown with
  weak, similar textures. They differ in management patterns (rows, parcel shapes) more than in colour.
- **Highway vs. river** are both thin linear structures crossing a vegetated background.
- **Industrial vs. residential** are both grey, built-up and high-frequency.

The encoder's mean-pooled feature summarises global colour and layout well, which separates Forest, SeaLake and
Residential. A linear classifier fitted on only 16 examples per class cannot learn the finer boundaries between
near-identical vegetation classes.

## E.3 â€“ VAE loss terms during training; what if the KL term were removed?

âŸ¨From `analysis_evidence.md` and `b_vae_rec.png` / `b_vae_kl.png`: the reconstruction term fell from â€¦ to â€¦
nats; the KL term rose from â€¦ to â€¦ nats and then levelled off.âŸ©

At the start the posterior is close to the prior (KL â‰ˆ 0) and reconstructions are poor. As training proceeds, the
encoder spends information (nats of KL) to encode each character more precisely, so reconstruction falls steeply
while KL rises. Both then settle at a trade-off where encoding more information no longer pays for its KL cost.
The test curves track the training curves closely, so the model does not overfit.

**Without the KL term** the model becomes a plain (noisy) autoencoder. Nothing ties q(z|x) to N(0, I):
- The encoder would push the means far apart and shrink the variances to make reconstruction easier.
- The codes would occupy a small, irregular region of latent space with large empty gaps.
- Sampling z ~ N(0, I) would mostly land where no training code lies. The decoder has never seen such inputs,
  so samples would be blurry blobs or meaningless strokes rather than characters.
- Interpolations would also pass through these holes.

Reconstructions would get sharper, but generation would break.

## E.4 â€“ VAE vs. diffusion samples: which are sharper, and why?

The DDPM samples (`c_ddpm_samples_40x8.png`) are clearly sharper than the VAE samples (`b_vae_samples.png`).
âŸ¨one concrete observation, e.g. crisp stroke ends and dots vs. soft grey halosâŸ©

**VAE.** It maximises a single-step ELBO with a factorised Bernoulli likelihood. Pixels are predicted
independently given one 16-dimensional z. When several stroke positions are plausible, the expected-likelihood
optimum is their average, which is grey and blurry. The small latent and the KL pressure make the posterior
coarse, so this uncertainty is large.

**DDPM.** Its objective (L_simple, a reweighted ELBO over 1000 steps) only asks the network to predict the noise
at each step. Every step is a small Gaussian denoising problem, which is easy to model well. Sampling composes
1000 such steps, and the injected noise Ïƒ_t z lets the chain commit to one stroke configuration instead of
averaging over them. The U-Net also conditions on the class label and has far more capacity. The price is cost:
1000 network evaluations per sample against one decoder pass for the VAE.

## E.5 â€“ Which characters does the diffusion model write worst, and do they look like other characters?

âŸ¨From the blind test in `analysis_evidence.md` (misread â†’ read as) and rows of the 40 Ã— 8 grid.âŸ©

Many Urdu letters share a base shape and differ only in the number or position of dots (Ø¨/Ù¾/Øª/Ù¹/Ø«, Ø¬/Ú†/Ø­/Ø®,
Ø¯/Úˆ/Ø°, Ø±/Ú‘/Ø²/Ú˜, Ø³/Ø´, Øµ/Ø¶, Ø·/Ø¸, Ø¹/Øº, Ù/Ù‚). At 28 Ã— 28 a dot is only a few pixels. Characters the model wrote
worst âŸ¨listâŸ© were mostly read as their dot-variant âŸ¨examplesâŸ©: the base stroke was correct but the dots were
missing, merged or misplaced. âŸ¨Also mention any class with high writer variability.âŸ©

## E.6 â€“ Retrieval failures (no relevant abstract in the top 10)

âŸ¨Three cases from `analysis_evidence.md` / `rag_failure_cases.json`. For each: question, what was retrieved,
why MiniLM missed it, whether the generator still answered, and whether that answer was supported.âŸ©

Typical reasons:
- **Vocabulary mismatch.** The question uses a gene symbol, abbreviation or drug name while the relevant abstract
  spells it out or uses a synonym. A general-domain 6-layer MiniLM has no biomedical synonym knowledge.
- **Topical but wrong neighbours.** Many abstracts discuss the same disease, so the top hits match the topic words
  but not the specific relation asked about.
- **Truncation and chunking.** The answering sentence may sit in a chunk dominated by other content, which
  dilutes its mean-pooled vector.

âŸ¨Generator behaviour: e.g. answered "I don't know" in â€¦ of the 3 cases (correct behaviour); in â€¦ it answered from
background-like passages, and the human check marked it supported/unsupported.âŸ©

## E.7 â€“ Why is Recall@k lower than Hit@k for the same k?

Hit@k is 1 as soon as *one* relevant abstract appears in the top k. Recall@k counts the *share* of relevant
abstracts found, out of min(k, |R|). With a single relevant abstract the two coincide. When a question has several
(on average âŸ¨mean relevantâŸ© per test question here), finding some but not all of them gives Hit = 1 but
Recall < 1. Since Recall â‰¤ Hit holds for every question, the averages obey it too. âŸ¨Numbers: Hit@10 â€¦ vs Recall@10
â€¦âŸ© At k = 1 the denominator is min(1, |R|) = 1, so Hit@1 = Recall@1 exactly.
