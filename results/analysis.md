# Analysis (E.1–E.7)

All numbers come from `results/metrics/*.json`, `results/tables.md` and `results/analysis_evidence.md`.
Both human-style evaluations (diffusion blind test, RAG answer check) were rated by an **AI rater (Claude)**,
because this is a single-member project; they are reported under that name, not as a team member's judgement.

## E.1 – Why does the MAE mask 75 % of an image when BERT masks only 15 % of a sentence?

Language is dense: every word carries a lot of meaning, so hiding 15 % of the tokens already makes prediction hard.
Images are highly redundant: neighbouring 8 × 8 patches of a field, forest or lake are nearly identical. With a low
masking ratio a hidden patch could be filled in by copying or interpolating its visible neighbours, and the encoder
would learn little beyond local texture. Masking 75 % (48 of 64 patches, only 16 visible, a new random choice per image
and step) removes that shortcut: the model has to infer the whole tile from scattered evidence.

Our reconstructions (`a_mae_reconstructions.png`) show what our small model actually learned within the 100-epoch budget.
It recovers the **global colour and brightness** of each tile correctly: the tan tone of herbaceous vegetation, the dark
green of forest, the blue-grey of pasture and residential areas, and bright roof patches next to visible industrial
buildings. But the predicted patches are flat, blocky averages: the stripes of the annual-crop parcels, the highway
interchange and the building edges are **not** continued into the masked regions. MSE rewards predicting the mean of all
plausible fillings, so uncertain structure is averaged away.

The training curve explains this. The masked-patch MSE fell quickly to a plateau of about 0.0075 by epoch 10 (painting
average colours), stayed there until epoch ~65, and then started to fall again, reaching 0.0062 at epoch 100 with the
steepest drop in the last epochs. The encoder was only beginning to model spatial structure when the fixed budget ended.
Even so, the frozen features carry real semantic information: a linear probe on only 160 labels reaches **48.7 %**
test accuracy (chance 10 %), and **52.9 %** when the features are standardised as in the MAE paper's probing protocol.

## E.2 – Which classes are confused most often, and why?

Most frequent confusions on the 5,400 test tiles (true → predicted):

| Confusion | Count |
|---|---|
| AnnualCrop → PermanentCrop | 216 |
| SeaLake → Pasture | 148 |
| Forest → SeaLake | 116 |
| PermanentCrop → HerbaceousVegetation | 116 |
| River → Pasture | 102 |

Per-class accuracy, worst first: Highway 0.20, AnnualCrop 0.25, River 0.34, Residential 0.47, HerbaceousVegetation 0.48,
PermanentCrop 0.54, SeaLake 0.58, Pasture 0.61, Forest 0.68, Industrial 0.73.

Three groups explain almost all errors:
- **Agricultural vegetation** (AnnualCrop, PermanentCrop, HerbaceousVegetation, Pasture) is green or brown with weak,
  similar texture at 10 m Sentinel-2 resolution. These classes differ mainly in parcel shape and row structure, exactly the
  structure our reconstructions show the encoder had not yet learned.
- **Dark, homogeneous tiles** (Forest, SeaLake, Pasture) are confused with each other. A mean-pooled feature of an encoder
  that mostly models colour and brightness sees "dark, low-texture tile" in all three.
- **Thin linear structures** (Highway, River) cover only a few of the 64 patches. Averaging all patch tokens dilutes them
  into the surrounding vegetation, so they are predicted as Pasture or crops. Highway is the worst class at 20 %.

Industrial (73 %) and Forest (68 %) are best: bright roofs and uniformly dark canopy are distinctive in colour alone.
With only 16 labelled examples per class, a linear boundary cannot separate the near-identical vegetation classes; the
probe loss was still falling at epoch 200 (1.33), and standardising the features raised accuracy to 52.9 %, which shows
that part of the gap is probe conditioning rather than missing information.

## E.3 – VAE loss terms during training; what if the KL term were removed?

| | Epoch 1 (train / test) | Epoch 30 (train / test) |
|---|---|---|
| Reconstruction (BCE, nats) | 201.5 / 149.9 | 105.3 / 110.8 |
| KL (nats) | 14.9 / 16.8 | 23.7 / 22.8 |
| Negative ELBO (nats) | 216.4 / 166.7 | 129.0 / **133.6** |

The reconstruction term fell steeply in the first five epochs and then slowly. The KL term rose from about 15 to about
23 nats: as training proceeds, the encoder spends more information on each character to reconstruct it better,
which is the rate–distortion trade-off the ELBO encodes. The test loss flattened around epoch 25 while the training loss
kept falling (129.0 vs 133.6 at epoch 30), the start of mild overfitting. KL stayed well above zero throughout, so there
was no posterior collapse.

**Without the KL term** the model becomes a plain (noisy) autoencoder. Nothing would tie q(z|x) to N(0, I): the encoder
would push the means apart and shrink the variances to make reconstruction easier, and the codes would occupy a small,
irregular region of the 16-d latent space with large empty gaps. Samples from N(0, I) would mostly land where no training
code lies; the decoder has never seen such inputs, so they would decode to blurry blobs or meaningless strokes, and
interpolations would pass through the same holes. Reconstructions would get sharper, but generation from the prior would break.

## E.4 – VAE vs. diffusion samples: which are sharper, and why?

The DDPM samples (`c_ddpm_samples_40x8.png`) are clearly sharper. They are crisp, almost binary strokes on a clean black
background, with distinct dots and separate stroke ends (e.g. every `alif`, `daal`, `haa1` and `ayn` sample in the grid).
The VAE samples (`b_vae_samples.png`) are soft, with grey halos around the strokes. Roughly half are recognisable
characters (several bowls, `alif`-like strokes, `daal`-like hooks); the rest are smeared blends of two or more shapes.

**VAE.** It maximises a single-step ELBO with a factorised Bernoulli likelihood: given one 16-d code, every pixel is
predicted independently. When several stroke positions are plausible, the likelihood-optimal output is their average,
which is grey and blurry, and the small latent plus the KL pressure keep the posterior coarse, so this uncertainty is large.

**DDPM.** Its objective (L_simple, a reweighted ELBO over 1000 steps) only asks the network to predict the added noise at
each step. Each step is a small Gaussian denoising problem that is easy to model well, and sampling composes 1000 such
steps. The noise injected at every step (σ_t z) lets the chain commit to one stroke configuration instead of averaging
over them. The 4.0 M-parameter class-conditional U-Net is also far larger than the 0.22 M-parameter VAE. The price is cost:
1000 network evaluations per sample instead of one decoder pass.

## E.5 – Which characters does the diffusion model write worst, and do they look like other characters?

In the blind test (one sample per character, shuffled, labelled without the key) the AI rater identified **25 / 40**
correctly (chance 1 / 40). The 15 misreads (truth → read as) fall into clear groups:

- **Dot-and-mark variants** (base stroke right, distinguishing mark missing or misplaced):
  cheey → jeem, rhraa → raa, zwaa → zaaa, twa → ttaa, ttaa → kaaf, taa → faa, zwaad → faa, faa → noon.
  Many Urdu letters share a base shape and differ only in the number or position of dots or a small ط mark
  (ب/ت/ٹ, ج/چ, ر/ڑ/ز, ط/ظ, ص/ض, ف/ق). At 28 × 28 a dot is only a few pixels, and the 40 × 8 grid shows the model sometimes
  scatters or drops them (see the `cheey` and `baa` rows).
- **Ambiguous base shapes**: baa → noonghunna, haa2 → twa, haa3 → hamza, raa → alif. Here the sample itself was
  unclear; one blind-sheet image (#35) is almost empty.
- **Loop letters**: waw ↔ haa2 and jeem → waw, which share a closed loop with a tail.

These are one rater's readings, so a few errors may belong to the reader rather than the model.

## E.6 – Retrieval failures (no relevant abstract in the top 10)

Retrieval failed for **98 of 707** test questions (13.9 %). Three examples:

**1. "Is capmatinib effective for glioblastoma?"** (qid 4213; relevant abstract 31776899)
The retriever returned glioblastoma-treatment abstracts about other drugs (the top passage is about Gliadel). MiniLM is a
general-domain model: "capmatinib" is a rare drug name split into sub-word pieces with little meaning, so the
embedding is dominated by the common word "glioblastoma". The generator still answered **"Yes, capmatinib has shown some
promise"**, citing a passage about its approval for lung cancer. That answer is **unsupported and wrong**: the reference
says the capmatinib combination showed no clear activity in glioblastoma.

**2. "What is F105-P?"** (qid 4456; relevant abstract 15908939)
A short code name gives the encoder almost nothing semantic to match; the nearest chunks are mutation notations such as
"p.G356D" that only share surface form. The generator correctly said **"I don't know"**, which is supported by passages
that indeed lack the answer.

**3. "Which main viral protein is targeted by the drug remdesivir?"** (qid 3807; relevant abstracts 30275474, 29511076)
The retriever found abstracts that mention remdesivir prominently but concern drug-transporter inhibition, while the
relevant abstracts discuss the viral polymerase and exoribonuclease. Lexical overlap on the drug name beat the actual
relation asked about. The generator answered that remdesivir targets the transporters MRP4, OATP1B1/1B3, MATE1 and OCT1,
copying names from passage [1] but misreading their role. It is **unsupported and wrong**: the passage says remdesivir
inhibits these transporters, not that they are its viral target.

Typical causes: rare drug and gene names that a general-domain encoder cannot represent, short code-like queries, and
many topically similar abstracts that outrank the one with the specific relation. In the 20-answer check, all three
questions without a relevant passage received an honest "I don't know", but the examples above show the model can also
answer confidently from irrelevant context.

**Answer check (AI rater, 20 answers, fixed seed):** 13 / 20 supported, 11 / 20 correct. The most serious errors were
answers that *contradict* their own passages (dexamethasone "recommended" when the passages say it should be avoided;
armodafinil "used for insomnia" when the passages list insomnia as a side effect), plus one over-cautious "I don't know"
where the answer was present.

**Prompt choice.** Two prompts were compared on 100 **training-split** questions before the test run. Repeating the
citation rule after the question (v2) raised the share of answers that cite a passage from 46 % to 98 % and doubled the
correct citations (53 → 100), at a lower citation precision on that split (0.75 → 0.69); v2 was chosen. On the test set
v2 gave ROUGE-L 0.268, citation precision 0.671 (102 / 152) and a 14 % "I don't know" rate.

## E.7 – Why is Recall@k lower than Hit@k for the same k?

Hit@k is 1 as soon as *one* relevant abstract appears in the top k; Recall@k counts the *share* of relevant abstracts
found, out of min(k, |R|). With a single relevant abstract the two coincide, but our test questions have on average
**8.66** relevant abstracts. Finding some but not all of them gives Hit = 1 and Recall < 1, and since Recall ≤ Hit for
every question, the averages obey it too:

| k | Hit@k | Recall@k |
|---|---|---|
| 1 | 0.622 | 0.622 |
| 5 | 0.816 | 0.586 |
| 10 | 0.861 | 0.602 |

At k = 1 the denominator is min(1, |R|) = 1, so Hit@1 = Recall@1 exactly, which our numbers confirm. As k grows the gap
widens: the retriever almost always finds *a* relevant abstract (86 % at k = 10), but covering all of eight or nine
relevant abstracts within ten slots is much harder.