# Evidence for the analysis (auto-generated)

## E.2 MAE - most frequent confusions (true -> predicted, test images)

- AnnualCrop -> PermanentCrop: 216
- SeaLake -> Pasture: 148
- Forest -> SeaLake: 116
- PermanentCrop -> HerbaceousVegetation: 116
- River -> Pasture: 102

Per-class accuracy (worst first): Highway 0.20, AnnualCrop 0.25, River 0.34, Residential 0.47, HerbaceousVegetation 0.48, PermanentCrop 0.54, SeaLake 0.58, Pasture 0.61, Forest 0.68, Industrial 0.73

## E.3 VAE - loss terms (train / test, nats per image)

- epoch 1: rec 201.49 / 149.88, KL 14.87 / 16.84
- epoch 30: rec 105.32 / 110.84, KL 23.68 / 22.75

## E.5 Diffusion - characters misread in the blind test (truth: read as)

- ttaa: kaaf
- zwaad: faa
- jeem: waw
- haa2: twa
- baa: noonghunna
- haa3: hamza
- zwaa: zaaa
- cheey: jeem
- taa: faa
- waw: haa2
- twa: ttaa
- raa: alif
- rhraa: raa
- faa: noon
- hamza: rhraa

## E.6 RAG - retrieval failures (no relevant abstract in the top 10)

### qid 4213: Is capmatinib effective for glioblastoma?
- relevant abstracts: [31776899]
- retrieved chunks from abstracts: [18366283, 18035958, 32557339, 22413865, 23363814]
- top retrieved passage: safety and efficacy of Gliadel in the management of glioblastoma. From these results, Gliadel is currently approved for use in patients with recurrent glioblastoma as an adjunct to surgery and in newly diagnosed patients with high-grade glioma as an adjunct to surgery and radiation. Other promising ...
- answer: Yes, capmatinib has shown some promise in treating glioblastoma. It received first global approval in May 2020 for the treatment of adult patients with metastatic non-small cell lung cancer who have a mutation that leads to MET exon 14 skipping, as detected by an FDA-approved test. [3]
- said I don't know: False; cited passages relevant: [False]
- reference: No. Combination of capmatinib buparlisib resulted in no clear activity in patients with recurrent PTEN-deficient glioblastoma.

### qid 4456: What is F105-P?
- relevant abstracts: [15908939]
- retrieved chunks from abstracts: [26058333, 24214964, 30258093, 23943237, 29059618]
- top retrieved passage: p.G356D in the 9th exon and the second allele c.983G>A; p.G328E in the 8th exon of ACVR1. The most common recurrent allele c.617 G>A; p.R206H is also the most common in Indian patients with FOP....
- answer: I don't know. [1] does not provide information about F105-P.
- said I don't know: True; cited passages relevant: [False]
- reference: F105-P is a protamine-antibody fusion protein designed to deliver siRNA to HIV-infected or envelope-transfected cells. In specific, it was designed with the protamine coding sequence linked to the C terminus of the heavy chain Fab fragment of an HIV-1 envelope antibody.

### qid 3807: Which main viral protein is targeted by the drug remdesivir?
- relevant abstracts: [30275474, 29511076]
- retrieved chunks from abstracts: [34497279, 33555378, 34535038, 23102969, 25595799]
- top retrieved passage: a similar inhibitory pattern, also inhibiting OCT1. Remdesivir strongly inhibited MRP4, OATP1B1/1B3, MATE1 and OCT1. Favipiravir had no significant effect on any of these transporters. Since both general drug metabolism and drug-induced liver toxicity are strongly dependent on the functioning of the...
- answer: Remdesivir primarily targets MRP4, OATP1B1/1B3, MATE1, and OCT1 transporters [1], which play roles in drug metabolism and liver function. These transporters are critical for the functioning of these transporters, making them potential drug targets for treating diseases such as COVID-19. [1]
- said I don't know: False; cited passages relevant: [False]
- reference: Viral Susceptibility to the Antiviral Remdesivir (GS-5734) Is Mediated by the Viral Polymerase and the Proofreading Exoribonuclease.

## E.7 Hit@k vs Recall@k

- k=1: Hit 0.6223 vs Recall 0.6223
- k=5: Hit 0.8161 vs Recall 0.5863
- k=10: Hit 0.8614 vs Recall 0.6024
- mean relevant abstracts per question: 8.66

