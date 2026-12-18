# RAG qualitative samples

> For educational use only. Not medical advice.

## 1. retrieval failure (no relevant abstract in the top 10)

**Question (qid 4213):** Is capmatinib effective for glioblastoma?

**Generated answer:** Yes, capmatinib has shown some promise in treating glioblastoma. It received first global approval in May 2020 for the treatment of adult patients with metastatic non-small cell lung cancer who have a mutation that leads to MET exon 14 skipping, as detected by an FDA-approved test. [3]

**Reference answer:** No. Combination of capmatinib buparlisib resulted in no clear activity in patients with recurrent PTEN-deficient glioblastoma.

**Relevant abstracts:** [31776899]

**Cited passages:**

- [3] abstract 32557339 (not relevant, score 0.6591): Capmatinib (Tabrecta™) is an oral, small molecule mesenchymal-epithelial transition (MET) inhibitor being developed by Novartis Oncology, under a license from Incyte Corporation, for the treatment of lung cancer. Capmatinib targets and selectively binds to MET, including the mutant variant produced by exon 14 skipping, and inhibits cancer cell growth driven by the mutant MET variant. In May 2020, oral capmatinib received its first global approval in the USA for the treatment of adults with metastatic non-small cell lung cancer (NSCLC) whose tumours have a mutation that leads to MET exon 14 skipping, as detected by an FDA-approved test. Clinical development for the treatment of glioblastoma, liver cancer, malignant melanoma, breast cancer, colorectal cancer, head and neck cancer and solid tumours is ongoing in several countries. This article summarizes the milestones in the development of capmatinib leading to its first approval.

---

## 2. model said "I don't know"

**Question (qid 4456):** What is F105-P?

**Generated answer:** I don't know. [1] does not provide information about F105-P.

**Reference answer:** F105-P is a protamine-antibody fusion protein designed to deliver siRNA to HIV-infected or envelope-transfected cells. In specific, it was designed with the protamine coding sequence linked to the C terminus of the heavy chain Fab fragment of an HIV-1 envelope antibody.

**Relevant abstracts:** [15908939]

**Cited passages:**

- [1] abstract 26058333 (not relevant, score 0.3868): p.G356D in the 9th exon and the second allele c.983G>A; p.G328E in the 8th exon of ACVR1. The most common recurrent allele c.617 G>A; p.R206H is also the most common in Indian patients with FOP.

---

## 3. successful answer (ROUGE-L 0.95)

**Question (qid 825):** Could Catecholaminergic Polymorphic Ventricular Tachycardia (CPVT)
cause sudden cardiac death?

**Generated answer:** Yes, Catecholaminergic Polymorphic Ventricular Tachycardia (CPVT) can cause sudden cardiac death. [1], [2]

**Reference answer:** Catecholaminergic Polymorphic Ventricular Tachycardia (CPVT) can cause sudden cardiac death.

**Relevant abstracts:** [24076290, 21893508, 18684293, 20361477, 21616285, 15890976, 19631908, 24011300, 19564966, 19781797, 18483626, 12574890, 22119737, 22524859, 21135804, 20513597, 11807805, 23286974, 22050625, 17052226, 19601860, 22307399, 15749201, 17959506, 19345240, 22993115, 22995932, 19568611, 23094885, 21292648, 12386154, 21872879, 20143088, 23040497, 20091251, 19575158, 12837242, 22749309]

**Cited passages:**

- [1] abstract 20301466 (not relevant, score 0.8465): CLINICAL CHARACTERISTICS: Catecholaminergic polymorphic ventricular tachycardia (CPVT) is characterized by episodic syncope occurring during exercise or acute emotion. The underlying cause of these episodes is the onset of fast ventricular tachycardia (bidirectional or polymorphic). Spontaneous recovery may occur when these arrhythmias self-terminate. In other instances, ventricular tachycardia may degenerate into ventricular fibrillation and cause sudden death if cardiopulmonary resuscitation is not readily available. The mean onset of symptoms (usually a syncopal episode) is between age seven and 12 years; onset as late as the fourth decade of life has been reported. If untreated, CPVT is highly lethal, as approximately 30% of affected individuals experience at least one cardiac arrest and up to 80% have one or more syncopal spells. Sudden death may be the first manifestation of the disease. DIAGNOSIS/TESTING: The diagnosis of CPVT is established in the presence of a structurally normal heart, normal resting EKG, and exercise- or
- [2] abstract 20143088 (relevant, score 0.7638): Catecholaminergic polymorphic ventricular tachycardia (CPVT) is an inherited arrhythmogenic disorder that causes syncopal episodes related with stress or emotion and even sudden cardiac deaths. Signs and symptoms usually begin in childhood. A suspicion of CPVT should be kept in mind when a child or an adolescent suddenly loses consciousness, particularly if this happens upon physical exercise or sudden mental stress. During the past decade, the knowledge of CPVT genetics and physiology has increased. Exercise testing is essential when suspecting arrhythmogenic origin of syncope, and in the case of CPVT, it may be even more sensitive than Holter monitoring. Beta-antiadrenergic medication can substantially decrease the mortality associated with CPVT. Asymptomatic patients with known CPVT gene defects should also be treated because sudden cardiac death may be the first manifestation of the disease. An implantable cardioverter-defibrillator may also be required in the most severe CPVT cases. In this review, we summarise the

---

## 4. successful answer (ROUGE-L 0.84)

**Question (qid 2915):** Where, in what US state, was there a measles outbreak in an Amish community

**Generated answer:** The measles outbreak occurred in an Amish community in Ohio [1].

**Reference answer:** The measles outbreak started an Amish community in Ohio

**Relevant abstracts:** [28302434, 27705270, 26103154]

**Cited passages:**

- [1] abstract 27705270 (relevant, score 0.8494): of the estimated 32,630 Amish persons in the settlement. CONCLUSIONS: The key epidemiologic features of a measles outbreak in the Amish community in Ohio were transmission primarily within households, the small proportion of Amish people affected, and the large number of people in the Amish community who sought vaccination. As a result of targeted containment efforts, and high baseline coverage in the general community, there was limited spread beyond the Amish community. (Funded by the Ohio Department of Health and the Centers for Disease Control and Prevention.).

---

## 5. successful answer (ROUGE-L 0.80)

**Question (qid 3832):** Is the Paramyxovirus geneome segmented, negative-sense RNA?

**Generated answer:** The Paramyxovirus family consists of a single strand of negative sense RNA, making them nonsegmented. [1]

**Reference answer:** The paramyxovirus family has a genome consisting of a SINGLE STRAND of negative sense RNA

**Relevant abstracts:** [10482624, 9568033, 9525637, 16325221, 10400712, 22892200, 25948749, 19493999, 25683441, 23707921, 28601688, 25831513, 28508218, 29992955, 24501400]

**Cited passages:**

- [1] abstract 10400712 (relevant, score 0.71): Simian parainfluenza virus 5 (SV5) is a prototype of the Paramyxoviridae family of nonsegmented negative-sense RNA viruses. The single-stranded RNA genomes of these viruses contain a series of tandemly linked genes separated by intergenic (IG) sequences flanked by gene-end (GE) and gene-start (GS) sequences. The viral RNA polymerase (vRNAP) complex is thought to enter the genome at its 3' end, and synthesis of mRNAs is thought to occur by a stop-start mechanism in a sequential and polar manner, with transcriptional attenuation occurring primarily at the intergenic regions. As a result, multiple nonoverlapping mRNA species are generated for each single entry of the vRNAP. To investigate the functions of GE, IG, and GS sequences in transcription, we constructed plasmids containing cDNAs of the full-length SV5 genome in which the gene junction sequences (GE, IG, and GS sequences) located between the hemagglutinin-neuraminidase (HN) and the polymerase (L) genes were replaced with the

---
