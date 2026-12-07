# Publication Plan: arXiv → ICLR 2027 Workshop → NeurIPS 2027 Evaluations & Datasets → Journal

**Written:** December 7, 2026. **Current draft:** `paper/preprint_v2.tex` (13 pp., single author).

Goal: one NeurIPS proceedings paper (ML count) and one bio journal paper (Nature Methods / Genome Biology / Cell Systems) from the same body of work, with one extra round of experiments.

---

## 0. Timeline

| When | Milestone | Notes |
| :-- | :-- | :-- |
| Dec 8–14, 2026 | **arXiv v2** | Fix the "must-fix" list in §1 first. Do not post with markdown artifacts. |
| Dec 15 – Jan 25, 2027 | Workshop version (4–8 pp.) + start §3 experiments | Pick workshop from the ICLR 2027 accepted list (announced Nov 29, 2026). Candidates: MLGenX, GEM, AI4Science, any negative-results workshop. |
| ~Feb 1, 2027 | **ICLR workshop submission** | Non-archival. Confirm in the CFP. |
| Feb – Apr 2027 | §3 experiments, §4 benchmark packaging, §5 rewrite | This is the real work. |
| Late Apr 2027 | Workshop talk/poster, collect feedback | Update arXiv v3. |
| Early May 2027 | **NeurIPS 2027 Evaluations & Datasets submission** | Deadline not yet announced; 2026 was May 4/6. Check neurips.cc in March. |
| Jul – Aug 2027 | Rebuttal | |
| Late Sep 2027 | NeurIPS decision | |
| Oct 2027 | **Journal submission** (extended version, disclose NeurIPS) | If NeurIPS rejects, submit the full paper to the journal instead. |

Do **not** submit to ISMB proceedings (Jan 14) or any other archival venue while NeurIPS is pending.

---

## 1. Must-fix before arXiv (this week, no new experiments)

1. **Markdown artifacts in LaTeX.** `**native 2,058-dim ...**` (line 113), `**pure orthogonal noise**` (line 264), `**class-level boundary**` and `*why*` (line 339). These print as literal asterisks. `grep -n '\*\*\|\*[a-z]' paper/preprint_v2.tex`.
2. **Abstract.** Currently ~450 words of numbers. Cut to ≤200 words, ≤5 numbers. Lead with the finding, not the inventory of rollouts.
3. **Affiliation / contact.** Single author with no affiliation reads as unreviewed. Add an affiliation line (independent researcher is fine) and an email.
4. **Numbers out of prose.** Every paragraph in Results is a wall of decimals and p-values. Move them to tables; prose states the conclusion and points to the table.
5. **Related work section.** 14 references is not defensible. Target 40–60. Must cite: OP3 competition results and winning linear models; PerturBench (Wu 2024); Ahlmann-Eltze 2025 (already cited) plus Kernfeld et al., Csendes et al., Wenkel et al., Bendidi et al. on perturbation-model baselines; CPA, chemCPA (official), GEARS, scGPT, Geneformer, scFoundation, UCE, STATE, Tahoe-100M, Parse-10M, SciPlex, L1000; Spearman–Brown / noise-ceiling usage in neuroscience (Schoppe et al.); Open Problems benchmark papers; Nature Methods "virtual cell" perspectives (Bunne et al. 2024). Position explicitly against "linear beats deep" papers: your contribution is *primary tissue + small molecules + multi-architecture + mechanism*, which none of them cover.
6. **Rename the "diagnostic instrument."** LODO ceilings, Spearman–Brown, mean/residual decomposition and Holm are standard statistics. Calling them a "formalized instrument" invites a reviewer to write "contribution 1 is not a contribution." Reframe as: "we release an audit toolkit implementing standard estimators so the protocol is reusable." Drop it from the title.
7. **Title.** Current title oversells the instrument. Something like: *Virtual cell foundation models do not transfer to primary human tissue: a cross-architecture, multi-tissue audit*.
8. **Figure 5C** labels "Arc STATE (X_hvg 2000)" and "(X_state 2058)" with identical 19.6/80.4 splits. Either show they genuinely differ or drop one bar.

---

## 2. Technical weaknesses a NeurIPS reviewer will raise (ranked by damage)

### 2.1 "You only tested frozen models" (fatal to the class-level claim)
The paper claims a *class-level boundary* but never updates any core weights. The strongest adaptation tried is `fit_predict_custom_rank_decoder` in `scripts/04_evaluate_calm_cell.py`: a Ridge (α=10) over **7 hand-crafted rank features per token** (sign, log-rank, 1/(1+0.05r), up/down counts, control expression). That adapter cannot learn gene-specific mappings at all, so `r = 0.074` is a ceiling on *that adapter*, not on CellGemma. A reviewer will say the comparison to Morgan Ridge (1024 features → 3000 outputs) is unfair to CellGemma.
**Fix (required):**
- **LoRA fine-tune CellGemma-E4B** on the k=64 anchor prompts per fold (≈64 drugs × 6 lineages × 3 donors ≈ 1,150 prompts per fold; feasible on the A6000 in hours per fold). Report the same scaling curve k ∈ {8,16,32,64}.
- **Representation probe:** Ridge from CellGemma's hidden-state / per-gene logit vector (the `ZeroShot_Logit` prior you already extract) → 3000-gene residual, same k anchors. This is the apples-to-apples analogue of Morgan Ridge. The existing `CrossTissueSubspaceCalibrator` is close; make it the headline few-shot CellGemma number, not the rank decoder.
- **Fine-tune ST-SE-Tahoe** on OP3 anchors using the official `arc-state` training entry point (it supports it). Even k=64 drugs × 6 lineages gives a few hundred (cell-set, perturbation) pairs.
If after these the gap persists, the class-level claim becomes very hard to argue with. If it closes, you have a *positive* paper ("primary-tissue fine-tuning is necessary and sufficient"), which is an easier sell.

### 2.2 "Your in-domain control also fails, so your pipeline may be broken" (fatal if unanswered)
CellGemma scores −0.022 centered on **A549 (GDPx1)**, a cell line in Tahoe, SciPlex and L1000. A reviewer reads this as pipeline error, not model failure. You currently have only the Panobinostat example as a sanity check.
**Fix (required):** a positive control where the model is *supposed* to work:
- CellGemma on a held-out **Tahoe-100M cell line** (or a SciPlex-3 line) in scRNA-seq, matched decoder, same metrics, same code path. DeepMind's model card reports numbers; reproduce them within tolerance.
- ST-SE-Tahoe on a held-out Tahoe cell line in native X_state, same `08c` code path.
- Report these as the first row of every main table: "in-domain: works; cross-assay A549: fails; cross-tissue: fails." That turns GDPx1 from a liability into a finding (cross-assay fragility).

### 2.3 Strawman ChemCPA
`08b_run_chemcpa_op3_gpu.py` is a from-scratch 128-dim additive AE trained on 8–64 drugs. Nobody expects that to work; the official chemCPA pretrains the drug encoder on L1000/SciPlex and transfers. A reviewer who knows chemCPA will call the OP3 result (0.028) a strawman.
**Fix:** run the official `chemCPA` repo with its L1000 pretraining and the same anchor splits, or rename your model (e.g., "fingerprint-conditioned AE") and stop citing it as chemCPA.

### 2.4 Hyperparameter provenance
Fixed constants appear throughout: Tanimoto τ=0.15, Morgan Ridge α=20, rank-decoder α=10, STATE decoder α=50, top-G=3000 genes. The paper does not say how they were chosen. If any were picked after looking at test folds, the baselines are optimistically biased.
**Fix:** nested CV (inner split on the k anchors) for every tunable, or pre-register them and state they were fixed a priori. Add a sensitivity table (α ∈ {1,10,100}, τ ∈ {0.05,0.15,0.5}) showing conclusions do not move.

### 2.5 STATE protocol legitimacy
ST-SE-Tahoe is run on PBMC cell sets with "a neutral reference batch (`smp_1495`)". Arc reviewers will ask whether the model received an out-of-vocabulary cell-line / batch covariate and whether this alone explains collapse.
**Fix:** ablate the batch covariate (several Tahoe batches, and the covariate zeroed), show results are invariant, and include the in-domain Tahoe positive control (§2.2). Also report the `X_hvg` head with a proper gene mapping if you can recover it from the Tahoe HVG list, rather than only X_state.

### 2.6 Power and the n=18 STATE comparison
The k-NN vs STATE paired test is p=0.188 on 18 drugs. You already admit this; reviewers will still weigh it.
**Fix:** (a) state the absolute-collapse argument (vs. 0.47–0.89 native ceilings) as the primary STATE claim and the k-NN comparison as secondary; (b) add GDPx2's 11 drugs to a pooled 29-drug test; (c) report effect sizes with CIs rather than p-values in the main text.

### 2.7 Metric choices
- Top-50 DEGs are selected on the held-out target, which rewards sign agreement on the largest true effects. Keep it (it's standard) but also report all-gene Pearson, Spearman on the full vector, and a rank-based DE-recall@50 (overlap of predicted vs true top-50) so a skeptic cannot say the conclusion is metric-specific.
- Active Q4 is ranked on donors 1–2, but the evaluation target still includes donors 1–2. Minor selection bias; either rank on a disjoint donor or state the bias explicitly.
- Report the 2→1 LODO ceiling *and* the Spearman–Brown 3-donor oracle in every figure where a ceiling line appears; say which one each percentage refers to.

### 2.8 Cross-assay vs cross-tissue confound
GDPx2/GDPx1 are bulk DRUG-seq; OP3 is 10x scRNA. The paper says this is a limitation. For NeurIPS, do one thing to break the confound: pseudobulk a Tahoe cell line to bulk-like depth and show CellGemma still works there, or find one scRNA primary-tissue drug dataset beyond OP3 (e.g., a public PBMC compound screen) and show it fails there too.

### 2.9 Statistics hygiene (already mostly good)
Compound-level aggregation, Wilcoxon, bootstrap CIs and Holm are all correct. Add: (a) a multiple-comparison statement covering *all* tests in the paper, not just the 96-test grid; (b) random-seed variance (20 seeds) on every headline number, not only the scaling curve.

---

## 3. Experiment list for the NeurIPS version (Feb–Apr 2027)

Ordered by payoff per GPU-hour. Items 1–3 are non-negotiable.

1. **Positive controls** (§2.2): CellGemma on held-out Tahoe line; ST-SE-Tahoe on held-out Tahoe line. ~1 GPU-day.
2. **LoRA fine-tune CellGemma-E4B** at k ∈ {8,16,32,64}, 5 folds, 3 seeds. ~3–5 GPU-days on A6000.
3. **Representation probe** (logit-prior → Ridge) as the headline few-shot CellGemma number. CPU.
4. **Fine-tune ST-SE-Tahoe** on OP3 anchors at k=64. ~1 GPU-day.
5. **Official chemCPA** with L1000 pretraining on the same splits. ~1 GPU-day.
6. **Nested-CV / sensitivity** for all baseline hyperparameters. CPU.
7. **STATE batch-covariate ablation** (§2.5). Hours.
8. **Extra metrics** (§2.7). CPU.
9. **Pooled 29-drug STATE test** (OP3 + GDPx2). CPU.
10. Optional: one more scRNA primary-tissue compound dataset (§2.8).

Outcome branches:
- **Gap persists after fine-tuning** → paper is "primary-tissue transfer is a class-level failure; fine-tuning on ≤64 drugs does not fix it." Strong negative result, E&D track.
- **Gap closes** → paper is "zero-shot fails, few-shot fine-tuning on the core weights recovers X% of ceiling; decoder-only adaptation does not." Still E&D-eligible, more positive, and arguably main-track viable.

---

## 4. Benchmark packaging for the Evaluations & Datasets track

E&D reviewers score the *artifact*, not just the findings. Currently the artifact is a repo with scripts and `.npz` files.

- **Name the benchmark** (e.g., *PrimaryTissue-Pert* or similar) with a versioned release.
- **Host on Hugging Face Datasets or Zenodo with a DOI**; include the curated OP3 pseudobulk tensors, donor labels, DMSO-only deltas, the 5-fold compound-disjoint splits, anchor draws (20 seeds), GDPx1/GDPx2 bundles, and Tahoe overlap lists. Check Ginkgo and GEO redistribution terms; if you cannot redistribute, ship a one-command fetch-and-curate script and host only derived artifacts.
- **Croissant metadata** (required by NeurIPS D&B since 2024), a **datasheet** (Gebru et al.), license per component, and a maintenance statement.
- **`pip install`-able package** with a single `evaluate(predictions)` entry point and a reference implementation for each baseline, so a new model can be scored in <10 lines. Keep `src/audit/diagnostics.py` as the core.
- **Leaderboard table** in the paper with every model/baseline, every tissue, both ceilings, and seed variance. This is the figure reviewers will want.
- **Evaluation protocol document**: exact definition of "anchor budget," what information a model may see, what counts as zero-shot vs few-shot. Pre-register the primary test.
- Unit tests already exist (`tests/`); add a CI badge and a test that re-derives one headline number from the shipped artifacts.

---

## 5. Rewrite plan (NeurIPS format, 9 pages + appendix)

1. **Intro (1 p.)**: the question, why primary tissue matters, three model families, one-paragraph answer, contributions as *findings* not inventories.
2. **Related work (0.75 p.)**: see §1.5.
3. **Benchmark and protocol (1.5 p.)**: datasets, curation, DMSO trap, noise ceilings, splits, metrics, baselines, hyperparameter policy. Toolkit described in one paragraph; details in appendix.
4. **Results (4 p.)**: ordered by strength of evidence:
   - In-domain positive controls work (new).
   - Zero-shot cross-tissue failure, three architectures, five tissues (Fig. 1 = leaderboard).
   - Few-shot: chemistry scales, foundation adapters do not, *fine-tuning results* (new).
   - Mechanism: CellGemma mode collapse vs STATE encoder/transition dissociation (Fig. 2–3).
   - Cross-assay (A549) as a separate finding.
5. **Discussion (0.75 p.)**: recipe for practitioners, falsifiable predictions (keep, they are good), limitations.
6. **Appendix**: every current table, prompt ablations, case studies, ChemCPA details, full stats.

Style rules for the rewrite: no number in prose that is not also in a table; no p-value in the abstract; every claim of "fails" paired with the ceiling it is measured against; no model named in `\texttt{}` more than once per sentence.

---

## 6. Workshop version (ICLR 2027, ~Feb 1)

4–8 pages. Use the current results only. Suggested cut:
- Fig. 1A (scaling), Fig. 5 (three families + STATE dissociation), Fig. 6A (multi-tissue).
- Tables 1 (main) and 6 (GDPx) only.
- One paragraph each on protocol, mechanism, limitations.
- Explicitly list the fine-tuning and positive-control experiments as "in progress" so workshop reviewers' feedback targets the right things.

---

## 7. Journal version (after NeurIPS decision)

Target: **Nature Methods** (Analysis / Brief Communication) first; **Genome Biology** second; **Cell Systems** third.
Required delta from the NeurIPS paper (journals want ≥⅓ new content; disclose the conference version):
- The biology-facing story: *which* primary-tissue programs are missed (interferon, chemokine, HDACi immunosuppression), with pathway-level analysis and the IL1B/CXCL8 hallucination case studies expanded.
- Donor noise ceiling as an **experimental design tool**: how many donors / cells per lineage are needed before a model can be evaluated at all. Power curves.
- The anchor-budget recipe (k=16–64 + chemical similarity) validated on one *new* dataset or prospectively.
- Ideally one experimental collaborator who can contribute a small prospective validation or at least lineage-level biological interpretation. A single-author Nature Methods audit of three labs' models is an unusually exposed position; a co-author with wet-lab credibility helps both review and your CV for bio-ML roles.

---

## 8. Risk register

| Risk | Likelihood | Mitigation |
| :-- | :-- | :-- |
| Fine-tuning closes the gap and the "class-level" story dies | Medium | That is a better paper. Pre-write both framings. |
| DeepMind / Arc release updated models before May | High | Re-run the pipeline on the new checkpoint; the benchmark packaging makes this a day's work and *strengthens* the E&D case. |
| Ginkgo data redistribution restrictions | Medium | Ship fetch scripts + derived artifacts only; confirm terms now. |
| Reviewer says OP3 is too noisy to conclude anything | Medium | GDPx2 (0.88 ceiling) + positive controls answer this; put GDPx2 in Fig. 1. |
| E&D deadline earlier than expected | Low | Have the arXiv v3 draft in NeurIPS format by mid-April. |

---

## 9. Status log

**Dec 7, 2026 (session 1).** Done: `paper/preprint_v3.tex` created (markdown artifacts fixed; new title; affiliation; ≤200-word abstract; "instrument" reframed as protocol + toolkit; Related Work section with 31 verified new references in `paper/references_additional.bib`; compiles with tectonic, 16 pp.). Found and fixed a cross-platform nondeterminism in the greedy log-det anchor selector (`src/active_selection/anchor_selector.py`): the chem+prior design numbers in v2 were not reproducible across machines; the paper now reports kernel-jittered means from `scripts/15b_anchor_design_stability_cpu.py` (chem-only beats random at k=8–32, p ≤ 0.03; adding CellGemma priors does not help). Added `scripts/15_reviewer_robustness_cpu.py` (τ/α sensitivity, nested CV, CellGemma Ridge/cosine-kNN probes, extra metrics, multi-seed) — first single-seed k=64 pass: Tanimoto k-NN is flat across τ ∈ [0.1, 1.0] (0.345–0.347) and Morgan Ridge across α ∈ [1, 100] (0.343–0.351); the best CellGemma probe (Tahoe-decoder LFC → Ridge, α=10) reaches 0.141 top-50 vs 0.074 for the rank decoder, still 2.5× below chemistry. Packaging: `pyproject.toml`, `src/audit/evaluate.py` single-entry scorer, `docs/DATASHEET.md`, `benchmarks/croissant.json`, `tests/test_evaluate_api.py` (re-derives the k=64 k-NN headline from the bundle). Credit-safe RunPod wrappers: `scripts/runpod_job.sh`, `scripts/runpod_launch.sh`. GPU scripts 16–19 drafted (untested on GPU). Pending: full 5-seed robustness run; workshop draft; GPU runs (need `RUNPOD_API_KEY`, repo pushed so pods can clone it, and `HF_TOKEN` for gated models).

**Dec 7, 2026 (session 1, cont.).** 5-seed robustness run finished (`results/summary_op3_reviewer_robustness.json`) and written into v3 as a new subsection + Table "Robustness": chemistry flat across τ/α and nested CV; best fair CellGemma probe (Tahoe-LFC → Ridge) 0.084 ± 0.047 at k=64 vs 0.263 ± 0.070 for k-NN (Holm p = 0.04); logit/Parse probes and cosine-kNN ≈ 0; blends never help; DE-recall and sign-accuracy agree. Workshop draft compiled at `paper/workshop_iclr2027.tex` (4 pages + 6 lines; trim one paragraph for the official style). RunPod plugin installed and authenticated; account balance read as $9.16 — enough for the positive control (~$1) and one LoRA run (~$2.50), not the full grid (~$40). Blocked on: repo push (pods clone from GitHub), HF token as a RunPod secret, user go on spend.

**Dec 7, 2026 (GPU session).** RunPod runs so far (~$1.5 spent of $9.16): (1) positive control on Tahoe A549 completed (`results/summary_positive_control_tahoe_aggregates.json`; full json/npz/rollouts remain on the terminated pod's disk — not retrieved; rerun is cheap: ~22 GPU-min with the committed `benchmarks/tahoe_a549/` cache); written into v3 as §4.1 + Table "positive control". (2) LoRA fold_0/k=64/seed0 running on pod `8myc0y1nclxoop` (A40) after three fixes to `scripts/16`: `--max_seq_len` 4096→6144 (prompts are ~4.2k tokens), `--smoke` mode, and target-only loss via `logits_to_keep` (full-vocab logits OOM'd 48 GB). Training loss 15.8→3.65 by step 40/144. Lessons: do downloads locally; never `pkill -f` on a pattern that appears in the container's own command line (killed PID 1 twice); the RunPod SSH proxy needs a PTY and hangs on `ssh host cmd`; results come back via `exec-pod` text only unless the user adds the pod deploy key (`scratchpad/pod_deploy.pub`) or runs `runpodctl receive`.

**Dec 7, 2026 (GPU session, end).** LoRA fold_0/k=64/seed0 completed on pod `8myc0y1nclxoop` (A40, ~3.2 GPU-h): loss 6.59→3.30→3.17; drug-specific top-50 r 0.031→0.048 (high-signal, p=0.82) and 0.024→0.006 (pooled) vs 0.437 for Tanimoto k-NN on identical rows (p=0.006). Aggregates in `results/summary_op3_lora_fold0_k64_aggregates.json`; written into v3 §Robustness + Limitations. Raw rollouts/priors/adapter were LOST: mounting a global volume on the running pod restarted the container and wiped the disk (lesson: mount volumes at create time; `scripts/runpod_chain_lora_dec07.sh` now copies to `/gvol` automatically). Re-generating them costs ~$1.80 (3 GPU-h). Global volume `cmxdo62u2000007l7dumq7fk1` (cvc-gpu-results) exists, empty. Balance after session: $5.37 (spent ~$3.80). Remaining GPU plan: full LoRA grid (4 k × 5 folds × 3 seeds ≈ 50–60 GPU-h ≈ $35–40 on A40) after top-up; STATE batch ablation needs `data/state_cache` shipped to a pod (1.1 GB) — do it from a pod with the global volume pre-mounted.
