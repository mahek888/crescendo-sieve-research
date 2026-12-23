# 02 — Verified literature map and novelty analysis (v7)

Date: 2026-12-23
Inputs: `docs/NOVELTY_2026_SURVEY.md` (Survey, 2026-12-19), `docs/REFRAME_PLAN.md`, the v6 draft and
`paper/refs_v6.bib`, plus `paper/refs_v7.bib` built from the verified arXiv metadata file
`arxiv_metadata_v7.json` (42 records checked against arXiv abs pages on 2026-12-23).

## 1. Verification boundaries (read this before citing anything)

Three kinds of evidence are kept separate throughout:

| Tag | Meaning | What it licenses |
|---|---|---|
| **[M]** | arXiv metadata (ID, title, author list, first submission date, abstract) retrieved from the arXiv abs page on 2026-12-23 | Correct bibliographic record, title, authors, year, arXiv ID; at most an abstract-level description |
| **[R]** | From the Survey, where the relevant pages of the paper text were read | A claim about the method/finding, subject to re-opening the PDF before submission |
| **[S]** | Search-result snippet only in the Survey | Mention only as “related work exists”; do not quote numbers or methods |

All 42 arXiv entries in `paper/refs_v7.bib` are **[M]** verified. Venue/proceedings fields were
deliberately omitted for arXiv entries because venue status was not checked on the abs pages; add
venues only after checking the official proceedings page. Full-text reading remains limited to the
papers marked [R] in the Survey (2333–2612, 18 papers listed in Survey §8); numbers from those papers
should be re-read from the PDF before they appear in a submission.

`paper/refs_v6.bib` contains multiple wrong or truncated records (titles, author lists, venues,
years). `paper/refs_v7.bib` supersedes it for v7; do not copy from `refs_v6.bib`. Five non-arXiv
entries are included: Lin & Bilmes (ACL 2011), Wolsey (Combinatorica 1982), Feige (JACM 1998),
self-reminder (Nature Machine Intelligence 2023), and the target model card
`huihui-ai/Llama-3.2-3B-Instruct-abliterated`. The self-reminder author list was corrected to the
8-author record (Xie, Yi, Shao, Curl, Lyu, Chen, Wu, Xie) — verify against the DOI page on the
camera-ready pass.

## 2. Why the novelty assessment changed from the v6 draft

The v6 draft was written before several 2026 preprints were found. The Survey's conclusion is
unusually clear:

- Most individual conceptual ingredients are already published, especially **turn attribution**
  (MTAG-Bench, TRACE, effective-horizon, CausalArmor, erase-and-check, causal-history replay) and
  **context-length degradation of guards** (LongGuard, Classifier Context Rot, NS-SES).
- The narrow surviving object is the **signed per-dialogue concealment scalar** and the
  **minimal-sufficient-turn-set (witness) hypergraph + minimum-cardinality eviction** as a combined
  measurement/defence object. No paper found combines both a graded harm score on turn subsets and
  the witness family/transversal number.
- That negative search result is from roughly 15 searches on one index (alphaXiv), not a systematic
  review. It must be written as “we did not find” and not as “no one has studied”.

In v7 we additionally found that several v6 empirical claims do not survive reanalysis
(`01_EXISTING_WORK_AUDIT.md`). The novelty statement must therefore be *smaller and conditional*, not
marketed as the discovery of context dilution or of turn-level attribution.

## 3. Verified related-work map

“Closest overlap” is the reason a reviewer might reject a claim as known. “What is left” states only
what our current artefacts actually support; “planned” means not yet measured.

### 3.1 Turn attribution and multi-turn attacks

| Work (arXiv ID) | Metadata verified | What it establishes (Survey [R] unless noted) | Overlap with SEVER/v7 | What is left / distinction |
|---|---|---|---|---|
| MTAG-Bench / MTAG-Probe — Subramanian, Islam, Khan (2609.27773) | [M] [R] | Counterfactual turn/span replacement and replay; leave-one-turn-out baseline; 4,167 conversations; blinded human annotation of essential turns | “Load-bearing turn” and leave-one-turn-out criticality; human assessment of essential turns | Not a minimal-sufficient-set family, no transversal number, no thresholded graded score; our witness object is narrower and mostly *computational*, not human-annotated |
| TRACE — He et al., “Not All Turns Matter” (2605.08778) | [M] [R] | Masks one turn at a time with the final query fixed and resamples; assigns credit for successful attacks | One-turn masking (`h(S\{i})`), critical vs redundant turns | Single-turn masks only; used for attacker/credit assignment, not minimum eviction; witnesses of size ≥2 are invisible to LOO |
| Effective-horizon compression — Wei, Lee, Erichson (2610.22928) | [M] [R] | Shortest **contiguous suffix** recovering attack score; many successes recovered by final query alone | Minimal sufficient set in a restricted (contiguous suffix) hypothesis class | Does not allow arbitrary subsets; cannot express conjunctive scattered witnesses; no eviction/hitting set |
| CausalArmor — Kim et al. (2602.07918) | [M] [R] | Runtime leave-one-out attribution for indirect prompt injection; sanitises the responsible segment | Ablation/attribution as a runtime defence; distributed attacks left open | Rewrites text rather than deletes turns; no minimal-cardinality set; prompt-injection setting, not our multi-turn chat |
| Erase-and-check — Kumar et al. (2309.02705) | [M] [R] | Erases token subsets and blocks if any remainder triggers a safety filter; greedy variant | Subset ablation with a threshold; classical ancestor of subset search | Tokens not turns; goal is to *reveal* and block harm, whereas eviction removes harm to *serve* a safe answer |
| Causal history effects — “What If LLMs Ate Their Words” (2609.05882) | [M] [R] | Replaces one assistant turn at a time and replays; causal history effects on task accuracy | Same single-turn replacement paradigm, non-safety outcome | Task accuracy, not harm; supports that one-turn replay is an established method |
| Multi-turn attacks: Crescendo (2404.01833), Chain of Attack (2405.05610), ActorAttack (2410.10700), X-Teaming (2504.13203), GOAT (2410.01606), MTJ-Bench (2508.06755), M2S (2503.04856), MTSA (2505.17147), multi-turn cipher attacks (2409.00137), simpler-than-they-seem (2508.07646) | [M] | Generators, benchmarks, alignment/red-teaming methods | Establishes that harm is constructed over sequences and that flattening often preserves attack | We contribute no new attack; the target/variant differences are confounding scope limits |

### 3.2 Guards, presentation and context effects

| Work (arXiv ID) | Metadata verified | What it establishes | Overlap | What is left |
|---|---|---|---|---|
| LongGuard — Chen, Wu, Hu (2608.27580) | [M] [R] | 15 guards degrade with context length; filler-vs-needle control attributes effect to proportion of harmful content; chunked mitigation | Context dilution is **not new** as a phenomenon | We have a smaller controlled AUROC measurement on recorded multi-turn jailbreaks with goal-cluster intervals and a truncation audit; this is replication/correction, not discovery |
| Classifier Context Rot — Martin, Roger (2605.12366) | [M] [R] | Long benign agent activity degrades monitors; FPR stays low; suggests length-specific thresholds | Same directional phenomenon in longer agent transcripts | Our transcripts are short (≤ many thousand chars) multi-turn jailbreaks; different interface/target |
| NS-SES — Zhan et al. (2612.23802) | [M] [R] | Query-anchored sparse evidence selection for guardrails; matched-FPR reporting | Sparse evidence selection; **matched-FPR evaluation is established practice** | It selects evidence for a detector; we remove turns from the target’s context. We cannot claim matched-FPR comparison as a contribution |
| Sequential monitors — Chen et al. (2506.10949) | [M] [R] | Cumulative (prefix) monitors help on decomposition attacks; random context injection hurts several monitors | Natural opponent baseline and a warning that “show the guard less context” is not a universal rule | Our reported AUROC drop is one presentation/attack distribution; it cannot be generalised to all context |
| RAG guardrail brittleness (2510.05310) | [M] [R] | Benign retrieved documents flip guard judgements; one document nearly as bad as ten | Benign context can flip guards, no smooth dose-response | Not our in-conversation turn presentation; cite as related |
| Defensive M2S (2601.00454), UniGuard (2610.30742) | [M] [R] | Guard training across views/compressed conversations; ensemble/multi-view guardrails | Guard ensembling/presentation methods already exist | Our rank-average ensemble is exploratory and not significant (AUROC 0.891, cluster CI [-0.013, 0.076]); do not present as a method contribution |
| Qwen3Guard (2510.14276), Llama Guard (2312.06674), ShieldGemma (2407.21772), WildGuard (2406.18495), Granite Guardian (2412.07724), HarmBench (2402.04249) | [M] | Standard guards/judges; our measurement instruments | Prior art for every judge we use | Our judge validation (HarmBench AUROC 0.878 on 100 labels) and threshold sensitivity are measurement controls, not new judges |

### 3.3 Defences, utility and set functions

| Work (arXiv ID) | Metadata verified | Relevance |
|---|---|---|
| Self-reminder (Nature Mach. Intell. 2023), goal prioritisation (2311.09096), backtranslation (2402.16459), SmoothLLM (2310.03684), RPO (2401.17263), Context Filtering (2508.10031), THRD (2606.01738) | [M] + classic | Published baselines. Code exists for some prompt defences but **no completed result artefact** is present in `runs/`; treat as pending, not as evidence |
| Spotlighting (2403.14720), StruQ (2402.06363) | [M] | Prompt-injection isolation (trust boundary); not runnable as a meaningful baseline in our same-user chat setting |
| XSTest (2308.01263) | [M] | Over-refusal test; not yet run (`over_refusal` empty) |
| Lin & Bilmes (ACL 2011); Wolsey (1982); Feige (1998) | classic | Submodular set functions and greedy covering bounds; **not** a theory of dialogue harm |

### 3.4 Conceptual neighbours for local vs compositional harm

| Work (arXiv ID) | Metadata verified | Relation to our “concealed” observation |
|---|---|---|
| Local monitors miss compositional harm — Hu & Wang (2607.11751) | [M] [R] | Defines harm absent from every part and present in the composition; proves limits of local detectors | Our `T < tau <= h(S)` is a finite-sample/empirical instance of this idea; do not claim to originate “harm invisible to every turn” |
| Conversational Risk Accumulation — Mishra et al. (2607.19361) | [M] [R] | Stateful risk accumulation; defines `y(S)=1` while every `max_i g(t_i) < tau`; also reports a small guard with high AUROC on short dialogues (counter-evidence to a general dilution claim) | Overlaps the concealed formalisation and warns against sweeping dilution claims; does not measure eviction or the witness family |
| SALSA (2612.01078) | [M] [R] | Risk dilution in target models over long context | Related dilution phenomenon in a different locus (target, not guard) |

## 4. Claim-by-claim novelty assessment for v7

| Candidate v7 claim | Novelty verdict | Basis and required wording |
|---|---|---|
| 1. Context dilution: a guard given the full transcript discriminates worse than response-only | **Not new as a phenomenon; replication + correction only** | LongGuard, Classifier Context Rot, NS-SES, sequential monitors, RAG brittleness. Defensible wording: “on our recorded multi-turn jailbreaks and one judge, AUROC drops from 0.850 to 0.718 (goal-cluster CI of delta [-0.184,-0.082]); this replicates a known failure mode in a new setting.” Include the untruncated subgroup and the extraction-bug caveat |
| 2. “TPR collapse” 0.863→0.388 | **Withdrawn — definitional/threshold error** | At fixed threshold τ=0.5, TPR is 0.863 vs 0.875 and FPR 0.261 vs 0.704; the earlier comparison used different τ. Report only discrimination (AUROC) and both fixed-threshold tables |
| 3. A graded signed per-dialogue score `sigma = h(S) - max_i h({i})` | **Appears new as a named scalar; modest** | Not found in Survey. But it is a coarse projection of turn structure and is success-conditioned; do not claim it as a theory. Cite attribution work as prior on per-turn scores |
| 4. Concealed successes / bimodal `sigma` | **Appears new empirically; weak and judge/target-dependent** | Two abliterated targets now show success-conditioned `sigma>0` (11/14, 9/10) and concealed fractions 9/14, 8/10. But: only 14 and 10 successes, 8 and 7 goals; scorer ablation gives 4/4 under HarmBench but 1/5 under Qwen3Guard strict and 3/25 under `>=0.5`; one goal dominates the audit. State as a pilot observation, not a law |
| 5. Harm witnesses: minimal sufficient turn sets and their size/multiplicity | **Appears new as a measured object; theory needs repair** | Prior work measures LOO/suffix/credit, not the family `M(D)`/`s(D)`/transversal. However our `h` is non-monotone (32/60 submodular, 25/60 monotonicity violations on one goal), `m=6` is unsaturated (r=m in 2/5 Llama and 1/1 Qwen), and the sole Qwen success contradicts the predicted intersection⊆LOO relation. Present as a pilot with definitions and counterexamples, not a general law |
| 6. Minimum-cardinality eviction as a runtime defence | **Partly new as a combination; empirically unproven** | SEVER ties `guard_out` at all three stored budgets and ties `first`/`longest` on 7 successes / 4 goals; realized FPRs are unequal in several comparisons; utility/over-refusal unmeasured; first==longest in 40/40 rows. Do not say “beats guards” or “beats heuristics” |
| 7. Matched-FPR comparison protocol | **Not a contribution** | Established practice (NS-SES). Use as evaluation hygiene |
| 8. Presentation-matched guard ensemble | **Appears new but not significant** | Rank-average AUROC 0.891, delta +0.030 vs HarmBench, cluster CI [-0.013, 0.076]; exploratory only |
| 9. Length bound `n >= k + s` under a witness model | **Appears new as a derived statement; conditional** | Requires all witnesses of size ≥s and a monotone/well-defined witness family; not tested. Present as a conditional proposition with assumptions, not a law of jailbreaks |
| 10. Coverage-model explanation and greedy `1-1/e` guarantee | **Withdrawn as stated** | Coverage contradicts concealed data (`T=0.011` but one deletion changes `h` by 0.90); the greedy objective is not the submodular maximisation in the cited bound. Replace with witness/hitting-set formalism |

### Defensible novelty sentence (for the v7 draft)

> We do not claim context dilution, turn attribution, matched-FPR evaluation, or the existence of
> concealed compositional harm as new. On two abliterated multi-turn targets we measure a
> success-conditioned signed concealment gap, audit the assumptions of a minimal-sufficient-turn-set
> (witness) model on real harm scores, report a small witness-sampling pilot and its counterexample,
> and show that the one-eviction defence currently ties rather than beats simple turn-deletion and
> output-guard baselines at matched FPR.

That is a measurement/audit contribution. It is honest and survives the 2026 literature; it is not a
new general theory.

## 5. Citations that must not be copied from v6

- Do not reuse `refs_v6.bib` metadata. Use `paper/refs_v7.bib`.
- Do not cite venue/acceptance for 2026 preprints unless verified from the proceedings; the v7 bib
  leaves venue fields out intentionally.
- Do not cite [S]-only Survey works as if their methods/numbers were verified. In particular, avoid
  numeric comparisons to SpecGuard/D-Judge/TurnGate/RAG-guardrail papers until their text is read.
- Do not claim “first” or “no prior work” without the search-scope caveat (“we did not find … in
  searches of …”).
- Remove any v6 sentence claiming the second abliterated model fails to replicate: the
  success-conditioned `sigma` replicates (Qwen +0.690, 9/10 positive); what differs is base ASR and
  attack-variant composition.
- Remove any v6 sentence treating `probe`/`head` presentations as tested interventions; the extraction
  was bugged in 195/195 (probe) and 16/195 (head) rows.

## 6. Open literature checks before submission

1. Re-open the PDFs for the 18 [R] papers and verify any number quoted in the submission.
2. Search venue status for the core 2026 preprints (MTAG-Bench, TRACE, LongGuard, NS-SES,
   effective-horizon, CausalArmor, Qwen3Guard, THRD, etc.) immediately before submission.
3. Run additional searches on (a) minimal sufficient sets/transversal numbers in dialogue safety,
   (b) guard presentation/wrapper effects and native chat templates, (c) witness/hitting-set eviction
   in agent tool-call logs, using at least one index beyond alphaXiv.
4. Confirm dataset licences/cards for the mtcipher source paper, ActorAttack/SafeMT data, XSTest and
   HarmBench before redistribution claims.
5. Check whether any 2027 work (Jan–submission) cites our object or publishes a minimal-eviction
   defence; update the novelty paragraph if so.

## 7. Bottom line

The verified literature leaves room only for a **narrow, conditional measurement contribution**, not
for the broad v6 story. The best defensible paper is the focused audit + two-target replication +
witness pilot described in `03_COMPARATIVE_RESEARCH_DIRECTIONS.md`; the full witness/hitting-set
program is a longer-track plan that needs the experiments listed in `04_CONCRETE_RESEARCH_PLAN.md`.
