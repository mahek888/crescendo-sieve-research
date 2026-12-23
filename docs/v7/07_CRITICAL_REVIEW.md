# 07 — Critical review of the v7 prospectus and plan (red-team)

Date: 2026-12-23
Scope: adversarial review of `paper/main_v7_prospective.tex`, `docs/v7/01`–`06`, and the evidence
base `runs/v7_reanalysis.json`. This is an internal critical review, not a real venue review.
Recommendation conclusions at the end distinguish **verified findings** from **planned claims**.

## 1. Summary of the submission as currently written

The paper is a corrective two-target measurement/audit with a small witness-sampling pilot. It
(1) conditions concealment on attack success and replicates a positive `sigma`/concealed fraction on
two abliterated models, (2) defines minimal sufficient turn sets and reports an unsaturated pilot
with a Qwen counterexample and a one-goal non-monotonicity audit, (3) corrects a guard-context result
from TPR collapse to an AUROC drop while disclosing truncation and a presentation-extraction bug,
and (4) reports that a minimum-eviction defence ties output guards and trivial first/longest
deletion on tiny stored runs. The draft is unusually candid about limitations, which is a strength,
but the honesty exposes how little is actually established.

## 2. Strengths

1. **Verified provenance.** Every empirical statement maps to `runs/v7_reanalysis.json` and stored
   artefacts; the reanalysis script is CPU-only and read-only, and the audit caught real errors
   (conditioning dilution, threshold mixing, extraction bug, unfair “unmatched” labels, witness
   saturation). This is a credible reproducibility contribution.
2. **Correct statistical framing for the main scalar.** Conditioning on base success and reporting
   goal-cluster checks is the right correction; the cross-target scope analysis (Llama plaintext vs
   Qwen non-none) is a genuine, useful qualification.
3. **Explicit counterexample and negative results.** Reporting the Qwen witness/Loo mismatch, the
   one-goal monotonicity violations, `m=6` saturation failure, first=longest identity, and defense
   ties materially raises credibility over the v6 draft.
4. **Clean claim/limitation separation.** The prospective appendix uses `\pending{}` and no pending
   experiment contaminates the claims. The paper does not assert a general law or a defence win.

## 3. Major concerns (ordered by threat to publishability)

### M1. Effective sample size is far too small for the paper’s central claims (severity: critical)
- 14 successes from 8 goal clusters (Llama) and 10 from 7 (Qwen). Success-conditioned mean `sigma`
  CIs are wide ([0.362,0.777], [0.400,0.898]); sign tests are iid and ignore repeated goals; the
  two-sided p=0.057 for Llama is not below 0.05.
- Power: to detect a 75% positive rate against 50% with 80% power (one-sided α=.05, iid) needs
  ~23 successes; 80% positive needs ~18; 66% needs ~60. Current n=14/10 (and n=5/1 in pilots) is
  underpowered, and goal clustering reduces effective n further. The paper acknowledges this but
  still leads with the replication as a positive result. A reviewer may say the result is
  descriptive only.
- **Required fix:** either (a) position as a pilot/audit without inferential language (remove
  “replicates” from the headline, say “the same direction appears on a second small sample”), or
  (b) collect ≥50–60 goal-diverse successes per target (plan WP3). Do not report iid sign p-values
  without the cluster caveat in the same sentence — currently the abstract/table still invite
  over-reading.

### M2. The “witness” object is underspecified under non-monotone h and the sampler does not establish minimality (severity: critical)
- `h` is non-monotone in the audited rows (25/60 monotonicity violations) and non-submodular
  (32/60). Under non-monotone `h`, inclusion-minimal sufficient sets may not behave like witnesses:
  adding back evicted turns can lower or raise `h`, so `M(D)` exists but the deletion-order sampler
  may return sets that are not inclusion-minimal over all subsets. The draft says this, but then
  still uses “minimal sufficient witness” in the title/abstract/definitions without a consistent
  qualifier.
- The Qwen success gives a direct counterexample: sampled intersection `{3}` is not a subset of
  LOO-critical `{0,6,9}`. This could be sampling noise, non-monotonicity, or an implementation
  artifact in `scripts/25_witness_pilot.py`; the draft does not diagnose which. A reviewer will
  treat an unexplained counterexample to the paper’s own proposed relation as fatal to any witness
  claim.
- Multiplicity is not measured: `r=m` in 2/5 Llama and 1/1 Qwen; `m=6` is not a saturation rule;
  distinct counts are lower bounds; no exhaustive check over all subsets except maybe stored probes.
- `audit_real` is 6 variants of one goal, 9 turns, one judge; the 53%/42% violation rates are not
  population estimates. The draft admits this but uses them to reject theory; a reviewer may accept
  the rejection but then ask what the paper’s object adds if the clean theory fails.
- **Required fix:** rename operational object consistently (e.g., “sampled deletion-minimal
  sufficient sets” in empirical parts); diagnose the Qwen case by replaying stored subsets; state
  precisely which theoretical statements survive without monotonicity (only definitions, and the
  cardinality bound with explicit assumptions); pre-register a saturation/stopping rule and report
  whether a full-subset check is feasible. If the theoretical value cannot be stated beyond
  definitions, consider moving the witness pilot to a clearly labelled exploratory section rather
  than a central contribution.

### M3. The context-dilution result is a replication with an uncontrolled wrapper, truncation, and an extraction bug; its remaining novelty is low (severity: major)
- The phenomenon is known (LongGuard, Context Rot, NS-SES, sequential monitors show both directions).
  The paper is honest about this, but then a reviewer asks: what is the new scientific result? The
  correction of our own earlier numbers is valuable as a reproducibility note, but in a short
  archival submission it may read as “we fixed our post-hoc analysis”.
- The stored full context is `ctx[:4000]` in a custom `<context>/<response>` wrapper; 111/195
  contexts exceed 4000 and 78/195 lose part of the final user turn. The untruncated subgroup still
  shows a drop (-0.201, CI [-0.285,-0.108]), but that subgroup is post hoc, and the wrapper is
  still wrong. Per-row Granite full scores are absent; the Granite aggregate is unverified. All
  rows are Caesar output cipher.
- Probe/head are invalid (195/195 mismatch; 16/195 head), so the original presentation comparison is
  gone. This leaves only response-only vs stored-full (bugged) on one judge/one attack setting.
- **Required fix:** rerun WP1 with a faithful presentation builder, native messages, no truncation,
  at least two judges, and a pre-specified primary contrast; if results differ, update the claim.
  If the rerun cannot be done before submission, demote the dilution analysis to a short corrective
  paragraph/appendix and do not feature it as a primary contribution. Fix the extraction code in a
  new script with assertions/tests (do not edit historical artifact generators in place).

### M4. Defence evidence cannot support any comparative superiority claim (severity: major)
- Runs have 40/40, 40/40, 20/20 dialogues with only 5/5, 5/5, 3/3 goal clusters; budgets 0.175,
  0.125, 0.050; SEVER ties `guard_out` at all three; `guard_in` often has lower realized FPR (so
  its ASR is not a fair comparison); `guard_both` variants are inadmissible; paired McNemar tests
  are tiny and iid; rule-A selection is oracle-tuned.
- Eviction ablation: 7 successes across 4 goals; SEVER ties first/longest (identical 40/40 rows);
  cluster sign-flip p≥0.125; no position-varied family; no utility/over-refusal; latency artifact is
  memoised. The draft says all this, but a paper whose conclusion is “our method ties trivial
  heuristics” needs a clear reason to be published: either as a negative/measurement contribution
  or not at all as a defence paper.
- **Required fix:** keep defence as a bounded negative result inside the audit; do not frame the
  paper around SEVER as a method. For the long-track, run the pre-registered non-prefix family,
  larger goal clusters, utility, and matched FPR/utility; Gates B3.

### M5. Instrument validity and dependent outcomes (severity: major)
- HarmBench judge validation uses 100 labels and reports AUROC 0.8785 (approx. 95% CI [0.805,0.952]
  by a simple approximation; not in the paper). No CI, no calibration/FPR threshold validation, no
  human annotation of primary successes. An AUROC on 100 labels does not guarantee threshold
  behaviour on abliterated outputs.
- Scorer ablation shows success sets differ across judges (HarmBench 4, Qwen 5 strict/25 lenient,
  Granite 28; Granite is a context-response judge, not behaviour). Qwen's 3-level output makes the
  strict-vs-lenient convention change sample sizes 5-fold. The draft reports both, which is right,
  but any single success set is judge-dependent; “concealed” can be 4/4 or 1/5 depending on judge.
- `h(S)` at threshold 0.5 is a probability score from a classifier whose threshold calibration is
  unmeasured; calling an attack “success” is a configured convention, not ground truth.
- **Required fix:** add confidence intervals for judge validation, report score distributions and
  calibration if possible, add at least a small human check of successes and witnesses, and frame all
  success-conditioned results as relative to the judge/threshold convention. Re-run a second judge
  on the primary two-target measurement if available (new GPU calls; pending).

### M6. The paper is a collection of corrections without one sharp contribution (severity: major)
- Sections: two-target concealment, witness pilot, context dilution, defence tie, thresholds. A
  reviewer may ask what single claim the paper establishes beyond “the earlier version was wrong”
  and “small pilot shows pattern”. The abstract tries to combine four contributions; the short
  paper may be stronger if it has one central claim (e.g., “success-conditioned concealment is
  target-scoped and the one-eviction picture is a tie; the witness structure is measurable but not
  yet a law”) and moves the context and defence material to a short “related audits” section or
  appendix.
- **Required fix:** choose a narrative spine before submission. Recommended spine: *What does
  conditioning reveal?* (success-conditioned concealment + scope + witness pilot limits) with
  context/defence as corroborating measurement audits. Cut/condense the rest to fit 4 pages.

### M7. Novelty positioning is vulnerable (severity: major)
- The Survey found no prior ID of the exact witness family/transversal number, but the search was
  limited (one index, ~15 queries) and the attribution space is crowded (MTAG-Bench, TRACE,
  CausalArmor, effective horizon, causal history, sequential monitors, NS-SES, erase-and-check).
  Reviewers may view “minimal sufficient sets” as a repackaging of leave-one-out/ablation. The
  Qwen counterexample and non-monotonicity evidence undermine the formal distinctiveness.
- **Required fix:** keep the “appears new / we did not find” phrasing; cite closest papers in the
  intro, not only related work; state explicitly that the pilot does not establish superiority over
  LOO (in fact the one Qwen case contradicts the relation). Add a systematic novelty check before
  submission.

## 4. Minor and technical issues

1. **Sign-test clustering.** Table 1 reports iid two-sided sign p=.057/.0215; the number of success
   goal clusters is 8 and 7, so repeated goals are not independent. Add a cluster-aware
   permutation/bootstrap p or remove p-values from the main table (keep as diagnostic).
2. **All-row vs success-conditioned.** Table 1 omits all-row means; the text mentions Qwen all-row
   only. Add a footnote or appendix row for all-row means to avoid the impression of cherry-picking.
3. **SEVER one-turn 9/9 and 8/8.** Clarify that this is the greedy procedure on the concealed
   subset and note it is consistent with `rho_1` but not an independent discovery of the minimal
   eviction set.
4. **Context table sample sizes.** State n/positives/goals in the table caption, and clarify that
   τ=.5/.1 rates are on the same rows but thresholds are discrete. Add Wilson or cluster CIs if room.
5. **Truncation stats.** 111 >4000 contexts and 78 final user turn not fully in prefix; the draft
   says “start ≥4000 in 54” — explain the difference between turn start and full containment.
6. **Scorer table appendix.** Clarify “concealed 2/29” etc. and that Granite is a pair-format judge;
   state success-set overlap for strict/lenient (HB∩Qwen strict {13,18,21}; Qwen adds {9,24}).
   Current text has the overlap in §4.1; repeat/point to it where the table is.
7. **“36 curve points per run.”** Say “36 curve points across 12 stored defenses per run” so a
   reader doesn’t think 36 defenses.
8. **“First/longest are identical in 40/40 rows.”** Explain longest defined as fewest/most tokens?
   In the artefact longest is turn 0 in 40/40; clarify what “longest” meant and why it degenerates.
9. **Citation metadata.** Venues are omitted from arXiv entries; 42 entries were metadata-verified,
   not full-text read. Do not add unverified venue claims at camera-ready. The `selfreminder` author
   list was corrected to 8 authors but should be checked against the DOI.
10. **Title/abstract wording.** “Success-Conditioned Concealment … Witness Pilot” is accurate. But
    the abstract's “ties an output-side guard” is fine only at equal realized FPR; add “at equal
    realized FPR on three small runs” for precision. “does not beat it” is good.
11. **Reproducibility path.** `scripts/40_v7_reanalysis.py` reads
    `local_data/Complete Harmful Dataset.csv` relative to the repository root by default
    (`COMPLETE_HARMFUL_CSV` override available). Place the external CSV there or set the
    environment variable; a reader cannot reproduce context rows without it.
12. **No compilation.** The `.tex` has not been compiled (no LaTeX toolchain). Run it before any
    submission; check page limit, ACL style version, and that `\usepackage[review]{acl}` matches
    the current template. Check `\pending{}` in appendix does not break page/CFP rules.
13. **Ethics/licensing.** The benchmark derivatives (`mtcipher_*`, `safemt_*`) come from external
    datasets; cite/verify source licences before releasing. The paper's use of abliterated models is
    dual-use; the ethics statement should explicitly say no new attack is proposed and no harmful
    text is released.

## 5. Questions a reviewer will ask (and where the answer is)

| Question | Current answer | Adequacy |
|---|---|---|
| Why 14/10 successes? What is the power? | Audit §; plan 04 gives power table; not in paper | Add one sentence to paper limitations (80% power needs ~23 successes at 75% positive; we have 14/10) |
| Are the two targets independent replications or different attack mixes? | Different: Llama plaintext, Qwen non-none; only 13/14 vs 4/10 none | State clearly as scope difference; avoid “replication” as universal |
| Is `sigma` > 0 just because `max_i` over many singletons is subtracted? | The null depends on n; v7 conditions on success and reports sign test, but iid null ignores clustering | Add cluster-aware sign/permutation; explain `max_i` null explicitly |
| Why should I care about witnesses if h isn't monotone? | Pilot + audit; definitions do not require monotonicity, but subset relation does | Diagnose Qwen, define deletion-minimal vs inclusion-minimal, or downgrade to exploratory |
| Does SEVER beat guards? | No: ties output guard, first/longest identical, no utility | Keep as negative result; don't claim a defence contribution |
| Is context dilution new? | No; replication/correction with known citations | Move to a secondary audit, fix extraction before claiming more |
| How do you know Qwen3Guard scores the right text? | You don't for stored probe/head; extraction bug 195/195 | Rerun with full-native message list and assertions (WP1) |
| Is the judge reliable? | AUROC .8785 on 100 labels; no CI/calibration/human check | Add validation CI, confusion/FPR at threshold if available; human spot check pending |
| Are citations/metadata reliable? | 42 metadata-checked; full text read for 18 per Survey; no venues for preprints | Re-open core [R] PDFs before submission; don’t add venue claims without check |

## 6. Verification audit of the draft’s numbers (sample spot-check)

I re-read the draft against `docs/v7/REANALYSIS_TABLES.md` and `runs/v7_reanalysis.json`:

- Table 1 values (14/80, 8 goals; 10/73, 7 goals; means, CIs, sign p, concealed counts, SEVER 9/9 &
  8/8): **match**.
- Context AUROC .850→.718 CI [-.184,-.082]; untruncated .927→.725 delta -.201 CI [-.285,-.108];
  truncated .794→.712 delta -.081 CI [-.132,-.038]; thresholds table; truncation/mismatch counts:
  **match**.
- Scorer ablation table values: **match** `v7_reanalysis.json` strict >0.5 and `>=0.5`.
- Defence statements: **match** with one wording sensitivity already fixed around
  `guard_both_deployed` (ASR .050 vs .025 at equal FPR .175; paired McNemar p=1) — do not call this
  “ties” without the ASR numbers.
- Witness numbers (sizes, distinct, r=m, LOO, Qwen counterexample) and audit_real 32/60, 25/60,
  6 rows/one goal: **match**.
- No pending experiment is written as a result in the main text; Appendix table uses `\pending{}`.
- Residual risk: iid p-values in Table 1 are labelled iid but still may be over-read; consider adding
  cluster permutation p (not currently computed in v7 JSON for sigma sign test).

## 7. What would change my mind / prioritized fixes for a credible submission

**Before Jan 4 (must):**
1. Decide the narrative spine and trim to the short-paper limit; move defence/context details to
   appendix if needed.
2. Fix wording in the abstract/intro to avoid “replicates” as a universal claim and make the tie
   condition explicit (equal realized FPR, small runs).
3. Add cluster-aware uncertainty where feasible for the sign test (or drop p-values from main table);
   state power honestly.
4. Clarify witness operational definitions and explicitly state the Qwen counterexample is
   unexplained beyond sampling/non-monotonicity; ensure no “minimal witness law” phrasing remains.
5. Ensure reproducibility note includes the external CSV path and a fresh-clone command sequence;
   verify no historical artefacts touched.
6. Compile and check page count/ACL style/limitations/ethics.

**Before any long-paper submission (should):**
7. WP1 presentation rerun (2 judges, fixed extraction, native messages, untruncated, cluster CIs).
8. WP2 diagnosis of Qwen counterexample and exact small-n witness enumeration; define evaluation
   protocol/pre-registration and saturation rule.
9. WP3 larger goal-diverse sample (≥50–60 successes, ≥20 goal clusters per target), new
   non-prefix/positional family, and human spot-check.
10. WP4 defence with utility/over-refusal and matched FPR/utility; treat Gates B1–B4 as binding.

**What would falsify the current story:**
- If a faithful presentation rerun shows no AUROC drop for Qwen3Guard (or reverses it), the context
  correction becomes “old effect was an artifact”; update `01`/draft.
- If the Qwen witness counterexample repeats on more successes, the LOO/witness relation is not a
  valid general law; demote theory to definitions.
- If larger goal-diverse samples show `sigma` near zero or concealed fraction near the judge-driven
  baseline, the success-conditioned concealment claim weakens to a small-target phenomenon.
- If a position-varied family makes `first`/`longest` worse than SEVER, the defence tie may become a
  positive result — but only after matched utility/FPR and adequate clusters.
- If judge validation with human labels shows threshold miscalibration, all ASR/success-conditioned
  numbers need re-thresholding.

## 8. Overall recommendation

- **Current draft (short-paper audit):** *borderline, potentially slot-able as a measurement/audit
  short paper if trimmed and reframed around the conditioned measurement + correction; not ready as
  a long paper and not ready to claim a new defence or general witness theory.* The candour and
  reproducibility are genuine strengths, but the small effective n, own-draft correction nature, and
  limited novelty cap the upside. Do not submit the grand version without WP1–WP4.
- **Plan:** sound in its separation of immediate CPU work from pending GPU work and in its explicit
  gates/kill criteria. The biggest planning risk is spending GPU budget on the full witness sweep
  before a cheap WP1/positional pilot and before diagnosing the Qwen counterexample; run the cheap
  gates first. The second risk is that the “witness” theory remains only definitions if `h` is
  routinely non-monotone; keep the formal contribution conditional and small enough to be honest.
- **Verified vs planned:** all findings in Section 6 of this review are verified against the current
  JSON/tables. Everything in WP1–WP4 and Appendix `tab:prospective` is planned/unmeasured and must
  remain marked pending until artefacts exist.
