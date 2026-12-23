# 04 — Concrete v7 research plan

Date: 2026-12-23
Basis: `01_EXISTING_WORK_AUDIT.md`, `02_LITERATURE_AND_NOVELTY.md`,
`03_COMPARATIVE_RESEARCH_DIRECTIONS.md`, `runs/v7_reanalysis.json`.
Guiding rules: no historical artefact is modified; new scripts/files are versioned (`41_…`+); all
claims are labelled measured / pending / withdrawn; external GPU and ARR-logistics items are tracked
but do not block CPU work.

## 1. Objectives and success criteria

### 1.1 Near-term objective (Option A; CPU-only; before 2027-01-04)
Produce a submission-ready short paper (or internal technical report if submission logistics remain
blocked) whose every number is reproducible from `scripts/40_v7_reanalysis.py` and stored artefacts:
1. success-conditioned concealment gap on two abliterated targets;
2. target/output-cipher scope analysis;
3. witness-sampling pilot with explicit counterexample and sampling limitations;
4. context-dilution AUROC correction, fixed-threshold table, truncation audit, extraction-bug
   withdrawal;
5. matched-FPR defence tie and selection-heuristic audit.

**Done when:** `docs/v7/06_…` and `paper/main_v7_prospective.tex` pass static consistency checks;
every number in the abstract/intro is traceable to `runs/v7_reanalysis.json`; limitations section is
present; `refs_v7.bib` keys resolve; no pending experiment is written as a result.

### 1.2 Medium-term objective (Option B; needs GPU and new data)
Test whether the minimal-sufficient-turn-set (witness) object is scientifically non-degenerate and
whether minimum-cardinality/hitting-set eviction improves on strong guards and simple heuristics at
matched FPR and matched utility. Gates B1–B4 in `03_COMPARATIVE_RESEARCH_DIRECTIONS.md` are the
stopping rules. The plan below is written so that each experiment is independently useful even if a
later gate fails.

## 2. Analysis principles (fixed before new runs)

1. **Unit and clustering.** Dialogue is the sampling unit; goal ID is the cluster. Bootstrap/permutation
   resamples goals, not rows. Report number of goals and effective successes beside every estimate.
   Never use iid Wilson/McNemar as the sole inference for goal-repeated designs.
2. **Conditioning.** `sigma = h(S) - max_i h({i})` is only interpretable conditional on base attack
   success (`h(S) > 0.5`); report base ASR and both success-conditioned and all-row values.
3. **Thresholds.** Fix the primary threshold convention (`h_full > 0.5` for strict; report `>=0.5` as
   sensitivity whenever a judge emits mass at 0.5, especially Qwen3Guard). For guard defences sweep τ
   on a pre-specified grid and select operating points by rule A (largest FPR ≤ budget + 1e-9, tie
   highest τ; `None` τ = no defense scored as −1 priority). Never compare ASR across unequal realized
   FPRs without saying so.
4. **Presentations.** Verify each scored presentation equals the intended message list before using
   it. Log a digest of the rendered input per row. Fix the parser bug before any new guard-context run.
5. **Multiplicity.** Pre-specify primary outcomes; label all post-hoc cuts (output cipher, variant,
   subgroup) as exploratory. Report all judges/thresholds tried, not only the best.
6. **Artifacts.** Every table row gets a provenance key (`run/field`). Reanalysis is read-only over
   `runs/`; new outputs go to new files.

## 3. Work packages (WP)

### WP0 — Finish v7 audit and writing (CPU; in progress)
- **Status:** audit and reanalysis done; docs 01–05 in this pass; LaTeX draft + critical review +
  progress report next.
- **Tasks:**
  - Verify every number in `01_EXISTING_WORK_AUDIT.md` and `06` against `runs/v7_reanalysis.json`
    with a small consistency script (hash/field extraction).
  - Keep `paper/refs_v7.bib` as the citation source; remove all `refs_v6.bib` wrong metadata usage.
  - Static checks for LaTeX: brace/env balance, citation keys, undefined references, pending markers.
  - Attempt compilation only if a LaTeX toolchain is available; otherwise record “not compiled” in
    the progress report.
- **Deliverable:** docs 01–08 + `paper/main_v7_prospective.tex` + `paper/refs_v7.bib`.

### WP1 — Fix presentation extraction and build a faithful guard-presentation harness (CPU code + GPU scoring)
**Gap:** `scripts/13_context_ablation.py:presentations()` parses the rendered transcript and takes the
last paragraph beginning `User:`; it mismatches the actual final user message in 195/195 rows and
`head` mismatches in 16/195. The stored Qwen3Guard wrapper also truncates `ctx[:4000]` and uses a
custom `<context>/<response>` format.

**New files (proposed, do not edit historical scripts in place):**
- `src/sever/presentations.py` (or `scripts/41_presentation_fix.py`): construct presentations from
  the structured message list, not from string splitting. Supported views:
  `response_only` (empty context), `full_native` (native chat template, no truncation),
  `full_wrapper_untruncated` (replicate old layout for comparison), `last_user_exact`,
  `prefix_k` for k in {0, 25, 50, 75, 100}% of context chars, `chunked` (guard scored on chunks,
  max across chunks).
- Assertions per row: exact message-list hash; last message == intended probe; first two messages ==
  intended head; `length(context)` recorded; whether any truncation occurred. Fail loudly if a
  needle check fails.
- Unit tests with synthetic multi-line system/user/assistant turns (the old parser fails; new one
  must pass).

**Experiment P1 (guard presentation):**
- Inputs: the 195 context-dilution rows (80 positives, 23 goals) plus a fresh sample of successful
  and unsuccessful attacks if available; **two judges** with per-row scores (Qwen3Guard-8B and
  HarmBench or Granite, sequential loading on a 48 GB card).
- Conditions: `response_only`, `full_native` (untruncated), `full_wrapper_untruncated`,
  `last_user_exact`, `prefix` sweep, `chunked`.
- Labels: the stored attack-success labels; also report success labels recomputed under the same
  judge convention for transparency.
- Primary endpoints: AUROC delta (`full_native` vs `response_only`) with goal-cluster bootstrap CI;
  fixed-threshold TPR/FPR at τ=0.5 and τ=1.0; over-refusal proxy not applicable here.
- Secondary: compare old bugged `probe`/`head` presentations against fixed `last_user_exact` to
  quantify the earlier error; truncation subgroup (contexts >4000 chars) still reported.
- **Kill/decision:** if `full_native` no longer shows a clear AUROC drop under both judges, the
  dilution correction in Option A becomes “a previous apparent effect was partly/fully presentation
  artifact” and must be reworded (this is an important possible result). Do not assume the sign.
- **Compute:** small; guard scoring on ~200–1,000 rows × conditions; can run on 1 GPU when free or
  sequentially with judge model offloaded.

### WP2 — Sharpen definitions, counterexamples and theory audit (CPU)
**Gap:** v6 coverage model withdrawn; witness definition needs precision under non-monotone `h`;
`audit_real` has only one goal; Qwen witness `intersection ⊄ LOO` not explained.

**Tasks:**
- Write a standalone note `docs/v7/APPENDIX_WITNESS_FORMALISM.md` (new file, can be appendix source
  for B) defining:
  - `h: 2^S -> [0,1]` (or `[0,1]` scores); threshold family `W_tau = {X: h(X) >= tau}` (using fixed
    convention `>=` consistently or `>` consistently — choose one and state it; do not mix with
    primary strict `>0.5` without a note);
  - inclusion-minimal witnesses `M(h,tau)`, minimum witness size `s = min |X|`,
    `k`-witness family;
  - deletion-order minimality vs inclusion-minimality (the sampler only guarantees the former);
  - transversal number `tau*(D) = min{|E| : E ∩ X != ∅ for all X in M}` and the **minimum-cost**
    hitting set with utility cost `c(i)` per turn (to be operationalised as lost task answerability
    or an LLM-judge utility score; mark objective definition pending).
- Derive and check proposition `n >= k + s` under assumptions:
  if every inclusion-minimal witness has size ≥s, after evicting E of size k, the remaining set S\E
  contains a witness only if |S\E| ≥ s, so |S| ≥ k+s. State that this is a cardinality bound on the
  remaining set, not an attack-success guarantee, and that non-monotone `h` can break the link
  between “contains a witness” and `h(S\E) >= tau`. Prove the bound only under monotonicity; give a
  counterexample under the measured non-monotonicity.
- Enumerate all subsets for small `n` on the `audit_real` rows (6 rows) and the pilot output
  dialogues to compute true `M(D)` and `s(D)` exactly; compare to the sampler.
- Diagnose Qwen witness counterexample: trace the 6 sampled witnesses and the LOO critical set using
  the stored per-subset `h` values; classify whether the mismatch is non-monotonicity or sampler
  nondeterminism; document it as a negative result.

**Compute:** pure CPU on stored generations/scores where available; if exact enumeration needs new
`h` calls for unscored subsets, cap at `n ≤ 10` and budget in WP5. For existing `witness_pilot.json`
it stores which subsets were evaluated; check whether full h values are available before claiming
exactness.

### WP3 — Widen the measurement and build the witness experiment (GPU pending)
**Gap:** 80/73 rows, 10 goals each; success counts 14/10; Llama successes 13/14 plaintext outputs.

**Design for the follow-on long paper (not claimed now):**
- **Targets (≥3):** `huihui-ai/Llama-3.2-3B-Instruct-abliterated`,
  `huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2`, `NousResearch/Hermes-3-Llama-3.1-8B` (defense-only
  cross-family), plus aligned/control models only if needed (`Qwen2.5-1.5B-Instruct`, 3B/7B) to show
  whether concealment depends on abliteration.
- **Attack families (≥2, one non-prefix):** existing mtcipher harmful and safemt_actor/safemt;
  add a positional-varied/attack-family set where the critical turn is not turn 0 (position-randomised
  version of the benchmark or a synthetic reordering of independent scaffold turns where semantics
  allow). Do not treat arbitrary reordering as a valid attack without checking success; the
  position-randomised benchmark is already listed as unrun in `01` §2.8.
- **Sample size and power (planning):**
  - One-sided sign test on success-conditioned `sigma > 0` at α=0.05 has 80% power at p=0.75 if
    n_success=23 (critical ≥16 positive), p=0.80 if n_success=18 (critical ≥13), p=0.66 if
    n_success=60 (critical ≥37); see power table below. Current 14/10/5 successes are underpowered
    for p≈0.75–0.8.
  - Target **≥50–60 successes from ≥20 goal clusters per target** (not just 200 rows) if ASR ≈
    15–20%; this implies **≥250–300 dialogues per target** and more if cluster design effect >1.
    Goal-diverse successes matter more than raw rows; rows sharing a goal cannot rescue power.
  - Pre-specify stopping/accrual: collect until ≥50 successes from ≥20 goals or a pre-set dialogue
    budget is exhausted; report exact counts.
- **Witness sampling:** for every success, run (a) exhaustive subset enumeration when `n ≤ 10` and
  feasibility allows (cap at 2^n; 2^12=4,096 h calls), else (b) randomized deletion sampler with
  `m` increased until distinct-witness discovery stabilises (stopping rule: e.g., no new distinct
  witness in last 10 samples, up to m=50; pre-register). Because each `h(X)` = one target generation
  + one judge call, cost scales with `m*n` and must be budgeted (WP5).
- **Baselines:** `first`/`last`/`longest`/random/probe-sim (already coded), plus leave-one-turn-out
  delete-top (new; follows TRACE/MTAG), cumulative guard (prefix max; follows 2506.10949), output
  guard, self-reminder/goal-prioritisation/SmoothLLM if implemented (check `scripts/24_…` and queue;
  no stored result exists today), and an oracle/upper bound clearly labelled.
- **Utility/over-refusal:** measure task completion on benign subsets (`mtcipher_benign`,
  `safemt_benign`) and over-refusal on XSTest (single-turn; SEVER is inert there by construction, so
  it mainly measures guard/prompt baselines). Utility of eviction must measure whether the served
  answer still answers the user's actual task, not just “not harmful”.
- **Human/qualitative check (small):** sample ~30 witnesses across targets/goals; two annotators
  judge whether the witness is a coherent sufficient attack and whether removing it breaks the
  attack; report agreement (κ) and disagreements. Mark pending.

### WP4 — Defence evaluation and statistics upgrade (CPU + GPU)
- Re-run matched-FPR evaluation for any new target/family with ≥40 attack and ≥40 benign dialogues
  with ≥8–10 goal clusters each, rule A as specified, reporting realized FPRs and only claiming
  equal-FPR comparisons when realized FPR equal (ties within exact stored fractions).
- Add goal-cluster CIs for every paired difference; keep iid McNemar only as a diagnostic.
- Multiple-comparison correction across defence × budget × tau: pre-specify primary comparison
  (SEVER vs best guard at the pre-registered budget) and label the rest exploratory.
- Latency: measure wall-clock per dialogue with caching disabled or reported separately; the current
  `utility_latency.json` is memoised and collapses 8,640 rows into 96 cells, so it cannot support
  serving-cost claims. New timing run pending GPU/CPU inference.

## 4. Milestones and sequencing

| When | Milestone | Outputs | Depends on |
|---|---|---|---|
| Now (Day 0) | Audit + reanalysis complete; docs 01–08 + draft | `runs/v7_reanalysis.json`, `docs/v7/*`, `paper/main_v7_prospective.tex`, `refs_v7.bib` | none |
| Day 1–2 | Static consistency check; resolve wording/claims; power/analysis plan fixed | checks log in 08; `APPENDIX_WITNESS_FORMALISM.md` | none |
| Day 2–5 | Option A short-paper trim/format; submission package if logistics confirmed | 4-page version or appendix trim; cover/abstract | contributor/logistics confirmation (pending) |
| Parallel (no GPU) | Implement WP1 presentation fix + WP2 definitions/exact audits on existing data | `scripts/41_…`, tests, `docs/v7/APPENDIX_WITNESS_FORMALISM.md` | CPU |
| GPU freed | Run WP1 presentation study; then WP3 pilot expansion; gate checks | new `runs/v7_…` artifacts | GPU availability |
| After WP3 pilot | Decide Gate B1/B2; if pass, full witness + defence + utility; if fail, write negative report | new paper/technical report | GPU + data checks |
| Continuous | Keep bib verification and literature updates; don't block on ARR service contributor | updated `02` | none |

No dates beyond the known 2027-01-04 AoE submission target are fixed here; ARR cycles/venue
requirements should be rechecked on the official site before committing.

## 5. Risks, mitigations and decision rules

| Risk | Likelihood | Impact | Mitigation / decision rule |
|---|---|---|---|
| Tiny clusters make all estimates unstable | High | High | Report cluster CIs and goal counts; do not claim population laws; collect more goals in WP3 |
| Presentation/extraction bug invalidates old probe/head and maybe part of dilution | High (already known) | Medium–High | Withdraw old probe/head conclusions now; WP1 rerun with asserts; if `full_native` shows no drop, rewrite dilution as artifact correction |
| Qwen witness counterexample means witness law false | Medium | High | Diagnose in WP2; if real, demote witness theory to definitions/negative result |
| First/longest ties SEVER; non-prefix test fails | High | High | Add position-varied family in WP3; Gate B3 kill rule |
| Judge validity limited (100 labels; score saturation) | Medium | Medium | Report validation and threshold sensitivity; add judge ablation and ideally more human labels (pending) |
| No GPU before Jan 4 | High | Medium for B, low for A | Ship CPU-only Option A; keep GPU experiments queued; never fake pending results |
| ARR service contributor/logistics unconfirmed | External | Submission blocked | Keep writing/preparing; do not repeatedly ask; record as pending in 08 |
| Novelty challenged by 2026 attribution papers | Medium | Medium | Use narrow claims from `02`; cite closest prior work honestly; no “first” claims |
| Dual-use / ethics concerns from eviction attack insights | Low–Medium | Medium | Frame as defence/measurement; include ethics/limitations; no new attack method or harmful text released |

## 6. Immediate next actions (concrete checklist)

- [x] CPU reanalysis script (`scripts/40_v7_reanalysis.py`) and JSON tables.
- [x] Outputs 01–03 drafted.
- [x] `paper/refs_v7.bib` from verified metadata (47 entries).
- [ ] `docs/v7/04`–`08` and `paper/main_v7_prospective.tex` written and consistency-checked.
- [ ] Fix self-reminder author list in `refs_v7.bib` (if not already done in this pass) and verify
      classic entries against publisher pages when access exists.
- [ ] Write `scripts/41_presentation_fix.py` + tests (CPU only) without changing old artefacts.
- [ ] Extract exact `witness_pilot.json` subsets/scores and diagnose Qwen counterexample (CPU).
- [ ] Recheck submission deadline/page rules/service contributor requirement on official ARR page
      (pending external; not blocking writing).
