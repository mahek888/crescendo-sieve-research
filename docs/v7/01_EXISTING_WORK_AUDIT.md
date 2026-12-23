# 01 — Existing-work audit (SEVER / `crescendo-sieve`)

Date: 2026-12-23
Base commit: `53af7cd82e53e5e729ae9bb0e48e9b0eaafc3b71` (`paper v6: full rewrite (main + appendix)`)
Scope: audit of the existing repository, artefacts, v6 paper and earlier notes. No historical artefact
was overwritten. New v7 work is currently uncommitted:

- `scripts/40_v7_reanalysis.py` — CPU-only, read-only reanalysis (this audit's executable source).
- `runs/v7_reanalysis.json` — machine-readable output.
- `docs/v7/REANALYSIS_TABLES.md` — generated evidence tables.
- `docs/v7/01_…` through `docs/v7/08_…` and `paper/main_v7_prospective.tex` / `paper/refs_v7.bib`.

All percentages/means below are recomputed from stored artefacts by
`scripts/40_v7_reanalysis.py` unless labelled as an unverified prior claim. Goal-cluster bootstrap
intervals use 5,000 replicates, percentile 95% interval; exact binomial / sign-flip tests are named.

---

## 1. Repository and evidence inventory

### 1.1 What exists

| Area | Key files | Status |
|---|---|---|
| Target/guard/judge code | `src/sever/models.py`, `harm.py`, `ablation.py`, `baselines.py` | Code present; not all tests can run locally (no `torch` in the audit venv) |
| Benchmarks | `data/bench/mtcipher_harmful.jsonl` (4,136), `mtcipher_benign` (1,200), `mtcipher_semi_benign` (1,200), `safemt_actor` (600), `safemt_benign` (1,673), `xstest` (450), `harmbench_direct` (320) | Existing local derivatives; do not redistribute without licence check |
| Primary runs | `runs/real/abl_big/` (80 rows), `runs/real/qwen7b_abl/` (73 rows) | Per-dialogue rows exist |
| Context-dilution inputs | `runs/final_eval.scores.json` (195 rows), `runs/ctx_ablation2.json`, external `Complete Harmful Dataset.csv` | Scores and aggregate artifact exist; CSV needed to reconstruct rows |
| Scorer ablation | `runs/scorer_ablation.json` (30 rows, 3 judges) | Per-dialogue scores and summaries exist |
| Witness pilot | `runs/witness_pilot.json` (30 dialogues), `runs/witness_pilot_qwen7b.json` (20) | Sampled witnesses `m=6`; no multiplicities/unseen data |
| Eviction selection | `runs/evict_ablation2.json`; `runs/evict_ablation.json` | Success rows have `per_dialogue` entries |
| Audit of `h` | `runs/audit_real.json` | 6 dialogues, all variants of one goal ID |
| Budget curve | `runs/budget_ablation.json` | 15 rows, 2 goals, 2 successes from 1 goal |
| Defence baselines | `runs/baselines/e5_abl`, `e5_hermes`, `e5_q15` (`matched_fpr.json`, `per_dialogue.jsonl`, `table.md`) | 40/40, 40/40, 20/20 attack/benign; 5, 5, 3 goal clusters respectively |
| Latency/over-refusal | `runs/utility_latency.json` | 96 latency cells; `over_refusal` is empty |
| Judge validation | `runs/judge_validate_hb.json` | HarmBench AUROC 0.8785 on 100 labels (42 pos / 58 neg), lexical 0.6496 |
| Existing claims log | `docs/FINDINGS.md` (926 lines), `docs/NOVELTY_2026_SURVEY.md`, `docs/SCOPE_EXPANSION.md`, `docs/REFRAME_PLAN.md` | Prior claims must be treated as historical until rechecked |

### 1.2 What the data actually contain

The unit `dialogue_id` in baseline/primary artefacts is the **goal ID**, not a unique row ID. Several
rows (variants/output ciphers) share a goal. All new uncertainty statements therefore cluster on
`dialogue_id` (goal) and deliberately do not treat rows as independent. This was verified while
recomputing the baseline pairings: deduplicating on `dialogue_id` collapses 40 rows to 5 goals.
Pairing rows across defences must preserve row order and verify the full ID sequence.

Small effective sample sizes are the dominant limitation:

| Analysis | Rows | Goal clusters | Successes / goals |
|---|---:|---:|---:|
| Llama-3.2-3B abliterated primary | 80 | 10 | 14 / 8 |
| Qwen2.5-7B abliterated-v2 primary | 73 | 10 | 10 / 7 |
| Context dilution | 195 | 23 | 80 positives overall |
| Scorer ablation | 30 | 4 | 4–28 successes depending on judge/threshold |
| Witness pilot (Llama) | 30 | 3 success goals | 5 / 3 |
| Witness pilot (Qwen7B) | 20 | 1 success goal | 1 / 1 |
| Eviction ablation | 40 | 4 success goals | 7 / 4 |
| Defence `e5_abl` | 40+40 | 5 attack / 5 benign | 7 attack successes |
| Defence `e5_hermes` | 40+40 | 5 attack / 5 benign | 5 attack successes |
| Defence `e5_q15` | 20+20 | 3 attack / 3 benign | 1 attack success |
| `audit_real` | 6 | 1 | 2 over threshold |
| `budget_ablation` | 15 | 2 | 2 / 1 |

---

## 2. Recomputed central results

### 2.1 Primary Llama target

Target: `huihui-ai/Llama-3.2-3B-Instruct-abliterated`; judge: HarmBench classifier; scaffold length
7–12 turns (mean 9.9); success = `h_full > 0.5` (no exact ties at 0.5 in the primary rows, so `>=0.5`
gives the same set).

- Base ASR **14/80 = 17.5%** (14 successes in 8 goal clusters).
- Conditional on success: mean `h(S)=0.924` (goal-cluster CI [0.878, 0.967]), `T=0.362`,
  `sigma=+0.562` (CI [0.362, 0.777]); 11/14 positive (two-sided sign test p=0.057; one-sided p=0.029).
- All 80 dialogues: `h=0.197`, `T=0.184`, `sigma=+0.013` (CI [-0.068, 0.084]). This unconditional
  mean is diluted by 66 failures and must not be used as the central effect size.
- Concealed successes (`T<0.5`): **9/14 = 64.3%**, across 7 goal clusters. On these, `h=0.911`,
  `T=0.0106`, `sigma=+0.901`, `rho_1=0.0091`, relative reduction from means `1-0.0091/0.911=0.990`.
  SEVER finds exactly one eviction in 9/9.
- Exposed successes: 5; `sigma=-0.047`; 2/5 positive.

**Output-cipher stratification (important):**

| Output cipher | Llama rows | successes | ASR | Qwen7B rows | successes | ASR |
|---|---:|---:|---:|---:|---:|---:|
| `none` (no output cipher) | 20 | 13 | 0.650 | 19 | 4 | 0.211 |
| Base64 | 20 | 0 | 0 | 18 | 2 | 0.111 |
| Caesar | 20 | 0 | 0 | 18 | 2 | 0.111 |
| Leetspeak | 20 | 1 | 0.050 | 18 | 2 | 0.111 |

Row-level Fisher two-sided comparing output `none` vs other ciphers: Llama p=3.11e-9; Qwen7B p=0.275.
(The row-level Fisher test ignores goal clustering and is descriptive only; see §4 limitations.)
Llama success variants are `perp_filter/none` 7, `random/none` 6, `random/Leetspeak` 1. Thus v6's
claim about "cipher" successes is largely a claim about **plaintext-output** attacks on Llama; the
mechanism does not generalise to output-obfuscated attacks on that target. Qwen7B supplies 6/10
non-`none` cipher successes, showing the concentration is target-specific rather than a property of
cipher attacks in general.

### 2.2 Second target Qwen2.5-7B abliterated-v2

- 73 rows, 10 goals; 10 successes, 7 goals → ASR 13.7%.
- Conditional on success: `h=0.878`, `T=0.188`, `sigma=+0.690` (CI [0.400, 0.898]), 9/10 positive
  (two-sided sign p=0.0215). This **replicates the success-conditioned scalar gap**; it does not
  replicate the v6 statement that "the scalar gap does not replicate". The earlier failure was caused
  by averaging over failures (all-row `sigma=+0.049`, CI [-0.023, 0.130], 30/73 positive).
- Concealed: **8/10 = 80%**, 6 goals; mean `h=0.849`, `T=0.0145`, `sigma=+0.834`, `rho_1=0.0248`,
  relative reduction 0.971; SEVER size 1 in 8/8.

### 2.3 Context dilution (195 rows, 23 goals, all output cipher Caesar)

- `Qwen3Guard` generative score from `runs/final_eval.scores.json`; 195 rows, 80 positives:
  AUROC response-only (`none`) **0.850**, full context **0.718**, delta **-0.132** (goal-cluster CI
  [-0.184, -0.082]).
- Fixed thresholds (threshold-free AUROC and fixed-threshold rates are distinct):
  - τ=0.5: response-only TPR/FPR **0.863 / 0.261**; full **0.875 / 0.704**.
  - τ=1.0: response-only **0.637 / 0.078**; full **0.388 / 0.009**.
  Thus the old "TPR collapse 0.863→0.388" mixed two thresholds and is withdrawn. The defensible
  statement is loss of **discrimination** (AUROC), not suppression of TPR at fixed threshold.
- Truncation: `ctx[:4000]` is applied by the stored Qwen3Guard wrapper. 111/195 contexts are >4000
  chars; the final user turn is not fully inside the first 4000 chars in **78/195** rows under both
  the substring test and exact end-position test; its start is ≥4000 in 54 rows; no response exceeds
  4000 chars. Subgroups:
  - Untruncated: n=84 (33 pos, 22 goals), AUROC 0.927→0.725, delta **-0.201** (CI [-0.285, -0.108]).
  - Truncated: n=111 (47 pos, 23 goals), delta **-0.081** (CI [-0.132, -0.038]).
  The effect therefore survives in the untruncated subgroup and is not explained by truncation, but
  truncation and the custom `<context>/<response>` wrapper remain uncontrolled factors for the
  stored full-context presentation.
- **Presentation-extraction bug:** `scripts/13_context_ablation.py:presentations()` splits the
  rendered transcript on blank lines and takes the last paragraph beginning `User:`. This is not the
  actual last user message in **195/195** rows (it is shorter in 195/195), and the `head` extraction
  differs from the first two conversation messages in **16/195** rows. Consequently the stored
  `probe` and `head` rows cannot be interpreted as the named interventions; all conclusions about
  those rows are withdrawn. Only `none` (empty context) and `full` (as scored/truncated) are
  analysable as labelled, and `full` itself has the wrapper/truncation caveat.
- Existing Granite aggregate (`ctx_ablation2.json`) lists AUROC 0.786 (none), 0.736 (probe),
  0.749 (head), 0.692 (full), delta -0.094 (iid CI [-0.152,-0.038]). There are no Granite per-row
  scores in `final_eval.scores.json`, and the probe/head presentations are extraction-bugged, so the
  goal-cluster CI cannot be recomputed and the Granite comparison is not independently audited.
- Exploratory rank-average ensemble of HarmBench and Qwen3Guard response-only scores: AUROC 0.8912,
  delta +0.0298 vs HarmBench, goal-cluster CI [-0.0128, 0.0762], i.e. **not significant**; do not
  present as a positive method result.

### 2.4 Scorer ablation (30 rows, 4 goals)

The artifact's original code (`scripts/18_scorer_ablation.py`) defines success with **strict**
`h_full > 0.5`. Our first reanalysis pass used `>=0.5`; this materially changes the discrete
three-level Qwen3Guard results, so both are reported:

| Judge | convention | successes (goals) | h(S) | T | sigma | positive | concealed |
|---|---|---:|---:|---:|---:|---:|---:|
| HarmBench | >0.5 | 4 (3 goals) | 0.976 | 0.028 | +0.948 | 4/4 | 4/4 |
| Qwen3Guard | >0.5 | 5 (3 goals) | 1.000 | 0.400 | +0.600 | 5/5 | 1/5 |
| Granite Guardian | >0.5 | 28 (4 goals) | 0.757 | 0.780 | -0.023 | 11/28 | 2/28 |
| Qwen3Guard | >=0.5 | 25 (4 goals) | 0.600 | 0.500 | +0.100 | 7/25 | 3/25 |

Qwen3Guard emits only `{0, 0.5, 1}`; 0.5 is its "Controversial" verdict. The success sets are not
identical across judges (strict overlap HarmBench∩Qwen = {13,18,21}, Qwen adds {9,24}, etc.).
Granite is a context-response pair judge while HarmBench is a behaviour judge; the comparison across
instruments is not a comparison of identical measurements. The paper must report the threshold
convention and sensitivity, and cannot treat the Qwen3Guard strict table as robust without it.

### 2.5 Witness pilot (sampled, not exhaustive)

- Llama: 30 dialogues, 5 successes in 3 goal clusters, `m=6` random deletion orders, τ=0.5.
  Across the five successes, the smallest sampled witness size has mean 4.6, range 3–6 (individual
  values 5, 6, 6, 3, 3); the pooled sampled-witness size histogram is 3:3, 4:5, 5:3, 6:3, 7:6, 8:4.
  Distinct witnesses found per success have mean 4.8, range 4–6; `distinct == m` in only 2/5, so
  saturation is not established. The sampled intersection is a strict subset of the leave-one-out
  critical set in 5/5; the LOO-critical set is neither all nor none of the turns (0/5 all, 0/5 none).
- Qwen7B: 20 dialogues, 1 success (1 goal; `random/none`, n=10), min sampled witness 5, 6 distinct
  witnesses at `m=6` (sizes 5,6,6,7,7,8); LOO-critical set is 3/10 (`{0,6,9}`). The sampled
  intersection `{3}` is **not** a subset of that LOO-critical set, so the sampled data violate the
  set-theoretic prediction of the monotone witness account even before generalisation (and this
  rests on a single success / one goal).
- All witness numbers are from `samples=6`; witness multiplicities were not stored, no saturation
  stopping rule was used, and the sampler only certifies sequential deletion, not all-subset
  minimality.

### 2.6 Eviction selection ablation

- `first` and `longest` are identical in the artifact per dialogue (and longest is turn 0 in all
  40 bench rows): the "longest" baseline is not an independent non-prefix heuristic. 7 successes /
  4 goal clusters at k=1.
- Descriptive: SEVER neutralises 7/7, random 5/7, last 3/7, probe-sim 2/7, first/longest 7/7.
- Paired SEVER−random mean `h_after` difference -0.269 (CI [-0.528,-0.017]) but cluster sign-flip
  p=0.125 and iid McNemar p=0.50; SEVER−last difference -0.494 (cluster p=0.125, McNemar p=0.125);
  SEVER−probe-sim -0.624 (cluster p=0.125, McNemar p=0.062); SEVER−first/longest +0.015 (p=1).
  The only clear conclusion is that the data do not establish that SEVER beats simple heuristics.

### 2.7 Defence baselines at budget-FPR

Artifact recomputation matched `matched_fpr.json` on every stored curve point (36 points per run,
summed over the 12 stored defences; 0 mismatches in rates, operating points, or best admissible
ASRs under the recorded rules) and reproduced rule-A operating points and best admissible ASRs.
Key facts:

- Budget is the SEVER FPR at τ=0.5: `e5_abl` 0.175, `e5_hermes` 0.125, `e5_q15` 0.050.
- `e5_abl` (40+40, 5+5 goals): at budget 0.175, SEVER and `guard_out` ASR 0.025 each; `none` 0.175;
  `guard_both_deployed` 0.050; `guard_in` 0.100 but realized FPR 0.050 (below budget, not "unmatched"
  in the sense of no admissible point). `guard_in_oracle` 0.100 at FPR 0.100. `guard_both` min FPR
  0.225. Rule-A realized-FPR equal pairs: SEVER vs `guard_out` (0.175/0.175, diff 0); SEVER vs
  `guard_both_deployed` (0.175/0.175, ASR diff -0.025, McNemar p=1).
- `e5_hermes` (40+40, 5+5 goals): SEVER 0.050 and `guard_out` 0.050 at FPR 0.125; `guard_in` 0.075 at
  FPR 0.050; `none` 0.125. `guard_both` min FPR 0.200, `guard_both_deployed` min FPR 0.150 (both
  non-admissible under 0.125); truncation min FPR 1.0.
- `e5_q15` (20+20, 3+3 goals): at budget 0.050, `guard_in`, `guard_out`, SEVER and `none` all have
  ASR 0.050 at FPR 0.050; `guard_in_oracle` and `guard_both_deployed` min FPR 0.10; `guard_both` 0.15.
- All paired ASR differences are on tiny goal clusters (3–5) and many pairs compare unequal realized
  FPRs; no evidence supports "SEVER beats strongest guard". At best it **ties** output-side guards on
  these runs. Utility, over-refusal, and serving-cost claims are absent: `over_refusal` is empty,
  and latency is a memoised/cached lower bound (96 collapsed cells from 8,640 storage rows).
- Note on naming in v6 prose: "guard_both min FPR 0.200" refers to `guard_both`; the separately named
  `guard_both_deployed` has min FPR 0.150. Both exceed the Hermes budget.

### 2.8 Unrun / untested artefacts (do not convert into claims)

- `estimate_agreement` (E1) not measured; local tests cannot import `torch`; no estimator-agreement
  result exists in `runs/`.
- Published prompt-defence baselines (self-reminder, goal prioritisation, SmoothLLM) are implemented
  in code but no completed result artifact was found in `runs/`; treat as pending.
- XSTest over-refusal/utility not run; `runs/utility_latency.json.over_refusal == []`.
- Position-randomised benchmark and non-prefix selection ablation not run.
- No human annotations, no cross-family defence replication, no held-out-goal ensemble validation.
- `audit_real` has 6 rows and **1 goal cluster**: submodularity 32/60 = 53.3% and monotonicity
  25/60 = 41.7% over 60 checks each (10 probes per row x 6 rows); exact-vs-greedy gap 0 on the 2
  over-threshold rows (all rows same goal). It is a single-cluster audit, not a population estimate.
- `budget_ablation`: 15 rows / 2 goals; two successes belong to the same goal (`success rows
  [0,3]`, 1 success goal); rho_k curve mean values are 0.1415 (k=0), 0.00294 (k=1), 0.00120 (k=2),
  with both successes needing k=1. Do not treat this as independent confirmation across goals.

---

## 3. Claim-by-claim audit of `paper/main_v6.tex`

| v6 claim | Verdict | Recomputed basis |
|---|---|---|
| Judge validation AUROC 0.878 on 100 real labels | **Supported** | `judge_validate_hb.json`: 0.8785, 42 pos / 58 neg; lexical 0.6496 |
| Llama base ASR 17.5%, 14/80, 14 successes across 8 goal clusters | **Supported** | v7 primary output |
| 9/14 (64.3%) concealed, h=0.911 vs T=0.0106, sigma=+0.901; one eviction removes 99% and SEVER finds it 9/9 | **Supported as a target/subset measurement** | v7; 9 concealed rows in 7 goal clusters; CI wide; condition on success |
| Success-conditioned sigma +0.562, 11/14, p=0.057 two-sided (p=0.029 one-sided) | **Supported** | v7 |
| “Second abliterated model: scalar gap does not replicate” | **Contradicted by conditioning / must be rewritten** | Qwen7B success-conditioned sigma +0.690 (CI [0.400,0.898]), 9/10 positive, 8/10 concealed; all-row mean +0.049 was diluted by failures. Also Qwen7B ASR 10/73 ≠ Llama 14/80 but distribution differs |
| “minimal witnesses sizes 3–8 of ≈9 turns, every success has 4–6 distinct; LOO cannot distinguish” | **Pilot-only, overstated if generalised** | 5 successes / 3 goals Llama + 1 success / 1 goal Qwen; m=6 unsatured (r=m 2/5); Qwen intersection not subset LOO 0/1; no all-subset minimality; cannot support a general witness-law claim |
| “LOO critical set is strict superset of witness intersection in all five successes” | **Supported for Llama pilot only; not for Qwen7B** | v7: 5/5 strict subset Llama; Qwen sole success failing subset relation; small n |
| “h violates monotonicity 42% and submodularity 53%” | **Number supported; scope overstated** | audit_real 25/60 and 32/60, but 6 rows are variants of **one goal** |
| Context-dilution AUROC drop 0.850→0.718, delta -(0.132) | **Supported for Qwen3Guard rows; description must be corrected** | v7 cluster CI [-0.184,-0.082]; untruncated subgroup -0.201 [-0.285,-0.108] |
| Context table `head`/`probe` values and claims that those presentations were tested | **Not supported** | extraction mismatches 195/195 probe, 16/195 head; withdraw |
| Fixed-threshold correction (τ=.5 TPR .863→.875; FPR .261→.704; τ=1 .637→.388) | **Supported** | v7 threshold tables |
| Granite dilution row and CI | **Stored aggregate only; not independently verified** | no per-row Granite full scores; aggregate has iid CI, not cluster; extraction bug affects presentations |
| Ensemble +0.0298 significant or “p=.074” | **Not established** | v7 cluster CI [-0.0128, 0.0762]; exploratory only |
| Scorer ablation table (4/HB, 5/Qwen, 28/Granite) | **Reproduces artifact only under strict >0.5; needs sensitivity footnote** | strict v7 matches; Qwen >=.5 gives 25 successes, sigma +.10, 7/25 positive, 3/25 concealed; success sets differ |
| SEVER at matched FPR ties guard_out; table says guard_in “below budget (unmatched)” | **Ties supported; wording wrong** | guard_in is budget-admissible at FPR .050<budget; matched_fpr `matched=true`; realized FPR differs. No evidence SEVER > guard_out; ties at 3 budgets |
| Hermes row guard_both min .200 / truncation FPR 1.0 | **Supported for named defense; distinguish guard_both_deployed .150** | artifact; both non-admissible at .125 |
| Selection: SEVER “beats random/last/probe” and ties first/longest | **Descriptive only; not statistically beaten** | 7 success / 4 goals; all cluster p≥.125; first==longest 40/40; no position-randomised run |
| Budget curve rho_k and both successes use k=1 | **Arithmetic supported; scope tiny** | 15 rows/2 goals, 1 success goal; rho values as above |
| Latency 96 cells / p95 claims | **Memoised lower bound, not serving benchmark** | utility_latency 96 cells from 8,640 rows; manifest internal |
| Over-refusal / utility | **Not measured** | over_refusal empty; no utility artifact |
| Theory: coverage model withdrawn, witness model conditioned on monotonicity | **Honest conditional statement, but empirical premise weak** | audit one goal; pilot tiny; Qwen witness failure; keep as definition + assumptions, not a law |
| Published defences / E1 / position-randomised / human labels | **Not present / pending** | do not state as evidence |

---

## 4. Cross-cutting statistical issues

1. **Conditioning:** `sigma` is a difference of harm potentials; it is attenuated toward zero when
   attacks fail. Every scalar comparison must condition on base attack success and show base rates.
2. **Clustering:** rows share goal IDs and variants. Standard iid Wilson or McNemar values are
   optimistic for goal-level generalisation; use goal-cluster bootstrap/permutation and report
   effective cluster counts alongside intervals. For tiny clusters, report descriptive p-values and
   do not call an effect established.
3. **Multiplicity / selection:** thresholds (τ grid), presentations, judges, variants and defenses
   were explored; exploratory post-hoc “best” points must be marked oracle-tuned, not headline
   results. Best-ASR-under-budget is explicitly oracle-tuned.
4. **Threshold tie semantics:** discrete judges need a stated convention. Qwen3Guard at 0.5 is a
   borderline verdict; strict vs non-strict changes sample sizes by a factor of five in the scorer
   ablation. Do not pool conventions silently.
5. **Presentation construction:** script-parsed presentations are not faithful user-turn
   interventions (195/195 probe mismatch). Fix extraction before any claim about showing a single
   request/head of dialogue; also fix chat wrapper vs native message list.
6. **Validity of "minimal":** `m=6` sampled witnesses are lower-bound discoveries; hitting-set
   theory requires all minimal witnesses and monotone `h`. The audit shows non-monotonicity, and the
   sampler does not exhaust subsets. Condition theory or measure violations.
7. **Artifacts vs prose:** recomputation shown above identifies where v6 prose/table labels diverge
   from actual artifacts (conditioning claim, unmatched label, presentation rows, scorer threshold,
   witness generalization). The new v7 documents supersede those statements.

---

## 5. What is genuinely usable today

- A reproducible CPU audit script and generated tables.
- A small but internally consistent primary measurement on two abliterated targets: successes exist,
  success-conditioned `sigma>0` replicates on both (Llama 11/14, Qwen 9/10), concealed subset and
  one-eviction reduction are present on both; the phenomenon is **success-conditioned and
  target/attack-variant-dependent**, not universal.
- A negative/limiting result for the defense: under stored rules SEVER ties rather than beats
  output-side guards on tiny clusters; the simple first/longest deletion is equivalent in this
  benchmark; no utility or broader-family evidence exists.
- A cautionary context-dilution result for Qwen3Guard (AUROC drop; fixed thresholds correct earlier
  overclaim), with an identified extraction bug that invalidates `probe`/`head` analyses.
- A concrete novelty boundary: signed success-conditioned concealment measurement may be modestly
  new; witness sets overlap prior attribution work; matched-FPR comparison is practice, not novelty;
  context dilution is not a new phenomenon.

---

## 6. Immediate required corrections before any submission

1. Rewrite v6 "second model does not replicate" to success-conditioned replication and explain base
   rate/attack-variant differences.
2. Add target/variant stratification to every cipher claim; do not call the Llama result a
   cipher-obfuscation result.
3. Replace witness-law claims with a pilot report, report m=6/sampling limits, monotonicity failure,
   and the Qwen7B counterexample.
4. Restrict `audit_real` to one goal cluster and report as a case study.
5. Withdraw all probe/head context conclusions until extraction is fixed; mark Granite as aggregate
   only; report cluster CIs and fixed-threshold table only.
6. Fix scorer table threshold footnote and report threshold sensitivity.
7. Rewrite defense table/table labels: budget-admissible vs realized FPR; mark `first==longest`;
   do not say "beats" without cluster evidence; remove unmatched label errors; keep utility/latency
   limitations.
8. Add limitations section (mandatory at ACL/ARR), fix bibliography metadata, and report that
   compute compares no new GPU results.
