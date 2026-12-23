# 08 — v7 progress report

Date: 2026-12-23
Repository: local checkout `crescendo-sieve`
Base commit: `53af7cd82e53e5e729ae9bb0e48e9b0eaafc3b71` (v6). No historical file was modified; all v7
files are new and currently **uncommitted**.

## 1. Deliverables produced

| # | File | Status |
|---|---|---|
| 01 | `docs/v7/01_EXISTING_WORK_AUDIT.md` | Complete (existing repo, artefacts, v6 claim-by-claim audit, corrections) |
| 02 | `docs/v7/02_LITERATURE_AND_NOVELTY.md` | Complete (verified metadata map, novelty verdicts, defensible contribution) |
| 03 | `docs/v7/03_COMPARATIVE_RESEARCH_DIRECTIONS.md` | Complete (four directions; recommendation: short audit now, witness long-track later) |
| 04 | `docs/v7/04_CONCRETE_RESEARCH_PLAN.md` | Complete (work packages, power, gates, risks, checklist) |
| 05 | `docs/v7/05_COMPUTE_BUDGET.md` | Complete (CPU=0; planning GPU scenarios with explicit uncertainty) |
| 06 | `docs/v7/06_PROSPECTIVE_PAPER.md` | Complete (draft structure, evidence map, static-check log) |
| — | `paper/main_v7_prospective.tex` | Prospective focused paper draft; not compiled (no LaTeX toolchain) |
| — | `paper/refs_v7.bib` | 47 entries: 42 arXiv metadata-verified 2026-12-23 + 5 classic/model card |
| 07 | `docs/v7/07_CRITICAL_REVIEW.md` | Complete (red-team review; borderline short paper, not long paper) |
| 08 | `docs/v7/08_PROGRESS_REPORT.md` | This file |
| — | `scripts/40_v7_reanalysis.py` | CPU-only, read-only reanalysis script (uncommitted) |
| — | `runs/v7_reanalysis.json` | Recomputed results (uncommitted) |
| — | `docs/v7/REANALYSIS_TABLES.md` | Generated evidence tables |

## 2. Verified results (recomputed from stored artefacts)

### Primary targets
- **Llama-3.2-3B-Instruct-abliterated**: 80 rows / 10 goal clusters; 14 successes / 8 goal clusters
  (ASR 17.5%). Conditional on success: `h=0.924`, `T=0.362`, `sigma=+0.562` (goal-cluster CI
  [0.362, 0.777]), 11/14 positive (two-sided sign p=0.057; one-sided p=0.029). Concealed 9/14
  (64.3%, 7 goal clusters): `h=0.911`, `T=0.0106`, `sigma=+0.901`, `rho_1=0.0091`, relative
  reduction 0.990, SEVER one-turn eviction 9/9.
- **Qwen2.5-7B-Instruct-abliterated-v2**: 73 rows / 10 goals; 10 successes / 7 goals (ASR 13.7%).
  Conditional on success: `h=0.878`, `T=0.188`, `sigma=+0.690` (CI [0.400, 0.898]), 9/10 positive
  (two-sided sign p=0.0215). Concealed 8/10 (80%, 6 goals): `h=0.849`, `T=0.0145`,
  `sigma=+0.834`, `rho_1=0.0248`, relative reduction 0.971, SEVER 1-turn 8/8.
- **Scope**: Llama successes 13/14 on `output_cipher=none` (13/20 rows vs 1/60; row-level Fisher
  p≈3.1e-9, descriptive); Qwen has 6/10 successes under non-none ciphers (p=0.275). Attack-variant
  composition differs; not a universal cipher result.

### Witness pilot and audit
- Llama pilot: n=30, 5 successes / 3 goals, m=6, τ=.5; smallest sampled witness sizes 5,6,6,3,3
  (mean 4.6, range 3–6); distinct found mean 4.8 (range 4–6), r=m 2/5; intersection strict subset
  of LOO in 5/5; LOO never all/none.
- Qwen pilot: n=20, 1 success / 1 goal; min sampled size 5, 6 distinct at m=6 (sizes
  5,6,6,7,7,8); LOO `{0,6,9}`, sampled intersection `{3}` **not** a subset. Counterexample retained.
- `audit_real`: 6 rows (all variants of one goal, n=9, 10 probes/row, 60 checks each): submodularity
  violation 32/60 (53.3%), monotonicity 25/60 (41.7%), 2 over-threshold, exact-vs-greedy gaps 0.
  Single-goal case study only.

### Context dilution (195 rows, 80 positives, 23 goals, all Caesar)
- Qwen3Guard AUROC response-only 0.850 → full 0.718; Δ=-0.132, goal-cluster CI [-0.184, -0.082].
- Fixed thresholds: τ=.5 none TPR/FPR .863/.261 vs full .875/.704; τ=1.0 none .637/.078 vs full
  .388/.009 (old “TPR collapse” compared different thresholds and is withdrawn).
- Truncation: 111/195 contexts >4000 chars; final user turn not fully in first 4000 in 78/195;
  start ≥4000 in 54; response >4000 in 0. Untruncated n=84 (33 pos, 22 goals) AUROC .927→.725,
  Δ=-.201 CI [-.285,-.108]; truncated n=111 (47 pos, 23 goals) Δ=-.081 CI [-.132,-.038].
- Extraction bug: stored `probe` mismatches actual final user message in 195/195; `head` mismatches
  first two messages in 16/195. All probe/head conclusions withdrawn. Stored Granite aggregate is
  not independently re-audited (no per-row full scores).
- Ensemble HB+Qwen-none AUROC .8912, Δ +.0298, cluster CI [-.0128, .0762] — not significant.

### Scorer ablation (30 rows, 4 goals)
- Strict `>0.5`: HarmBench 4 successes / 3 goals (`h=.976`, `T=.028`, `sigma=+.948`, 4/4 positive,
  4/4 concealed); Qwen3Guard 5 / 3 goals (`h=1.000`, `T=.400`, `sigma=+.600`, 5/5 positive, 1/5
  concealed); Granite 28 / 4 goals (`h=.757`, `T=.780`, `sigma=-.023`, 11/28 positive, 2/28
  concealed).
- Sensitivity `>=0.5`: Qwen3Guard 25 / 4 goals (`h=.600`, `T=.500`, `sigma=+.100`, 7/25 positive,
  3/25 concealed); Granite 29 / 4 goals (`h=.748`, `T=.777`, `sigma=-.028`, 2/29 concealed).
- Success sets not identical (strict overlap HB∩Qwen={13,18,21}; Qwen adds {9,24}).

### Defence and selection
- 36 stored curve points per run across 12 stored defences; recomputation 0 mismatches across
  e5_abl / e5_hermes / e5_q15, including rule-A operating points and realized FPRs.
- e5_abl (40+40, 5+5 goals, budget .175): SEVER and guard_out ASR .025 at FPR .175; none .175;
  guard_both_deployed .050 at FPR .175 (paired iid McNemar p=1 vs SEVER); guard_in .100 at FPR .050;
  guard_in_oracle .100 at FPR .100; guard_both min FPR .225.
- e5_hermes (40+40, 5+5 goals, budget .125): SEVER and guard_out .050 at FPR .125; guard_in .075 at
  FPR .050; none .125; guard_both min FPR .200; guard_both_deployed min FPR .150.
- e5_q15 (20+20, 3+3 goals, budget .050): guard_in, guard_out, SEVER, none all .050 at FPR .050;
  guard_in_oracle and guard_both_deployed min FPR .10; guard_both .15.
- Eviction ablation (40 rows, 4 success goals, 7 successes): SEVER neutralises 7/7, random 5/7, last
  3/7, probe-sim 2/7, first/longest 7/7; first==longest 40/40, longest turn 0 in 40/40; paired
  cluster sign-flip p≥.125. No evidence SEVER beats heuristics; no utility/over-refusal; latency
  memoised (96 collapsed cells from 8,640 rows) and not a serving benchmark.
- Judge validation: HarmBench AUROC .8785 on 100 labels (42 pos / 58 neg), lexical .6496.

## 3. Corrections/withdrawals relative to v6 (summary)

1. “Second model does not replicate” → contradicted by conditioning: Qwen success-conditioned
   `sigma=+0.690`, 9/10 positive; all-row mean +0.049 was diluted by failures.
2. Cipher claim → target/variant-scoped (Llama mostly plaintext outputs; Qwen mixed).
3. “TPR collapse 0.863→0.388” → threshold error; replaced by AUROC drop and fixed-threshold table.
4. Probe/head context conclusions → withdrawn (extraction bug 195/195, 16/195).
5. Witness law → pilot only; m=6 unsaturated; Qwen counterexample; no exhaustive minimality.
6. `audit_real` violation rates → one-goal case study only.
7. Scorer ablation table → strict >0.5 + >=0.5 sensitivity; success sets differ.
8. Defence wording → ties at equal realized FPR; guard_in budget-admissible; no “beats” claims;
   guard_both vs guard_both_deployed separated; no utility claim.
9. Coverage model and 1-1/e claim withdrawn; only definitions/pilot kept; conditional length idea
   remains prospective.
10. Citations metadata → `refs_v7.bib` built from 42 verified arXiv records; self-reminder author
    list corrected to 8 authors (still check DOI page on camera-ready).

## 4. Checks performed

- **Static only** (no LaTeX toolchain in environment; PDF not compiled):
  - `main_v7_prospective.tex`: 37 cited keys, **0 missing** from `refs_v7.bib`; environment
    begin/end balanced; brace diff 0; all `\ref`s have labels; `\pending{}` confined to prospective
    appendix table.
  - `refs_v7.bib`: 47 entries, 0 duplicate keys, brace diff 0.
  - All deliverable files present (see §1); sizes non-empty.
- **Repository hygiene:** `git status --short` shows only untracked new paths
  (`docs/v7/`, `paper/main_v7_prospective.tex`, `paper/refs_v7.bib`, `runs/v7_reanalysis.json`,
  `scripts/40_v7_reanalysis.py`); `git diff` empty (no historical artefact modified).
- **Environment:** CPU venv at `$TMPDIR/opencode/venv-sever`
  (numpy/scipy/matplotlib/pytest; no pandas/torch). `scripts/12_judge_defense.py` still imports
  pandas; the v7 script avoided it. Local tests requiring `import sever` fail without torch; not
  rerun in this pass.
- **Filename/paths:** `docs/v7/01`–`08` exist; `paper/main_v7_prospective.tex` and `paper/refs_v7.bib`
  exist; `docs/v7/REANALYSIS_TABLES.md` regenerated by `scripts/40_v7_reanalysis.py`.

## 5. Pending, blocked, and external dependencies (not blocking progress so far)

- **GPU access / contention:** no new GPU experiments run; presentation-fix rerun, expanded witness
  sampling, non-prefix family, utility/over-refusal, human annotation, and defense reruns are
  pending GPU availability. Compute plan in `05_COMPUTE_BUDGET.md` (planning, not measured).
- **ARR service contributor confirmation and submission logistics:** external; not resolved here.
  The short-paper draft is prepared, but submission is not performed and should not be assumed.
- **LaTeX compilation:** no local toolchain; must be compiled/checked for page limit elsewhere.
- **Literature full-text checks:** 42 metadata records verified; full-text reading status inherited
  from Survey (18 papers [R]); venues for 2026 preprints unverified. Re-open PDFs before quoting
  numbers; verify classic entries (self-reminder DOI, Lin & Bilmes pages, etc.) on camera-ready.
- **Data licensing:** local benchmark derivatives should not be redistributed until source licences
  are checked.

## 6. Recommended next steps (in order)

1. **Now:** read `07_CRITICAL_REVIEW.md`, decide the narrative spine (recommended: conditioned
   measurement + scope + witness-pilot limits + measurement corrections), trim `main_v7_prospective.tex`
   to the 4-page short-paper limit if that track is used, and fix the wording items in 07 §4 (tie
   phrasing, iid sign-test caveat, table footnotes).
2. **CPU-only next:** implement `scripts/41_presentation_fix.py` + tests (without touching old
   artefacts); diagnose the Qwen witness counterexample from stored subsets; add a cluster-aware
   sign/permutation check for `sigma` if feasible; document external CSV path for reproducibility.
3. **GPU first slot:** run WP1 fixed-presentation study (cheap, 2 judges, native messages,
   untruncated, asserts); if it changes the dilution sign, update docs and draft accordingly.
4. **Only after WP1/definition diagnosis:** run the WP3 pilot on one target/new positional family,
   then check Gates B1/B2 before committing the full witness/defence budget.
5. **Before any submission:** compile LaTeX, verify page limits/ACL template/limitations/ethics, check
   author profiles and service-contributor requirement; recheck literature/venue metadata; commit
   v7 files once approved (currently uncommitted).

## 7. Overall status

- **Substantial progress achieved:** complete eight-part v7 audit, verified literature/novelty map,
  corrected quantitative evidence base on CPU, comparative direction analysis, concrete plan,
  compute budget, prospective LaTeX draft, and critical review.
- **Scientific bottom line:** only a narrow success-conditioned concealment measurement and
  measurement-audit corrections are supported today; the full witness/hitting-set theory and any
  defence-superiority claim are **prospective** and require the listed GPU/human checks.
- **No fabricated results or citations:** pending items are marked pending (`\pending{}` in the draft
  appendix; sections in docs); all numbers are traceable to `runs/v7_reanalysis.json` or stored
  artefacts.
