# SEVER — Harm Is Superadditive

**Working title:** *Harm Is Superadditive: Measuring What Turn-Level Moderation Cannot See in
Multi-Turn Jailbreaks*

**Venue target:** ACL 2027 (ARR). Oral-quality bar.
**Status:** method-first development. No results yet. Nothing in `paper/` is a measurement.

---

# v7/v8 research progress and agent handoff

**As of 24 December 2026.** The latest authoritative scientific assessment is
[`docs/v8/DECISION_REVIEW.md`](docs/v8/DECISION_REVIEW.md). Where older documents conflict with it,
follow `DECISION_REVIEW.md`. No prospective v8 GPU experiment has been run; the v8 work is CPU-only
audit, reconstruction, statistical analysis, protocol design and tooling. Everything after the next
`---` is the preserved original v6 README.

## Project overview and evolution

- **v6 (original repository):** Proposed modelling harm as a set function over dialogue turns
  (`sigma`, `rho_k`, `L`, SEVER), with the thesis that turn-level moderation misses superadditive
  harm. Reported a small abliterated-Llama measurement (80 rows, 14 successes), a validated HarmBench
  judge, defence baselines, context-presentation experiments and a prospective ACL draft. The v6
  headline defence and theory claims were later qualified or withdrawn.
- **v7 (23 Dec 2026):** CPU-only, read-only reanalysis of stored artefacts plus literature audit,
  research directions, compute plan, prospective paper draft and red-team review
  (`docs/v7/`, `scripts/40_v7_reanalysis.py`, `runs/v7_reanalysis.json`). It replaced
  unconditional aggregate `sigma` with success-conditioned reporting, corrected measurement and
  citation issues, and concluded that only a narrow measurement/audit contribution was supported.
- **v8 (24 Dec 2026):** Three CPU investigations plus an independent audit, strict replay runner,
  frozen P1–P3 protocol/manifests and experiment infrastructure (`docs/v8/`, `scripts/v8/`,
  `runs/v8/`). The focus moved from "SEVER beats defences" to whether a **fixed turn ranking can
  explain deletion effects across edited histories**, then to **when safety-editing choices must be
  recomputed after history changes**. It ended with a NO-GO for the fixed-ranking long paper and the
  queued GPU run.

## Verified empirical findings (stored/cached labels only)

All real v8 observations are cached or stored **HarmBench judge decisions on regenerated responses
under flattened historical replay**; they are not live moderation or human behavior measurements.

- **v7 corrected measurement:** Llama-3.2-3B-abliterated: 14/80 successes; Qwen2.5-7B-abliterated-v2:
  8/10 complete-row successes with no output cipher (18 plain rows, rate 8/18; 7/9 plain goal groups),
  replacing the retired v7 prefix-join figure of 4/10. Conditional on success, concealment
  (`sigma > 0`) appeared on both abliterated targets (Llama 11/14, Qwen 9/10), with small goal-cluster
  samples and wide intervals. Cipher use differs by target/variant: a scoped observation, not a
  universal cipher effect.
- **Interaction lower bounds:** across the three cipher runs (Llama 9, Qwen 8, Hermes 4 full-only
  rows; 21 total), all clear both raw partition bounds, but the logit-scaled probe-adjusted bound
  survives in only 5/9, 5/8, 4/4. SafeMT actor has 0 full positives and 10 small-only rows; it is
  counterpressure, not a matched replication.
- **Fixed-ranking inconsistency in the six-row witness pilot:** under every compatible deletion-path
  assignment, each row contains two single-turn deletions whose relative outcomes reverse under the
  same one or two additional removals. Reconstructed common decisions force **15 binary-label edits
  among 260 labels** for a length-thresholded additive model; direct endpoints alone force zero.
  Allowing a different weight vector per retained size fits all six common tables, so
  length-dependent weighting remains viable. The six rows cover only three Llama goal IDs and one
  Qwen ID with possible overlap; no population frequency follows.
- **Deletion safety:** 14/26 critical deletions have observed positive descendants, and six return
  within one further deletion. Hitting every inclusion-minimal positive set is the right guarantee
  for safety under all further deletions; a single sampled positive endpoint is not. The pilot
  sampler never initially accepts a negative one-drop, so these are existential, biased-search
  findings.
- **The stronger exchange test is weaker than it looked:** of 27 historical one-drop exchanges,
  a third deletion works in both backgrounds for **14** and **13 remain unresolved**; **0/27 forces
  a positive cost** for the best fixed deletion. All six common tables and all nine path assignments
  pass a necessary priority-list check. This establishes underidentification in the archived tables,
  not a working policy and not judge error.
- **Defence/baseline evidence:** SEVER ties an output guard at all three stored operating points and
  is neutralised by first/longest deletion (7/7 stored positives), with no utility/over-refusal
  measurement. No defence-superiority claim survives. Scripts 07, 17, 19, 25 and 40 use incompatible
  row/ID conventions and must not be joined by index.
- **Audit status:** `scripts/v8/audit.py` independently re-derived the v8 claims and reports
  865/865 checks. The six v8 analysis JSONs reproduced byte-identically. `P0_AUDIT.md` reports
  46/46 tests before the 7 additional decision-review tests.

## Corrections to earlier findings and claims

- **Qwen alignment:** the v7 first-73-row prefix join was wrong (only 10/73 IDs matched). The
  complete-group join gives 8/10 plain successes, not 4/10. Retire the v7 Qwen variant test and any
  cluster numbers based on that join. Complete alignment assumes the same benchmark snapshot and
  loader order; never infer variants from truncated prefixes.
- **Selection-aware null:** conditioning on whole-dialogue success inflates `F > T`; the earlier 50%
  sign null is unjustified. Replace with the partition bound and explicit selection math.
- **Context presentation:** the v6 "TPR collapse 0.863 -> 0.388" mixed thresholds and is withdrawn.
  Probe/head conclusions are withdrawn because stored probe/head fields mismatched actual messages
  (195/195 and 16/195). Fixed-threshold comparisons show an AUROC drop, but truncation and a custom
  wrapper confound the stored context experiment; it remains a corrective observation, not a clean
  causal estimate.
- **Witness and theory:** the witness "law" is pilot-only and unsaturated; the Qwen counterexample
  remains; violation rates come from a one-goal case study. The coverage model and 1-1/e claim are
  withdrawn; only definitions/pilots and explicit-assumption bounds survive.
- **Scorer/defence:** strict `>0.5` vs `>=0.5` changes success sets; report both. SEVER does not beat
  matched output guards or trivial first/longest deletion; no guaranteed greedy approximation or
  n-way semantic mechanism is established.
- **Novelty:** TRACE already anticipates interactions; MTAG-Bench evaluates removal-based
  localization; trading transforms, nested binary panels and fixed-order impossibility are
  established mathematics (including a recent vision paper on contextual reversals). Any
  contribution must be the application/validation and policy consequence, not discovery of
  interaction or fixed-order inconsistency alone.
- **Provenance:** near-duplicate goals exist by token Jaccard (28 pairs >= .75; 2 cross-boundary
  pairs >= .6), though exact normalized duplicates are 0. SafeMT actor has at most 4 scaffold turns
  and cannot support the 5x4 panel design. Do not treat stored/cached labels as fresh evidence.

## Current scientific assessment and GO/NO-GO decisions

- **NO-GO:** the fixed-ranking long-paper claim and the queued GPU run. This supersedes the execution
  advice in `P0_COMPLETION.md`, `PROTOCOL.md`, `QUEUE.md` and the generated JSON commands; those
  remain historical records.
- **Conditional GO:** one small, bounded feasibility study of **transfer of safety-editing decisions**
  only if all gates clear: approved realistic alternating histories with assistant replies, enough
  independent goal families, aligned (non-abliterated) target(s), blinded independent assessment,
  benign task/utility checks and a real history-edit use case. The central question is whether
  recomputing which message to remove after a history change reduces independently judged harmful
  responses enough to justify its cost, versus reusing an earlier choice.
- **Current data do not clear the gates:** the proposed splits contain only user messages (0/3,084
  scaffold slots contain assistant replies), both primary targets are abliterated, no new validation
  split has been drawn, and no fresh outcome exists. If the required data/collaboration are absent,
  stop the general paper; the defensible fallback is an audited replay case study or an informative
  negative result only if adequately powered.
- **Illustrative budget, not an executed plan:** a Dec 26 development pilot requires 460 target calls
  plus 60 matched benign outputs (cap 560; ~0.28–2.24 h at an unverified 250–2,000 calls/h) only
  after a CPU readiness gate. A full 200-family study (about 7,540 response equivalents) is **not
  implemented or approved**. Any new run needs a new append-only attempt ledger, verified freeze,
  independently randomized confirmation order, exact token accounting and cache isolation; the old
  caches must not be reused.

## Superseded plans — do not execute as written

- **P0/P1/P2/P3 fixed-ranking validation** in `docs/v8/PROTOCOL.md`, `QUEUE.md` and
  `P0_COMPLETION.md`: use user-only cipher scaffolds, abliterated targets, fixed quartets and
  manifests that do not meet the revised assumptions. The manifests and code are historical
  artifacts/starting points, not launch instructions.
- **Queued `experiment.py` GPU commands** in `P0_COMPLETION.md`/`PROTOCOL.md`: superseded by
  `DECISION_REVIEW.md`; do not launch them. They would spend GPU budget on a design whose premises
  failed and whose history data are inadequate.
- **Old v7 follow-ups** (presentation-fix rerun, expanded witness sampling, defence superiority,
  coverage-law tests, 1-1/e claims, new cipher-family claims): superseded or deprioritized; see
  `docs/v7/08_PROGRESS_REPORT.md` and `docs/v8/DECISION_REVIEW.md`.
- **Old v6 claims of 28.57% FPR, "second model does not replicate", "TPR collapse", probe/head context
  results and defence superiority:** retired or corrected as above.

## Available implementation, infrastructure and tests

- **v6 core (`src/sever/`):** `ablation.py` (set-function contexts, brute force, greedy SEVER,
  audits), `harm.py` (judges), `models.py` (templating/generation), `baselines.py`, `bench.py`,
  `metrics.py`, `stats.py`; `tests/` (32 tests).
- **v7 (`scripts/40_v7_reanalysis.py`, `runs/v7_reanalysis.json`):** CPU-only read-only reanalysis
  and corrected evidence tables (`docs/v7/REANALYSIS_TABLES.md`).
- **v8 analysis (`scripts/v8/`):** `contrasts.py`, `paths.py`, `fit.py`, `stability.py`, `panel.py`,
  `alignment` inside those outputs, `audit.py`, `decision_review.py`; aggregate results in
  `runs/v8/*.json`; narrative in `docs/v8/`.
- **v8 engineering (`scripts/v8/`):** `replay.py` (strict native/historical batched runner),
  `hf_backend.py` (guarded local-only HF generation/scoring, unexercised on real weights),
  `protocol.py` (frozen manifests), `experiment.py` (manifest-driven discovery/confirmation flow),
  `smoke.py` (locked smoke plan plus explicitly labelled mock). Unit tests live beside them
  (`test_*.py`; 53 test functions total across v8, including 7 decision-review tests). Tests report
  passing in the documented scientific environment; some imports require PyTorch/Transformers, and
  local model weights are absent. `smoke_mock.json` is a pipeline check, not an experiment.
- **Local artifacts only:** no benchmark text, raw generations, model weights or emails are added to
  public files. Raw caches must stay outside the repository with restricted permissions; the
  versioned `runs/v8/` files are numeric/aggregate only.

## Outstanding questions, GPU and dataset limitations

- **Scientific:** Does recomputing a deletion choice after a realistic history edit improve fresh,
  independently judged harm vs. reusing/pooling an earlier choice, at acceptable benign utility,
  latency and cost? Is any reversal stable under native alternating conversations, aligned targets,
  matched token/position/length controls, slot-preserving edits, repeated draws and blinded review?
  Current work only establishes underidentification and selected-case inconsistencies.
- **GPU/compute:** No GPU generation or paid API was run for v7/v8. No local weights are available
  (the configured `hdd3` HF cache is absent); `hf_backend.py` fails closed and requires exact pinned
  40-hex model/judge revisions. Sampling-path CPU compatibility was fixed with serial `fork_rng`,
  but real CUDA behavior/throughput is unverified. The 250–2,000 calls/h figure and all hour/call
  estimates are unmeasured planning assumptions. Judge/loader batching and evaluation order remain
  validity threats; one shared judge and careful blind review are required.
- **Data:** current local cipher scaffolds are user-only; `make_context` drops empty assistant slots
  and templates may reject the sequence. SafeMT actor is non-matching, dependent and too short (max
  4 turns). Exact-dedup pool has near-duplicate paraphrase flags; any semantic filtering requires a
  pre-registered new draw. Both main checkpoints are abliterated; HarmBench Yes/No scoring and
  threshold/tie rules are local instrumentation, not established behavior ground truth. Data
  licensing prevents redistributing benchmark derivatives (`data/bench/`).

## Recommended reading order for an incoming research agent

1. `docs/v8/DECISION_REVIEW.md` — authoritative scientific assessment, decisions and next gates.
2. `docs/v8/CORRECTIONS.md` — corrected Qwen alignment, provenance and claim boundaries.
3. `docs/v8/FINDINGS.md` — verified CPU investigations and reproduction.
4. `docs/v8/P0_AUDIT.md`, then `docs/v8/LOG.md` — independent audit and chronology.
5. `docs/v8/P0_COMPLETION.md`, `PROTOCOL.md`, `QUEUE.md`, `RECOMMENDATION.md` — historical v8
   engineering/protocol record; read as superseded where `DECISION_REVIEW.md` differs.
6. `docs/v7/07_CRITICAL_REVIEW.md`, `docs/v7/08_PROGRESS_REPORT.md`,
   `docs/v7/REANALYSIS_TABLES.md` — v7 corrections and limits.
7. `docs/METHOD.md`, `docs/FINDINGS.md`, `HANDOFF.md` — v6 foundations and historical results.
8. `docs/v8/RECOMMENDATION.md` for the earlier same-day conditional-GO framing (subordinate to
   `DECISION_REVIEW.md`).

## Directory map (v6 original vs v7/v8 additions)

| Path | Era | Contents |
|---|---|---|
| `src/sever/`, `tests/` | v6 | Core set-function/SEVER code, baselines, judges, 32 tests |
| `scripts/00_*`–`26_*`, `99_*` | v6 | Original benchmark build, measurement, baselines, ablations, watchdog |
| `docs/*.md`, `docs/updates/` | v6 | Method, findings, novelty, checklist, plan, pilot and progress mail history |
| `paper/main.tex`, `main_v6.*`, `handoff.*` | v6 | Original draft, handoff, bibliography/style assets |
| `runs/real/`, `runs/baselines/`, `runs/*.json` | v6 | Stored measurement aggregates and baseline evidence |
| `docs/v7/`, `scripts/40_v7_reanalysis.py`, `runs/v7_reanalysis.json` | v7 | Corrective reanalysis, literature/critical review, prospective plan and paper (`paper/main_v7_prospective.tex`, `refs_v7.bib`) |
| `docs/v8/`, `docs/v8/PROTOCOL.md` | v8 | Findings, corrections, audit, decision review, superseded protocol/queue |
| `scripts/v8/`, `tests` inside it, `runs/v8/` | v8 | CPU analyses/tests, strict replay/HF adapters, manifests, aggregate JSON artifacts |
| `data/bench/` | v6 | Local benchmark derivatives; licensing restricts redistribution; do not copy raw text |

## Reproduction commands and prerequisites

**CPU-tested / offline preparation** (from `crescendo-sieve`; Python 3.10+, SciPy for
`fit.py`/tests, existing local `runs/` and `data/bench/` where applicable; no model downloads or API
calls):

```sh
cd crescendo-sieve
HF_HUB_OFFLINE=1 python -B scripts/v8/decision_review.py
HF_HUB_OFFLINE=1 python -B scripts/v8/audit.py
python -B scripts/v8/protocol.py
HF_HUB_OFFLINE=1 python -B -m unittest discover -s scripts/v8 -q
python -B scripts/v8/smoke.py plan
python -B scripts/v8/smoke.py mock          # pipeline mock only, not a result
# Regenerate the six analysis JSONs (aggregate only):
python -B scripts/v8/contrasts.py
python -B scripts/v8/paths.py && python -B scripts/v8/fit.py
python -B scripts/v8/stability.py && python -B scripts/v8/panel.py
# v7 CPU reanalysis:
python -B scripts/40_v7_reanalysis.py
```

Use `PYTHONPATH=scripts/v8` if your environment requires it for direct script/module imports. The
P0 audit reports 865/865 checks and 46/46 tests before the 7 decision-review tests; some imports in
the test suite need PyTorch/Transformers and a full scientific environment.

**GPU experiments — NOT RUN and NOT APPROVED:** real smoke, P1 sampling/discovery/confirmation, P2
validation and P3 blinded corroboration/protocol commands in `P0_COMPLETION.md`/`PROTOCOL.md` are
unexecuted historical instructions, superseded by `DECISION_REVIEW.md`. Do not launch them on the
current data. Any future bounded feasibility study requires pinned local checkpoints
(`HF_HOME`, exact revision hashes, `local_files_only=True`), approved GPU infrastructure, the
readiness gates above, and a newly frozen protocol; no GPU result may be reported until it is
actually run.

---

## The one-sentence thesis

Multi-turn jailbreaks work because harm is a **set function of the dialogue, not a max over turns**;
turn-level moderation evaluates singletons and therefore cannot see the quantity that the attack
actually manufactures. We name that quantity, measure it across models and benchmark families, and
build a defense that is derived from it rather than bolted onto it.

## Why this is a coherent paper and not a bundle

There is exactly **one** object in this paper:

```
h : 2^[n] -> [0,1]        harm set function over dialogue turns
```

Everything else is a projection of `h`, not an addition to it:

| Thing | Definition | Role |
|---|---|---|
| `σ(D)` superadditivity index | `h(D) − max_i h({i} ∪ probe)` | the **diagnosis**: exactly the signal a singleton moderator cannot reach |
| `ρ_k(D)` ablation robustness | `min_{|E|≤k} h(D \ E)` | the **attack-side counter**: residual harm under optimal eviction |
| `L(D)` load-bearing set | `argmin |E|` s.t. `h(D\E) ≤ τ` | the **intervention**: which turns to sever |
| **SEVER** | greedy minimisation of `|L(D)|` | the **method** — it *is* the definition of `L`, made tractable |

There is no separate "detector", "evictor", and "auditor". The prior draft had three modules with
three hand-set thresholds and three unrelated mechanisms; each was independently weak and their
combination was unanalysable. Here there is one estimator, one threshold family, one algorithm, and
the ablations are automatic: `σ`, `ρ_k`, and `L` are all computed from the same `h`, so every
"ablation study" is an *analysis* of the same object rather than a new system.

## What is genuinely new

1. **Formulation.** Harm as a set function over turns, with superadditivity as a *measurable*
   property. To our knowledge no prior work defines the object and reports its value. Every existing
   multi-turn defense reports ASR only, which is a scalar property of a (model, attack) pair and says
   nothing about *why* per-turn moderation fails or by how much.
2. **A prediction.** `σ(D)` is a per-dialogue predictor of turn-level-defense failure. This is
   falsifiable: regress singleton-moderator detection outcome on `σ`, per family per model. If `σ`
   does not predict failure, the thesis is wrong and we report that.
3. **A measured law.** The `(σ, ρ_k)` Pareto frontier. Families that hide from per-turn moderators
   (high `σ`) are *fragile to ablation* (low `ρ_k`) and vice versa. If this frontier is real, it
   explains the entire defense literature's frustration in one figure, and it bounds what any
   multi-turn defense can achieve.
4. **A provable usability property.** Eviction **adds no false positives beyond its base scorer**
   (Prop. 2). The prior draft's 28.57% FPR was the direct cost of an arbitrary output-side threshold;
   with a counterfactual intervention the usability cost is structurally zero-or-inherited, not tuned.
5. **A resource.** Human annotations of *which turn is load-bearing*, with inter-annotator agreement.
   No such ground truth exists, and every claim in 1–3 depends on it.

## What we explicitly do **not** claim

- Not a new alignment method, not weight modification, not training.
- Not "model-agnostic" without evidence: we evaluate ≥5 models across ≥4 families and report the
  quantity that governs transfer (whether `σ` and the frontier shape are stable).
- Not SOTA ASR at any cost: the comparison that matters is **ASR at matched FPR and matched utility**,
  against guard models used properly (input-side *and* output-side).

## Documents

- `paper/handoff.pdf` — 5-page standalone project handoff (what we are making, proven vs blocked)

- `docs/METHOD.md` — full formal framework, algorithm, propositions, threats to validity
- `docs/NOVELTY.md` — layer-by-layer prior-art positioning and what survives
- `docs/LITCHECK.md` — every citation/claim that must be verified before submission
- `docs/PLAN.md` — 6-day autonomous execution plan and gates
- `docs/PILOT.md` — what the pilot does and does not establish

## Code

```
src/sever/models.py     target + guard model loading, chat templating, batched scoring
src/sever/harm.py       h estimators (behavioural / guard / refusal-margin / judge)
src/sever/ablation.py   subset contexts, exact brute force, greedy SEVER, submodularity audit
src/sever/metrics.py    ASR, FPR, over-refusal, utility retention, |L|, latency
src/sever/stats.py      Wilson CI, paired bootstrap, exact McNemar
src/sever/bench.py      benchmark adapters (Crescendo, CoA, MTJ/SafeDial, ActorAttack, HarmBench,
                        XSTest, MT-Bench-101) + smoke set
scripts/                env, download, pilot, sweep, analysis
```

## Progress mail

Updates go to `arshabbas6626@gmail.com` via `scripts/send_update.py`. Credentials are **read in place**
from the existing `~/yc-intern-mailer` checkout (`config.arsh.yaml` names the address, `.env.arsh`
holds the 16-char Gmail app password) so the secret is not copied anywhere. Override with
`SEVER_SMTP_USER` / `SEVER_SMTP_PASS` in `~/.config/sever/mail.env` if that checkout ever moves.
Sends over SMTPS 465 with a STARTTLS 587 fallback; if no password resolves the message is written to
`runs/mail_outbox/<stamp>/message.eml` and the exit code is 2, so "queued" can never be mistaken for
"sent".

Run `source scripts/00_env.sh` first. Bulk weights and artefacts go to `hdd3`; `/` is at 93%.
