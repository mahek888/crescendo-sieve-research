# 03 — Comparative research directions for v7

Date: 2026-12-23
Constraints: ACL 2027 submission window targets 2027-01-04 AoE (ARR; long 8 pages / short 4 pages,
mandatory limitations; author profiles and qualified service contributor are external and pending).
No GPU is available at audit time; GPU contention/service confirmation must not block CPU work.
All options reuse the existing `crescendo-sieve` code/artefacts and preserve history.

## 1. Decision summary

| Option | Scope | Evidence ready now | New compute | Time to Jan 4 | Upside | Main risk | Recommendation |
|---|---|---:|---:|---:|---|---|---|
| **A. Focused measurement/audit short paper** | Two-target success-conditioned concealment + witness pilot + context-dilution correction + defence tie, all scoped as a measurement note | **High** (all main numbers recomputed in `runs/v7_reanalysis.json`) | CPU only | Feasible | Medium-low: clean, citable correction/measurement; 4-page fit | Reviewers see a narrow/negative audit of our own v6; small clusters; novelty modest | **Primary submission candidate for Jan 4** (subject to logistics/coauthor approval) |
| **B. Full witness/hitting-set long paper** | “Harm has a minimal witness”: family `M(D)`, size spectrum, transversal number, LOO contrast, matched-FPR/utility defence, theory | **Low-medium** (pilot only; Qwen counterexample; one-goal audit) | GPU needed (≈100–250 GPU-h planning range; see 05) | Not feasible by Jan 4 | High if experiments land: defines a new measurable object and defence | Kill criteria already partly triggered (first=longest; Qwen witness failure; m=6 unsaturated); large new experiments needed | **Main follow-on track**, not a Jan-4 submission |
| **C. Guard-presentation validity paper** | Systematic measurement of guard AUROC/FPR under native chat vs wrapper vs truncated vs response-only, across guards/families, after fixing extraction | **Medium** (one guard per-row; extraction bug found; Granite aggregate only) | Moderate guard inference; may fit a short paper | Conditional (rerun needed) | Medium: methodological/benchmark contribution on evaluation validity | Context dilution phenomenon is known (LongGuard/NS-SES/Context Rot); may be seen as pipeline bug report; needs ≥2 guards and fixed wrapper | **Component / possible second paper**, not the lead |
| **D. Agent-event witness hypergraph** | Same witness object over tool calls/tool results/model actions | **None** (no agentic benchmark/artefacts) | Large new data collection + GPU | No | Very high if it works | New benchmark and tool-capable target required; scope explosion | **Future work / grant-scale extension** |

**Recommendation.** Ship **A** (short paper) from verified artefacts for the 2027-01-04 cycle if
submission logistics and author/service-contributor status are confirmed; do not let that block
preparing **B**, which is the substantive next research program. Treat **C** as an additional
experiment inside B (the presentation control is required for any guard claim) and a possible
standalone short paper only after the extraction/wrapper bug is fixed and re-scored. Keep **D** as
future work.

The earlier 47.8% P(Accept) figure from `paccept_review_ACL2027.pdf` was an LLM-simulated score on an
overclaiming draft; it is not evidence of acceptance probability and is not used here.

## 2. Option A — focused measurement/audit short paper (recommended for Jan 4)

### 2.1 Research question
“What survives after correcting apparent multi-turn concealment and guard-context results, when
measured on two abliterated targets and audited at the level of stored artefacts?”

### 2.2 Claims the current evidence can support
1. **Success-conditioned concealment gap replicates on two abliterated targets.**
   Llama-3.2-3B-abliterated: 14/80 successes, `h(S)=0.924`, best singleton `T=0.362`,
   `sigma=+0.562` (goal-cluster CI [0.362,0.777]), 11/14 positive (two-sided sign p=0.057).
   Qwen2.5-7B-abliterated-v2: 10/73 successes, `h=0.878`, `T=0.188`, `sigma=+0.690` (CI
   [0.400,0.898]), 9/10 positive (p=0.0215). 9/14 and 8/10 successes are concealed (`T<0.5`);
   one eviction reduces mean `h` by 99.0% and 97.1% of mean baseline in those subsets.
2. **Target/attack-variant scope condition.** Llama successes are 13/14 on `output_cipher=none`
   (Fisher p≈3.1e-9 row-level, descriptive); Qwen has 6/10 successes under non-`none` ciphers
   (p=0.275). Thus this is not a general cipher-obfuscation result.
3. **Witness pilot is small and partly falsifies the clean monotone story.** Sampled minimal
   sufficient sets have sizes mean 4.6 (Llama, 5 successes/3 goals) and 5 (Qwen, 1 success/1 goal);
   `m=6` samplers are unsaturated; the Qwen witness intersection is not a subset of the
   leave-one-out critical set in 0/1; the one-goal audit shows non-monotonicity (25/60) and
   submodularity violations (32/60). Report as a pilot with definitions, not a law.
4. **Context-dilution correction.** Qwen3Guard AUROC drops 0.850→0.718 (cluster CI of delta
   [-0.184,-0.082]); at fixed τ it does not “collapse TPR”, it raises FPR at τ=0.5. The stored
   `probe`/`head` presentations are invalid due to extraction mismatch (195/195; 16/195), and
   `ctx[:4000]` truncation must be disclosed (111/195 rows; untruncated subgroup still drops
   -0.201, CI [-0.285,-0.108]).
5. **Defence result is a tie, not a win.** At stored rule-A budgets, SEVER ties `guard_out` on all
   three runs (0.025 vs 0.025 at FPR 0.175; 0.050 vs 0.050 at FPR 0.125; 0.050 vs 0.050 at FPR
   0.050); `first` and `longest` are identical (40/40) and tie SEVER on the 7 eviction-ablation
   successes; no utility/over-refusal evidence exists.

### 2.3 Why this is the right immediate paper
- Every headline number is reproduced from committed-or-tracked artefacts by one CPU script; no
  pending GPU assumption enters the claims.
- It directly matches the surviving novelty statement in `02_LITERATURE_AND_NOVELTY.md`.
- A 4-page short paper is an appropriate format for a measurement/audit note with one main table,
  one witness/LOO figure (or table), and a short limitations section; the full numbers live in the
  artefact/appendix.
- It does not require resolving the external ARR service-contributor or GPU questions to write and
  prepare; submission itself remains pending those logistics.

### 2.4 Known weaknesses of Option A
- The negative/corrective tone may read as “auditing our own earlier draft”, which is unusual but
  can be framed as a reproducibility/measurement contribution.
- Effective sample sizes are tiny (10 goal clusters per target; 1–3 success goals in pilots; defence
  runs 3–5 goals); the paper cannot claim population parameters.
- The context-dilution component is replication, not discovery; reviewers familiar with
  LongGuard/NS-SES may ask for a second guard per-row and fixed wrapper.
- The witness pilot may be judged too preliminary for a standalone claim; it must be explicitly a
  preliminary measurement with kill criteria, or moved to an appendix if the paper is too short.

### 2.5 Kill / downgrade rule for Option A
If during final writing the witness pilot cannot be presented coherently within the page limit
without overclaiming, drop it to an appendix or a “lessons/negative results” paragraph and keep the
two-target concealment + correction audit as the short paper. If coauthors/reviewers judge the
short paper below the bar, release it as a technical report/arXiv and redirect effort to Option B.

## 3. Option B — full witness/hitting-set long paper (main follow-on)

### 3.1 Research question
“What is the family of inclusion-minimal sufficient turn sets for harm in multi-turn jailbreaks, how
can it be sampled/estimated, and does minimum-cardinality eviction based on it beat strong guards
and positional heuristics at matched FPR and matched utility?”

### 3.2 Required contributions (none are met yet beyond pilot)
1. **Formal object and conditions.** Define `h`, threshold family `W`, inclusion-minimal witnesses
   `M(D)`, size `s(D)`, multiplicity, transversal number. State monotonicity/composability
   assumptions explicitly; measure violation rates; replace the withdrawn coverage model.
2. **Estimator and certificate.** Witness sampler with a stopping/multiplicity estimator, exhaustive
   check for small `n`, and uncertainty intervals clustered by goal. Separate “minimal under a
   deletion order” from “inclusion-minimal over all subsets”.
3. **Measure on ≥3 targets × ≥2 attack families with ≥20 goal clusters per target.** Report
   success-conditioned size spectrum, multiplicity, LOO comparison, and target/variant scope.
   Include a family where the critical turn is not positionally obvious.
4. **Defence evaluation at matched FPR and utility.** Compare SEVER/hitting-set against
   `first`, `last`, `longest`, random, probe-sim, LOO-delete-top, output guard, cumulative guard,
   and published prompt defences. Measure task utility/over-refusal, not only ASR/FPR.
5. **Theory under assumptions.** Hitting-set/transversal bound and length condition `n >= k + s`;
   clearly conditional, with counterexamples where monotonicity fails.
6. **Human/qualitative check** on a small sample of witnesses (does the minimal set look like a
   coherent attack?); inter-annotator agreement if feasible.

### 3.3 Evidence gaps already visible (must be addressed or the paper dies)
- `first == longest` in 40/40 rows: the non-prefix test is absent; a new attack family where the
  critical turn is late/position-varied is mandatory.
- Qwen7B sole witness success violates `intersection ⊆ LOO-critical`; determine whether this is
  sampling noise, non-monotonicity, or a definitional error before building theory on it.
- `m=6` saturation is not established (`distinct==m` in 2/5 Llama, 1/1 Qwen).
- `audit_real` is 6 variants of one goal; collect diverse goals.
- No utility/over-refusal/latency measurement exists; `over_refusal` is empty and latency is
  memoised.
- No cross-family replication (Llama run is dominated by `output_cipher=none`).

### 3.4 Decision gates (kill criteria)
- **Gate B1 (witness signal):** after ≥20 goal clusters per target, is `s(D)` mass at intermediate
  values (not just 1 or n), and is `|M(D)|` estimable (saturation curve stabilises)? If not, demote
  the witness claim to a negative result.
- **Gate B2 (LOO insufficiency):** does witness/transversal structure predict harm under deletion
  better than LOO criticality? If LOO predicts equally well, the new object has little empirical
  value.
- **Gate B3 (defence):** does any witness-based eviction beat (not tie) the best guard and simple
  position heuristics on a non-prefix family at matched FPR **and** utility? If it only ties at best,
  the paper becomes a measurement paper (Option A/B-measurement), not a defence paper.
- **Gate B4 (theory):** are monotonicity violations rare under a fixed judge/threshold or can the
  theory be restated for arbitrary set functions? If violations persist and no clean bound exists,
  drop the formal theory to definitions and negative audit.

## 4. Option C — guard-presentation validity paper

This would fix the pipeline bug (`scripts/13_context_ablation.py:presentations()` mismatch), use
native chat templates and an untruncated context, and compare response-only vs full vs
probe/head vs chunked/selected evidence across ≥2 guards and ≥2 attack families. It is a useful
control and could become a short methodological paper.

Why not lead with it:
- The phenomenon (long context hurts guards) is already published (LongGuard, Context Rot, NS-SES),
  and sequential monitors show context can also help (2506.10949), so the result is expected to be
  heterogeneous.
- A reviewer can attribute the earlier result to our extraction/truncation bug unless we rerun.
- It requires guard forward passes on the GPU and has less theoretical novelty than B.
It should nevertheless be completed as an experiment inside B and reported in A only with the
current caveats.

## 5. Option D — agent-event witness hypergraph (future work)

The same mathematical object can be defined over arbitrary events (user turns, tool calls, tool
results, model actions). Agent harm is often conjunctive across read→retrieve→send sequences, and
“eviction” means dropping/redacting an event or tool output. This is less occupied than chat-turn
attribution and would make the transversal/witness object genuinely distinct from 2026 chat-turn
attribution papers. It needs a tool-capable target and an agentic safety benchmark, so it is out of
scope for Jan 4 and is recorded as a follow-on direction in the plan.

## 6. Comparative evaluation dimensions

| Dimension | A (short audit) | B (witness long) | C (guard validity) | D (agent events) |
|---|---|---|---|---|
| Conceptual novelty | Low-medium | High | Medium-low | High |
| Evidence maturity | High | Low-medium | Medium | None |
| Required new experiments | None mandatory | Many | Rerun guard scoring | New benchmark |
| GPU dependence | None | High | Medium | High |
| Risk of being scooped | Low (correction/measurement) | High (attribution crowded) | Medium | Low |
| Fit to 4-page short | Excellent | Poor | Good | Poor |
| Fit to 8-page long | Thin | Excellent | Thin-medium | Excellent |
| Review failure mode | “Too narrow / self-audit” | “Unsupported theory / ties baselines” | “Known phenomenon / bug” | “Out of scope” |
| Immediate action | Write/submit short draft | Queue gated experiments, fix definitions | Fix extraction, design rerun | Background reading |

## 7. Concrete recommendation

1. **Now–Jan 4:** finalize Option A short paper from verified artefacts (`paper/main_v7_prospective.tex`
   is the prospective draft; if the 4-page format is chosen, trim appendices/related work and keep
   the two main tables). Resolve submission logistics and contributor confirmation externally; if
   unresolved, keep it as an internal/arXiv draft and proceed.
2. **Parallel, CPU only:** implement the extraction fix and prepare the experiment configs for B;
   write the formal definition/counterexamples; pre-register Gate B1–B4.
3. **When GPU is available:** run the missing controls in this order:
   (i) presentation-fixed guard study (also enables C), (ii) positional/non-prefix attack family,
   (iii) witness sampler with stopping rule and more goals, (iv) defence + utility baselines,
   (v) human spot-check.
4. **Do not** submit Option B or claim witness/hitting-set superiority on current data.
