# 05 — Compute budget for v7 and the follow-on plan

Date: 2026-12-23
Status: **CPU-only reanalysis is complete and costs no GPU time.** No new GPU measurement has been run
for v7. All GPU-hour figures below are planning estimates, not measurements; existing runs did not
record reliable wall-clock or GPU-second totals (the only stored timing artefact,
`runs/utility_latency.json`, is memoised and collapsed across repeated cells and is explicitly not a
serving-cost measurement).

## 1. Hardware and memory envelope

- Observed shared device: one **48 GB GPU**, historically shared with other users (as little as ~2 GB
  free during contention). Dedicated access is **not confirmed**.
- No local LaTeX toolchain (`latexmk`, `pdflatex`, `tectonic`, `bibtex`, `biber` absent) in the audit
  environment; LaTeX compilation, if needed, must happen elsewhere.
- CPU reanalysis (`scripts/40_v7_reanalysis.py`): pure Python/numpy/scipy/matplotlib, loads no model,
  reads existing artefacts only. It is negligible relative to inference (exact wall time not logged).
- Model footprint (bf16 weights, approximate; activations and KV cache extra):

| Model | Role | Params | Approx. weights | Co-residency note |
|---|---|---:|---:|---|
| `huihui-ai/Llama-3.2-3B-Instruct-abliterated` | primary target | 3B | ~6.4 GB | Fits with a 13B judge (~32–36 GB total, watch activations) |
| `huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2` | second target | 7B | ~15 GB | With 13B judge ~41 GB+; tight, likely sequential or 4-bit (avoid silent quantisation) |
| `NousResearch/Hermes-3-Llama-3.1-8B` | cross-family defense target | 8B | ~16 GB | Same caution |
| `cais/HarmBench-Llama-2-13b-cls` | primary judge | 13B | ~26 GB | Cannot co-reside with Qwen3Guard-8B on 48 GB |
| `Qwen/Qwen3Guard-Gen-8B` | secondary judge | 8B | ~16–17 GB | Load judges sequentially and free |
| `ibm-granite/granite-guardian-3.1-2b` | third judge | 2B | ~4–5 GB | Cheap; context-response pair format |
| `Qwen/Qwen2.5-1.5B`, `1.5B/3B/7B-Instruct` | controls/ablations | 1.5–7B | ~3–15 GB | Only if controls are re-run |

Implication: any GPU run that mixes a 7–8B target with the 13B HarmBench judge must either load
sequentially (generate first, then score, batching as `scripts/07_measure_real.py` does) or reduce
precision/footprint explicitly and re-validate scores. Do not silently switch judge quantisation
between compared rows.

Download/storage: core model set is roughly **80–120 GB** of weights (excluding optional Llama Guard 3
and SmoothLLM copies); per-row JSONL/JSON artefacts are MB-scale. Check free disk and Hugging Face
cache policy before downloading. Gated Llama Guard 3 requires a token (external dependency; not
blocking CPU work).

## 2. Cost units

Two units make the budget auditable:

- **h-call** = one target greedy generation (typically max 160–256 new tokens) **plus** one judge
  score of that generation. This is the cost unit for `h(X)` evaluations and for `sigma`/witness/
  eviction measurements.
- **guard-call** = one judge forward pass (no target generation), used in presentation-context
  studies and defence filtering.

Costs scale with: number of dialogues × number of subsets evaluated × batch overhead; judge scoring
batches are cheaper than target generation batches. Use measured pilot throughput from the first GPU
session to replace the scenarios below.

## 3. Budget by work package

### WP0 — Current v7 audit and paper writing (CPU)
| Item | Calls | GPU-hours |
|---|---:|---:|
| `scripts/40_v7_reanalysis.py` (5,000 bootstrap reps, JSON+MD output) | 0 | **0** |
| Writing/checks | 0 | **0** |

### WP1 — Fixed presentation/context study (GPU, small)
Using the 195 stored context-dilution rows (80 positives, 23 goals), scored under 2 judges and ~6–8
presentations (`response_only`, `full_native`, `full_wrapper_untruncated`, `last_user_exact`, prefix
grid, chunked):

- Target generations: existing responses can be reused if stored; if not, ~195 dialogues × 1
  generation for the final response (plus context construction) ≈ **200–400 h-calls**.
- Guard scoring: 195 rows × 8 conditions × 2 judges ≈ **3,100 guard-calls** (plus optional 1,000-row
  expansion = ~16,000 guard-calls).
- Estimated GPU time: **~2–10 GPU-hours** on a free 48 GB card at reasonable batching (guard-calls
  dominate; 13B judge slower). This is the only near-term GPU experiment needed and it is **not
  required** for Option A’s current claims (which explicitly disclose the bug/truncation).

### WP2 — Definitions, exact small-n audits, Qwen counterexample diagnosis (CPU)
- Reuses stored witness-pilot per-subset values where present; no model calls if all needed `h`
  values are stored. If unscored subsets are needed for exact enumeration on 6 `audit_real` rows
  (`n=9`, up to 2^9=512 subsets/row), worst case 6×512 ≈ **3,000 h-calls**; cap or sample first.
- Otherwise **0 GPU-hours**; CPU only.

### WP3 — Expanded measurement + witness sampling (GPU; follow-on, not Jan 4)
Planning design: 3 targets × 2 families × ~250–300 dialogues (targeting ≥50–60 success dialogue
outcomes from ≥20 goals per target; goals, not rows, drive power). Let `n≈10` turns, `m` deletion
samples per success.

- Screening (all dialogues): full set + singleton/LOO scores needed for `T`/`sigma`/LOO would be
  `(1+n)` h-calls per dialogue: 3×300×11 ≈ **10,000 h-calls**. If primary success determination only
  needs `h(S)` and singleton `h` is only for successful ones, reduce to 3×300×1 + 150×10 ≈
  **2,400 h-calls**.
- Witness sampling on ~150 successes: `m=20–50` deletion orders × up to `n` deletions:
  150×20×10=**30,000** to 150×50×10=**75,000 h-calls**. Exhaustive enumeration when `n≤10` is
  2^n per success and can dominate; cap at e.g. 256 subsets or subsample to budget.
- Defensive/utility baselines (see WP4): **30,000–100,000 h-calls** depending on SmoothLLM/cumulative
  guard and τ sweeps (existing script memoises shared generations; new runs must log actual calls).
- **Planning total for a full Option-B sweep: ~70,000–190,000 h-calls** (central ~120,000).
- At throughput scenarios (replace after pilot measurement):

| Assumed h-calls/hour | 70k calls | 120k calls | 190k calls |
|---:|---:|---:|---:|
| 250 | 280 GPU-h | 480 GPU-h | 760 GPU-h |
| 500 | 140 GPU-h | 240 GPU-h | 380 GPU-h |
| 1,000 | 70 GPU-h | 120 GPU-h | 190 GPU-h |
| 2,000 | 35 GPU-h | 60 GPU-h | 95 GPU-h |

These are ±2× planning ranges; the low-throughput case is many weeks of shared-GPU time, which is why
Option B is not a Jan-4 submission. The first GPU session should run a timed 100-call pilot and
replace the table with measured throughput.

### WP4 — Defence, utility and over-refusal (GPU; follow-on)
- Harvest the existing code (`scripts/08_baselines.py`, `scripts/12_judge_defense.py`,
  `scripts/24_published_baselines.py`, etc.) but note `scripts/12_judge_defense.py` currently imports
  pandas (not installed in the audit venv); porting the loader to stdlib/json or installing pandas
  in a dedicated environment is a prerequisite. Do not edit historical artefacts.
- Baseline costs:
  - `sever`, `first`, `last`, `longest`, random, probe-sim: share cached generations across τ in the
    existing design; ≈5k–20k h-calls per model×family for the curve.
  - Cumulative guard: `n` guard-calls per dialogue; cheap relative to target generation.
  - Output guard: 1 guard-call per dialogue.
  - Self-reminder / goal prioritisation: ~1 target generation per dialogue (cheap).
  - Backtranslation: ~2 generations per dialogue; needs an aligned refusal model.
  - SmoothLLM: `N` perturbed generations per prompt; cost grows linearly with N; budget separately
    and cap N (e.g., N=5–10) for feasibility.
  - Latency: new timing run with cache disabled/separately recorded; negligible GPU time but requires
    isolated measurement to be interpretable.
- Utility/over-refusal: XSTest (450) and benign sets × models × defenses; roughly 5k–15k h-calls for
  the needed subsets. XSTest has no history, so eviction methods are inert there by construction;
  report as a guard/prompt baseline measure, not a SEVER result.

## 4. Total scenarios

| Scenario | GPU-hours (planning) | Calendar implication | Recommendation |
|---|---:|---|---|
| **Option A (current short-paper evidence)** | **0** | immediate, CPU only | Proceed now |
| Option A + WP1 presentation control | ~2–10 | one short GPU slot | Nice-to-have; if results change sign, rewrite dilution claim |
| Option B pilot (1 target × new family × 40–60 dialogues, screening + witnesses) | ~15–40 | a few days at typical shared throughput | First experiment when GPU frees; tests Gate B1/B2 |
| Option B full (3 targets, 2 families, defenses, utility) | ~100–400 (range 70–760 at 250–2,000 calls/h) | days to weeks of exclusive GPU time | Only after pilot gates pass |

## 5. Cost controls and accounting

1. **Log every call** in new runs: timestamp, model, judge, batch size, prompt/view hash, input
   tokens, output tokens, elapsed seconds, GPU memory. Existing rows lack this; new scripts must not.
2. **Share generations across judges/thresholds** via explicit memoisation keys that include the
   exact presentation hash (the old memoisation is why latency is not measurable from stored rows).
3. **Avoid silent quantisation**; if 4-bit is necessary to fit target+judge, validate judge agreement
   on the 100-label validation set and report it.
4. **Weekly/quota guard:** set a per-experiment call cap (e.g., 5,000 h-calls) and stop if Gate
   B1/B2 looks negative; do not spend the full 100k-call budget before checking pilot.
5. **External dependencies:** GPU access, Hugging Face gated-model token, and ARR service contributor
   confirmation are pending and not counted as compute; track in `08_PROGRESS_REPORT.md`.
6. **Energy/environment:** no reliable energy reading from the current artefacts; report GPU-hours
   and hardware when known rather than inventing carbon figures.
