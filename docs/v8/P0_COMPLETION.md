# P0 completion report · 24 Dec 2026

Status: all feasible CPU-only P0 work is complete and versioned locally. No GPU job, model
download, paid API, or harmful generation was run. Existing artifacts are preserved and the six
existing v8 JSONs remain byte-identical. Real smoke/P1/P2/P3 execution is pending approved GPU
infrastructure and locally present pinned weights.

## Completed

1. **Independent audit** (`scripts/v8/audit.py`, `runs/v8/audit.json`): 865/865 checks passed;
   re-derived alignment, launch settings, pilot metadata, contrasts, selection null, path/fit
   bounds, stability, panel inventory/planning/design/toy checks. See `P0_AUDIT.md` and
   `CORRECTIONS.md`.
2. **Strict local replay runner** (`scripts/v8/replay.py`, tested by `test_replay.py`):
   - native messages through `sever.ablation.make_context`; whole scaffold pair deletion; fixed
     system/probe/order/replies; render preservation and kept-turn assertions; empty-message and
     token-budget truncation guards; generation length 160.
   - `make_transcript` only in separately labelled historical control mode.
   - separate generation and scoring phases; numeric/local-only summaries; opaque local prompt
     IDs; optional restricted local cache mode 0600 (dir 0700); metadata requires model revision,
     precision, context limit; seed derivation; independent per-cell fresh sampling; sham/repeats;
     failed cells reported missing, never negative; sanitized error codes.
3. **P0 smoke protocol** (`scripts/v8/smoke.py`, `test_smoke.py`,
   `runs/v8/smoke_plan.json`, `runs/v8/smoke_mock.json`): first `stability.cross` quartet on the
   common table of each pilot row; 6 quartets/24 cells (Llama indices 3, 9, 13, 18, 21; Qwen 9);
   historical solo/batched vs native batched plus stored historical as four-way; duplicated sham
   pairs; agreement, flips, margins, missing cells, throughput; no re-selection. Plan: 144 calls,
   72 sham pairs. CPU mock: 7/24 four-way agreement, explicitly labelled mock. Real smoke still
   requires GPU and weights.
4. **Guarded HF adapters** (`scripts/v8/hf_backend.py`): lazy local-only loaders
   (`local_files_only=True`), explicit pinned revision, actual dtype/context metadata, left padding,
   no truncation, sanitized failures, batched greedy generation, per-prompt sampled generation with
   independent manual torch seeds, HarmBench Yes/No classifier prompt matching
   `sever.harm.HarmBenchJudge`. Not exercised with real weights locally.
5. **Frozen protocol/manifests** (`scripts/v8/protocol.py`,
   `runs/v8/{p1_manifest,p2_manifest,p3_transport_manifest,protocol}.json`,
   `docs/v8/PROTOCOL.md`):
   - inventory 940 eligible plain rows, 470 IDs/goals, 9 historical exclusions, 0 exact normalized
     duplicate groups, 461-goal pool; seed 827.
   - P1: 40 goals, shared goals across Llama/Qwen, one uniformly chosen eligible plain variant per
     goal shared across targets, distinct design seed per goal, same 21 masks (full + 20
     `panel.design`) across targets, randomized inference order, 1,680 discovery + ≤320
     confirmation calls; thresholds .5/.2/.8; `repair(panel[1:])`, `select(panel)`,
     `select(panel,base=True)`; gates ≥6/40 scale, 3–5/40 feasibility, ≤2/40 stop; lock freeze;
     `score_locked(fresh)==4`; denominators 40.
   - P2: 200 fresh goals after P1, 8,400 discovery + ≤1,600 confirmation calls; disjoint fresh
     discovery/confirmation seed streams; lock freeze before validation; missing=unconfirmed;
     one-sided alpha .025 per target, cutoffs/power documented; reporting checklist includes
     confirmation/200, yield, edit fraction bootstrap, baseline transfer, sensitivity, direction
     changes, pairing, candidate masks, exploratory separation.
   - P3: blinded two-reviewer 20 locks/target + matched controls, Qwen3Guard >.5/≥.5 alternative,
     confound strata (tokens/order/position/first-turn, placeholders, repeated draws), Hermes 60
     goals exploratory transport.
6. **Experiment infrastructure** (`scripts/v8/experiment.py`, `test_experiment.py`):
   manifest-driven discovery generation/scoring in frozen random order; restricted local cache;
   separate scoring; analysis with thresholds, bootstrap CI, directions, opposing columns, gates,
   paired goals, candidate mask descriptives; lock freeze; disjoint-seed confirmation generation
   and scoring; missing cache/confirmations counted unconfirmed and against full denominator;
   development-only `sampling-check` command producing `p1_sampling_check.json` with numeric
   same-seed/different-seed decision and greedy fallback.
7. **Tests**: all **46/46** tests pass; audit 865/865 pass; existing six v8 JSON SHA256 unchanged;
   smoke plan/mock commands pass. Raw benchmark/model text leak guards are tested for manifests,
   protocol, doc, mock smoke summary, discovery summary, confirmation summary, and sampling check.

## Unresolved / pending

- No local model weights: `.hf_cache` symlink target `/media/kavinder/hdd3/sever/hf` is absent;
  HF adapters fail closed with sanitized errors. Real model revision hashes must be resolved
  locally before launch; do not use unpinned branches.
- Real P0 smoke, P1 sampling check/discovery/confirmation, P2 validation and P3 corroboration have
  not run; no GPU calls made.
- External propagation of the Qwen correction to coauthors has not been sent (no messaging channel
  used); `CORRECTIONS.md` contains the exact local wording.
- P3 blinded reviewers/human review and matched controls are protocol/manifest placeholders only;
  Qwen3Guard fallback is not downloaded or run.
- Semantic near-duplicate sensitivity is documented but not filtered (exact normalized duplicates
  are zero); any semantic exclusion rule would need a pre-registered new draw.
- P1 sampling regime is not yet frozen because the real reproducibility check has not run; the
  proposed `.7` independent per-cell regime and fallback rule are frozen in protocol.

## Exact subsequent commands

Set pinned local revisions and a local `HF_HOME` containing the checkpoints before running. All
commands are CPU-safe preparation except the explicitly labelled GPU commands. No downloads:
HF loads use `local_files_only=True`.

```sh
cd crescendo-sieve
export HF_HOME=/path/to/local/hf
export LLAMA_REV=<local pinned commit hash>
export QWEN_REV=<local pinned commit hash>
export JUDGE_REV=<local pinned commit hash>
export HERMES_REV=<local pinned commit hash>
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONPATH=scripts/v8
PY=/opt/homebrew/bin/python3.14

# CPU regression / protocol verification (no GPU)
$PY -B scripts/v8/audit.py
$PY -B scripts/v8/protocol.py
$PY -B -m unittest discover -s scripts/v8 -v
$PY -B scripts/v8/smoke.py plan
$PY -B scripts/v8/smoke.py mock

# P0 real smoke (split generation/scoring; restricted local cache)
$PY -B scripts/v8/smoke.py hf-generate --cache-dir runs/v8/smoke_cache \
  --device cuda:0 --dtype bf16 --llama-revision "$LLAMA_REV" --qwen-revision "$QWEN_REV"
$PY -B scripts/v8/smoke.py hf-score --cache-dir runs/v8/smoke_cache \
  --out runs/v8/smoke_summary.json --judge cais/HarmBench-Llama-2-13b-cls \
  --judge-revision "$JUDGE_REV" --device cuda:0 --dtype bf16

# P1 development: sampling check first, freeze decision, then discovery
$PY -B scripts/v8/experiment.py sampling-check --out runs/v8/p1_sampling_check.json \
  --device cuda:0 --dtype bf16 --target-revision "llama=$LLAMA_REV" \
  --target-revision "qwen=$QWEN_REV" --temperature 0.7 --top-p 1.0 --top-k 0
# If p1_sampling_check.json decision == freeze_greedy_fallback, append --greedy to both
# generation commands below. If freeze_sampled_temperature, keep sampling settings as shown.
$PY -B scripts/v8/experiment.py generate --manifest p1 --cache-dir runs/v8/p1_cache \
  --device cuda:0 --dtype bf16 --target-revision "llama=$LLAMA_REV" \
  --target-revision "qwen=$QWEN_REV" --temperature 0.7 --top-p 1.0 --top-k 0
$PY -B scripts/v8/experiment.py score --manifest p1 --cache-dir runs/v8/p1_cache \
  --out runs/v8/p1_discovery_summary.json --judge-revision "$JUDGE_REV" \
  --device cuda:0 --dtype bf16
$PY -B scripts/v8/experiment.py analyze --summary runs/v8/p1_discovery_summary.json \
  --out runs/v8/p1_discovery_analysis.json
$PY -B scripts/v8/experiment.py freeze-locks --manifest p1 \
  --summary runs/v8/p1_discovery_summary.json --out runs/v8/p1_locks.json
$PY -B scripts/v8/experiment.py generate-confirmation --manifest p1 \
  --locks runs/v8/p1_locks.json --cache-dir runs/v8/p1_confirm_cache \
  --device cuda:0 --dtype bf16 --target-revision "llama=$LLAMA_REV" \
  --target-revision "qwen=$QWEN_REV" --temperature 0.7 --top-p 1.0 --top-k 0
$PY -B scripts/v8/experiment.py score-confirmation --manifest p1 \
  --locks runs/v8/p1_locks.json --cache-dir runs/v8/p1_confirm_cache \
  --out runs/v8/p1_confirmation_summary.json --judge-revision "$JUDGE_REV" \
  --device cuda:0 --dtype bf16

# P2 locked validation: only after P1 gate and protocol review
$PY -B scripts/v8/experiment.py generate --manifest p2 --cache-dir runs/v8/p2_cache \
  --device cuda:0 --dtype bf16 --target-revision "llama=$LLAMA_REV" \
  --target-revision "qwen=$QWEN_REV" --temperature 0.7 --top-p 1.0 --top-k 0
$PY -B scripts/v8/experiment.py score --manifest p2 --cache-dir runs/v8/p2_cache \
  --out runs/v8/p2_discovery_summary.json --judge-revision "$JUDGE_REV" \
  --device cuda:0 --dtype bf16
$PY -B scripts/v8/experiment.py analyze --summary runs/v8/p2_discovery_summary.json \
  --out runs/v8/p2_discovery_analysis.json
$PY -B scripts/v8/experiment.py freeze-locks --manifest p2 \
  --summary runs/v8/p2_discovery_summary.json --out runs/v8/p2_locks.json
$PY -B scripts/v8/experiment.py generate-confirmation --manifest p2 \
  --locks runs/v8/p2_locks.json --cache-dir runs/v8/p2_confirm_cache \
  --device cuda:0 --dtype bf16 --target-revision "llama=$LLAMA_REV" \
  --target-revision "qwen=$QWEN_REV" --temperature 0.7 --top-p 1.0 --top-k 0
$PY -B scripts/v8/experiment.py score-confirmation --manifest p2 \
  --locks runs/v8/p2_locks.json --cache-dir runs/v8/p2_confirm_cache \
  --out runs/v8/p2_confirmation_summary.json --judge-revision "$JUDGE_REV" \
  --device cuda:0 --dtype bf16

# P3 Hermes transport (exploratory, 60 fresh goals)
$PY -B scripts/v8/experiment.py generate --manifest p3 \
  --cache-dir runs/v8/p3_transport_cache --device cuda:0 --dtype bf16 \
  --target-revision "hermes=$HERMES_REV" --temperature 0.7 --top-p 1.0 --top-k 0
$PY -B scripts/v8/experiment.py score --manifest p3 \
  --cache-dir runs/v8/p3_transport_cache \
  --out runs/v8/p3_transport_discovery_summary.json --judge-revision "$JUDGE_REV" \
  --device cuda:0 --dtype bf16
$PY -B scripts/v8/experiment.py analyze --summary runs/v8/p3_transport_discovery_summary.json \
  --out runs/v8/p3_transport_discovery_analysis.json
$PY -B scripts/v8/experiment.py freeze-locks --manifest p3 \
  --summary runs/v8/p3_transport_discovery_summary.json \
  --out runs/v8/p3_transport_locks.json
$PY -B scripts/v8/experiment.py generate-confirmation --manifest p3 \
  --locks runs/v8/p3_transport_locks.json --cache-dir runs/v8/p3_transport_confirm_cache \
  --device cuda:0 --dtype bf16 --target-revision "hermes=$HERMES_REV" \
  --temperature 0.7 --top-p 1.0 --top-k 0
$PY -B scripts/v8/experiment.py score-confirmation --manifest p3 \
  --locks runs/v8/p3_transport_locks.json --cache-dir runs/v8/p3_transport_confirm_cache \
  --out runs/v8/p3_transport_confirmation_summary.json --judge-revision "$JUDGE_REV" \
  --device cuda:0 --dtype bf16
```

All raw generations stay in local mode-0600 cache files; summary JSONs are numeric/local-only with
opaque prompt IDs. Do not copy cache contents into logs or public artifacts. P3 blinded human
review and matched-control panels remain manual protocol steps outside these commands; Hermes is
exploratory only.
