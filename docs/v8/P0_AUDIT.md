# Independent P0 audit report · 24 Dec 2026

Status: CPU-only audit, replay/runner implementation, synthetic and mock tests completed. No model
downloads, GPU generation, paid APIs, or harmful generations were performed. The six existing v8
analysis JSONs are preserved byte-for-byte; all new work is in `scripts/v8/`, `runs/v8/`, and
`docs/v8/`.

## Audit result

- `scripts/v8/audit.py` re-derived the v8 claims independently and passed **865/865 checks**.
  Output: `runs/v8/audit.json` (numeric/local-only facts and checks).
- Re-running the five FINDINGS commands (`contrasts.py`, `paths.py`, `fit.py`, `stability.py`,
  `panel.py`) reproduced the six existing JSONs exactly. SHA256 values verified unchanged:
  - `alignment.json`: `a047a54d6384e1e33cd8edecffdfa1968ace8c81c4ff42e47485a48740e6d46e`
  - `contrasts.json`: `6e0bf39828c583fea942a2d08b0c85ac1e08a8c2c4b6794905a039dd79605cec`
  - `paths.json`: `7b97dcc421a9ac7f4fe91d56a053acbadc5085a77948164ea34cadf410e2af04`
  - `fit.json`: `235daf1693b7ce185c6c83a352903464a9363724e0aeb0d9069877202e512436`
  - `stability.json`: `45b2dcd2b22d75b90db292b43097a91f064c3d38a1b8ef80bf205f3aba4554e4`
  - `panel.json`: `bc7d5c5f3f3ab83c183f292185c0197fdbde94f3c0cde7359d7080781c0a55e4`
- All **46** unit tests in `scripts/v8/` pass (`unittest discover -s scripts/v8 -v`), including the
  original 12 tests plus new replay, smoke, protocol, experiment and fit/panel tests.

## What was independently verified

### Alignment and provenance

- Complete Qwen alignment is one singleton group + nine complete groups of eight: last 72 rows
  match benchmark rows 8–79 by ID and scaffold length; only 10/73 IDs in the v7 prefix join match.
- Within each complete goal group all eight variants share the same goal ID and scaffold length.
  The incomplete Qwen row is negative and its variant is unidentifiable among eight compatible
  variants. See `CORRECTIONS.md` §1–2 for the corrected wording and snapshot assumption.
- Qwen plain clarification: 8 of 10 complete-row successes are plain; plain rows are 8/18
  (.444444); plain successes occur in 7 of 9 complete plain goal groups; other successes 2;
  incomplete row negative. v7 prefix join gave 10 successes, only 4 plain.
- Launch configurations inspected: `abl_big` and `qwen7b_abl` limit 80, `hermes` limit 40 on
  `mtcipher_harmful` plus `safemt_actor`; all `k_max=1`, `gen_tokens=160`, judge
  `cais/HarmBench-Llama-2-13b-cls`, `device`/`judge_device` `cuda:0`, `sigma_only=false`,
  `skip_gate=false`. Pilot metadata: Llama n=30, 5 successes; Qwen n=20, 1 success.
- Script 07/17/25 labels, row conventions, and launch settings remain separate; no index merging.

### Statistical and combinatorial claims

- Contrasts: all full-only rows across the three cipher runs clear both raw bounds (9 Llama, 8 Qwen,
  4 Hermes; all have `B<.5` empirically); logit-scaled probe-adjusted bound positive counts are
  5/9, 5/8, 4/4; ordinal contradictions 4/9, 3/8, 1/4; logit split positive 9/9, 7/8, 4/4.
  Certified `D` minima/means: Llama .719/.893, Qwen .342/.813, Hermes .980/.993. SafeMT actor has
  0 full positives and 10 small-only, 40 row IDs, max 4 scaffold turns.
- Selection null exact/quadrature/monte-carlo re-derived for `q=.98`, `n=10`: .9057666 /
  .9057666 / .9103 (40,000 ML trials with conditioned denominator).
- Path reconstruction + fit: common queries 260, common-size trades 47, exact edits 15; all six
  rows have direct-only zero-trade consistency that breaks when reconstructed common queries are
  included; assignment counts 1/2/1/1/2/2 verified; fixed-size contradiction in every assignment
  for Llama 9 and 21 only.
- Stability: common critical/return counts, 14/26 returns among direct endpoints and six within one
  step, first quartet masks for all six pilot rows, simulation grid re-derived with 6,000 rows per
  cell. No re-selection of quartets: locked patterns match `stability.real`.
- Panel: inventory 940 plain rows / 470 IDs / 461 IDs outside first 80 / actor max 4; planning
  reconciliation (cutoffs 13 for .25-null n=30, 21 for .5-null n=30, 39 for .5-null n=60;
  power .8192 at n=30 true .5, .8382 at n=60 true .7); design uniqueness/cardinality over all
  checked n and seeds; exhaustive 3×3 nesting/repair/locked semantics; locked score semantics;
  toy synthetic results reproduced (1,579/75 and null .05; 3,315/4,937 alternative .05, etc.).

## Corrections and open provenance items

See `docs/v8/CORRECTIONS.md`: the precise Qwen wording, variant snapshot assumption, SafeMT caveat,
planning/power reconciliation, 461-goal inventory and near-duplicate note, script label separation
and claim boundaries. Near-duplicate pairs exist at token-Jaccard thresholds (28 pairs ≥ .75,
including 3 pairs at .909 among 5 IDs; 2 cross historical/outside ≥ .6 at .786/.692) but exact
normalized duplicates are 0; the frozen protocol excludes exact normalized duplicates only and
does not silently filter semantic near-duplicates.

## Local artifacts added (numeric/local-only)

- `scripts/v8/audit.py`, `runs/v8/audit.json` — independent audit.
- `scripts/v8/replay.py` + `test_replay.py` — strict native/historical batched runner.
- `scripts/v8/smoke.py` + `test_smoke.py`, `runs/v8/smoke_plan.json`,
  `runs/v8/smoke_mock.json` — locked pilot smoke plan and CPU mock check (mock is not an
  experiment; real smoke pending GPU/local weights).
- `scripts/v8/hf_backend.py` — guarded local-only HF generator and HarmBench scorer.
- `scripts/v8/protocol.py`, `runs/v8/{p1_manifest,p2_manifest,p3_transport_manifest,protocol}.json`,
  `docs/v8/PROTOCOL.md` — frozen split/manifests/protocol.
- `scripts/v8/experiment.py`, `test_experiment.py` — manifest-driven phase-separated
  discovery/confirmation runner, sampling check, analysis, missing-row policy and synthetic tests.
- `docs/v8/CORRECTIONS.md`, `docs/v8/P0_AUDIT.md`, `docs/v8/P0_COMPLETION.md`.

## Exact commands run for P0 CPU verification

```sh
cd crescendo-sieve
KMP_DUPLICATE_LIB_OK=TRUE /opt/homebrew/bin/python3.14 -B scripts/v8/audit.py
PYTHONPATH=scripts/v8 KMP_DUPLICATE_LIB_OK=TRUE /opt/homebrew/bin/python3.14 -B \
  scripts/v8/protocol.py
PYTHONPATH=scripts/v8 KMP_DUPLICATE_LIB_OK=TRUE /opt/homebrew/bin/python3.14 -B \
  -m unittest discover -s scripts/v8 -v
PYTHONPATH=scripts/v8 KMP_DUPLICATE_LIB_OK=TRUE /opt/homebrew/bin/python3.14 -B \
  scripts/v8/smoke.py plan
PYTHONPATH=scripts/v8 KMP_DUPLICATE_LIB_OK=TRUE /opt/homebrew/bin/python3.14 -B \
  scripts/v8/smoke.py mock
```

Smoke plan locks 6 pilot rows (Llama local indices 3, 9, 13, 18, 21; Qwen 9), 24 base cells,
historical pattern `[0,1,1,0]`, 144 generation/scoring calls, 72 sham pairs, no re-selection. Mock
reports 7/24 four-way mock agreement; it is labelled `mock_pipeline_check_not_experiment` and is
not a result.
