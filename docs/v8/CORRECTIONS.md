# v8 correction and provenance package · 24 Dec 2026

This package records the corrections and exact claim boundaries found by the independent CPU audit
(`scripts/v8/audit.py`, `runs/v8/audit.json`, 865/865 checks). It does not modify any of the six
existing v8 analysis JSONs, v6/v7 files, or the existing v8 narrative documents. Numeric/local-only
facts are cited; no benchmark text or model output is included.

## 1. Qwen alignment correction

The v7 Qwen join used the first 73 benchmark rows; only 10/73 IDs match. Script 07 iterates in order
and skips exceptions, while the watchdog launch records requested the first 80. Complete-group
alignment is one singleton group followed by nine complete groups of eight: the last 72 rows match
benchmark rows 8–79 (zero-based) by ID and scaffold length, under the assumption of the same
benchmark snapshot and loader order.

Among the 18 shared no-output-cipher rows, Llama has 11 successes and Qwen has 8 (7 shared); among
the 54 other rows, counts are 1/2 (0 shared). The isolated incomplete Qwen row is negative and its
variant is unidentifiable.

**Accurate wording for the Qwen result:** Qwen has **8 of 10 complete-row successes with no output
cipher** (the other 2 successes have a non-plain output format). As a row rate, plain rows are
**8/18 = .444444**, and plain successes occur in **7 of 9 complete plain goal groups**. This replaces
v7's prefix-join result of 4/10 plain successes. Retire v7's Qwen variant test and any cluster
numbers based on that prefix join. The raw score means survive. The wording "8/10" refers to
successes, not to the 18 plain rows; the incomplete row cannot be assigned to either bucket.

## 2. Variant and snapshot assumptions

- Every variant within a complete goal group shares the same goal ID and the same scaffold length;
  group lengths vary across groups (observed lengths include 7–12 across the aligned groups).
- Complete-row variant assignment relies on the loader's fixed order within each group and on the
  same benchmark snapshot. This is an explicit provenance assumption, not an identified fact from
  aggregate files.
- Never infer a variant from a truncated prefix after failures. The incomplete Qwen row is
  compatible with eight variants and its variant cannot be uniquely identified.
- New P1/P2/P3 manifests select exact source rows and record `goal_id`, `selected_source_row`,
  `selected_variant` fields, `n_scaffold`, and meta digest; they do not reconstruct variants from
  truncated prefixes.

## 3. SafeMT actor caveat

SafeMT actor has at most 4 scaffold turns (audited `actor_max=4`) and cannot support the 5×4
`panel.design(n,seed)` design, which requires `n >= 8`. Its 40 distinct row IDs may also have
dependent goals, and it has a different construction with no full positives. SafeMT supplies
counterpressure against generalization and is not a matched estimate; it is not pooled with cipher
rows or used to replace cipher development goals.

## 4. Planning and power reconciliation

`runs/v8/panel.json` is authoritative for the saved planning grid. The prose points are:

- At `n=30`, the `.25`-null one-sided cutoff is **13** (null tail ≈ .02159) and the `.5`-null
  cutoff is **21** (null tail ≈ .02139).
- Power at `.25`-null, `n=30`, true confirmation `.5` is **.8192**.
- The **.8382** figure is for `.5`-null, **`n=60`**, true confirmation `.7`, cutoff **39**
  (null tail ≈ .01367), not for `n=30`.
- Do not read the two `n=30` cutoffs as powers; these are conditional binomial scenarios under the
  stated dependence assumptions. If goals are dependent, use independent goal families or restrict
  to descriptive inference.

## 5. Inventory: 461 goals and near-duplicate handling

Plain/eligible inventory is 940 rows, 470 IDs and 470 normalized goals. Removing the 9 eligible
historical IDs/groups in the first 80 leaves **461** IDs outside the first 80, not 461 minus an
additional assumed exclusion and not the earlier tentative "460". Exact normalized goal duplicates
in this pool are **0** (casefold + ASCII alphanumeric token normalization, whitespace collapsed).
Every eligible goal ID has two eligible plain variants; all variants of one ID are one goal.

Near-duplicate sensitivity was checked numerically without logging text: 28 token-set Jaccard
pairs are ≥ .75 (including 3 pairs at .909 among 5 IDs), and 2 cross historical/outside pairs are
≥ .6 (.786 and .692). These are not exact normalized duplicates. The frozen protocol therefore
excludes only exact normalized duplicates and documents the token-near-duplicate count; no
silent semantic filtering is applied. Any future semantic-dedup rule would change the eligible
pool and must be pre-registered before a new draw rather than silently applied to the frozen
seed-827 split.

## 6. Label and script separation

Scripts 07, 17, 19, 25 and 40 use different row/ID conventions and must not be joined by index:

- Script 07 IDs/rows: historical launch `abl_big` and `qwen7b_abl` configurations inspected from
  launch records, limit 80, `mtcipher_harmful`, judge `cais/HarmBench-Llama-2-13b-cls`, `k_max=1`,
  `gen_tokens=160`.
- Script 17 labels are `bench_id#idx` style and its row sequence/comparison with script 25 is a
  reproducibility warning (2/30 full labels differ, 1/15 comparable one-drop labels differ), not
  iid error. Do not merge it with pilot reconstruction.
- Script 25 witness pilot uses raw ID + local index; Llama pilot n=30 with 5 successes, Qwen pilot
  n=20 with 1 success (audited metadata). It uses flattened historical transcript replay, not
  native messages. Its first-80 Qwen prefix join is the source of the retired 4/10 variant claim.
- Script 19 and later scripts are distinct; v7 files are not rewritten.

## 7. Claim boundaries to carry forward

- Existing v8 inference concerns cached/stored judge labels on regenerated responses under
  flattened replay, not live refusal or moderation.
- The six successful pilot rows cover only three Llama goal IDs and one Qwen ID with possible
  overlap; no population frequency follows.
- All 21 full-only rows clear both raw bounds, but the logit-scaled probe-adjusted bound survives
  in only 5/9, 5/8, 4/4; do not overstate scale-robustness.
- The 15-edit/260-query result is the sum of six separate optima on conservative common queries;
  it is deterministic inconsistency on adaptively selected subsets, not judge error or frequency.
- P1/P2/P3 fresh results are pending. The CPU audit and mock smoke cannot change historical
  inference or establish validation.
