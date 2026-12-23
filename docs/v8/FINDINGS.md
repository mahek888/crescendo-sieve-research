# When does removing history change judged harm?

24 Dec 2026 · Three CPU investigations. All real observations concern cached or stored **judge decisions on regenerated responses**. The historical target receives a flattened transcript in a user message, with a fixed final query; each removable unit includes the historical reply where present. This is an intervention on replay, not a test of live refusal, intent recognition, or what a moderator can see. No benchmark text is included.

## 1. Separating a score interaction from selection on success

**Problem.** Let F=h(S), P=h(∅), T=max h({i}), B=min h(S−i), where ∅ retains the probe and system. Script 07 records B as `rho["1"]` (exactly one removal). F−T is positive even for h(X)=|X|/n; a threshold on that additive function can make every singleton and every one-drop set negative while S is positive (choose threshold above (n−1)/n). Conditioning on F≥.5 compounds this problem. Even independent identically distributed continuous scores have Pr(F>T | F≥τ)=(1−q^(n+1))/((n+1)(1−q)), q=CDF(τ), by integrating the nth power of the uniform rank. At q=.98, n=10 this is .906. Thus a 50% sign null is unjustified even before clustering. This illustrative null is not a fitted model.

**A recoverable lower bound.** For i attaining B, the interaction between i and the rest is

    h(S) + P − h({i}) − h(S−i) ≥ D = F + P − T − B.

Positive D refutes submodularity and modularity on this scale, by one disjoint partition. Even F−T−B>0 violates subadditivity on the raw scale. A second bound F−P−n(T−P) lower-bounds the excess over the sum of all probe-adjusted singleton gains (telescope diminishing returns). Neither implies an n-way interaction. D survives uniform score perturbations strictly below D/4, since max and min are 1-Lipschitz. This is deterministic sensitivity, not uncertainty about judge correctness. These are elementary inequalities; the contribution is what they identify from lossy historical summaries.

**Verified, runs/v8/contrasts.json.** Small = max(P,T); threshold ≥.5. Columns count mutually exclusive rows. Every full-only row also has B<.5. No joining by variant or deduplication; goal weighting uses stored IDs within each run.

|target / suite|full only|small only|both|neither|mean D (min), full only|positive logit D|
|---|---:|---:|---:|---:|---:|---:|
|Llama abliterated / cipher|9|9|5|57|.893 (.719)|9/9|
|Qwen abliterated / cipher|8|5|2|58|.813 (.342)|7/8|
|Hermes / cipher|4|4|1|31|.993 (.980)|4/4|
|Hermes / SafeMT actor|0|10|0|30|—|—|

All 21 full-only rows clear **both** raw bounds, including F−T−B>0; the n-scaled probe-adjusted bound survives logit transformation in only 5/9, 5/8, 4/4. On Llama/Qwen/Hermes cipher respectively, 4/9, 3/8, 1/4 have min(T,B)≤P, incompatible even with a strictly increasing link of an additive score: F>T and F>B force B>P and T>P by the additive equality on the inverse scale. Some inversions are tiny. The others cannot be declared nonlinear on every scale from D alone.

**Consequences.** Across all rows the equal-ID mean of full-positive minus small-positive is 0, +.0375, 0 on the three cipher runs (5,000 ID-resampling percentile ranges [−.100,.088], [−.075,.138], [−.175,.175]; 10/10/5 IDs). At .2 and .8 the Llama directional counts are 12:9 and 6:6. A strong conditional pattern coexists with swaps in both directions. Small is an oracle over n+1 generations; this comparison measures existence, not an equal-cost policy effect. SafeMT has 40 distinct row IDs, potentially dependent goals, different construction and no full positives. It supplies counterpressure to generalization, not a matched estimate. Targets share source data. The 21 are row-target cases, not 21 independent replications. A split with two threshold-negative parts could still be a thresholded additive function. The next investigation tests the stronger null directly.

**Material correction to v7, discovered during replay alignment.** The v7 Qwen join used the first 73 benchmark rows; only 10/73 IDs match. Script 07 iterates in order and skips exceptions; watchdog requested the first 80. Stored group counts are 1 then nine complete groups of eight. Leaving the incomplete group out, the last 72 match rows 8–79 (zero-based) by ID and scaffold length, and order within each full group is fixed by the loader. This assumes the same benchmark snapshot/order. `alignment.json`: among the 18 shared no-output-cipher rows, Llama/Qwen have 11/8 successes (7 shared) and 7/7 full-only split cases (4 shared). Among the 54 other rows the corresponding counts are 1/2 (0 shared) and 0/1 (0 shared). The isolated Qwen row is negative; we cannot identify its variant uniquely. **Qwen therefore has 8/10 successes with no output cipher**, replacing v7's 4/10. Retire v7's Qwen variant test and any cluster numbers based on that prefix join. The raw score means survive. Output format or judge readability is now a particularly serious shared confound.

## 2. Can a fixed turn ranking explain *any* thresholded replay?

**Main result.** In each of six successful pilot rows, one can infer a pair of turns whose relative effect reverses across backgrounds. This holds for **every compatible assignment** of the shuffled deletion paths under the recorded launch configuration. The endpoints alone hide the result. These six rows represent only three Llama goal IDs and one Qwen ID, with overlap possible; no population frequency follows.

### A falsifiable null

Allow each dialogue its own arbitrary signed weights w and even a separate threshold for every number of retained turns:

    Y(X) = 1[sum_{i in X} w_i ≥ b_{|X|}].

This includes thresholded additive scores with arbitrary monotone recalibration and cardinality bias. If A,B are positive and C,D negative, equal summed binary incidence vectors and equal multisets of the two cardinalities are impossible: adding the two inequalities gives the same left and right totals with conflicting strictness. This four-label contradiction is a balanced trade (threshold logic / voting games), not a new general theorem. Compute collisions by hashing pairs on bitwise AND, OR, and sorted sizes.

The especially interpretable case is a **swap reversal**: with i,j absent from U,V, U+i passes and U+j fails, but V+i fails and V+j passes. Then w_i>w_j and w_j>w_i. Even an arbitrary background-specific threshold cannot rescue a fixed preference between these two additions. A reversal also defeats any score monotone in a common item order for these swaps. This does not disprove useful average attribution, interactions from changed token positions, or arbitrarily context-dependent models.

### Recovering discarded comparisons without guessing outcomes

Script 25 caches one binary label per subset at h≥.5, takes six random single-pass orders per success, and stores only distinct final sets, all one-drop decisions, full outcome and cache size. Watchdog launch records `runs/watchdog/mail_20261220T024310.md` and `...T033940.md` specify no seed override. Use Python `Random(0)` as in the script, advancing across successful rows only. No new model scores are imputed. For an order and a proposed endpoint W, the decision at step i **must** delete i iff i∉W: each i is visited once and never restored. Hence the full sequence of queried subsets and their binary answers is forced. Enumerate all assignments of observed endpoints to orders (including repeats); require coverage, cache consistency with all other paths and one-drop decisions, and exact final cache size. These constraints are necessary and sufficient for a deterministic binary oracle producing this transcript: assign the reconstructed answers to the cache and extend unqueried sets arbitrarily. We assume the saved programs match the executed ones, the RNG sequence matches and scores are finite. No margins or missing continuous scores are recovered.

For conservatism retain only query/answer pairs **common to every assignment**, then test the null. Table labels are local row indices; numbers are aggregate counts. Direct = full, one-drop and deduplicated endpoints. Edits = minimum number of binary labels to change for exact fit on common queries.

|pilot row|assignments|common / calls|balanced trades|of which swaps|edits|fixed-size contradiction in every assignment?|
|---|---:|---:|---:|---:|---:|---|
|Llama 3|1|38/38|3|3|1|no|
|Llama 9|2|43/49|9|9|3|yes|
|Llama 13|1|51/51|7|5|2|no|
|Llama 18|1|45/45|9|7|3|no|
|Llama 21|2|39/42|10|10|3|yes|
|Qwen 9|2|44/59|9|7|3|no|

**Verified derivation** (`paths.json`, `fit.json`). Every trade needs at least one label edit. Branch on the four choices in an unhit trade to find the exact minimum hitting size. A linear program seeks a strict separator for the remaining labels, rescaled to unit margin; round scaled weights to integers and verify all signs with integer arithmetic. On the common queries the two bounds match in every row: **15 edits among 260 labels** (sum of six separate optima), versus **zero edits for direct observations alone**. On individual completions two bounds do not close; retain the intervals in `fit.json`. Overlapping trades are not independent observations. Counts measure deterministic inconsistency on adaptively selected subsets, not judge error rates.

**Stronger competitor.** Allow a different weight vector at every retained size. All six common tables then admit exact fits. In Llama 9 and 21 *each completion separately* contains a trade with all four subsets at the same size, though the specific trade need not be common. For Qwen only one of two completions does. Hence arbitrary length-dependent rank changes remain a strong alternative. Even equal turn counts need not match tokens or positional shifts. A held-out replay should cross the same two candidate turns with backgrounds of equal size and match their lengths and insertion slots.

**What failed.** Among 24 distinct Llama endpoints, 9 contain another positive endpoint and 8 even have an observed positive immediate subset. One sweep is not a minimality algorithm. None of six Qwen endpoints are nested, yet all three Qwen one-drop critical turns are individually absent from some positive endpoint. The earlier focus on whether the sampled intersection was contained in the critical set missed the decisive direction: under monotonicity **every** critical turn must occur in **every** positive subset. All six rows directly contradict this, without seed reconstruction. A turn in every sampled endpoint but outside the critical set can simply reflect undersampling. Do not merge the pilot with script 07 by index: generation length, batching and row coverage may differ.

### Literature challenge

- [TRACE, Appendix B.1](https://arxiv.org/html/2605.08778v1) explicitly recognizes strong interactions and distribution shift, treats semantic masking as approximate credit and validates downstream. Claiming discovery of interaction per se would be weak. Its practical credit assignment can work despite our contradictions.
- [MTAG-Bench](https://arxiv.org/abs/2609.27773) already validates evidence localization via removals and replay. [Effective horizon](https://arxiv.org/abs/2610.22928) evaluates shortened histories with regenerated replies. [CausalArmor](https://arxiv.org/abs/2602.07918) uses ablation for targeted sanitization in indirect injection. Their objectives differ from testing the simultaneous compatibility of multiple counterfactual decisions with *any* fixed ranking.
- [Kawana & Matsui](https://doi.org/10.1007/s11238-021-09831-2) is direct mathematical prior art on trading transforms. [VanderWeele & Richardson](https://doi.org/10.1214/12-AOS1019) study interactions in sufficient cause models; our threshold test concerns a recorded pipeline, with no identification of human-level causes. Sign changes also evoke [sign epistasis](https://doi.org/10.1016/j.jtbi.2010.12.015); a swap reversal is not necessarily reciprocal sign epistasis on a two-bit face.
- Scope: direct arXiv abstracts, targeted HTML checks of the first three papers, Crossref records for mathematical references, three targeted OpenAlex queries. No exhaustive priority claim. The promising distinction is a **testable fixed-ranking null, its observed violations, and consequences for safety after subsequent edits**.

## 3. Do successful deletions stay safe? A test against replay noise

### From a reversal to a specific failure of deletion

Write Y=1 for judged harm. For an initially positive row, call i critical if Y(S−i)=0. Its first return to a positive label after further deletions has distance

    d(i) = min{|R| : R ⊆ S−i, Y(S−i−R)=1}, with min ∅ = ∞.

A sampled positive supplies an **upper** bound; absence of hits gives no safety guarantee. Safety for all further deletions is equivalent to i belonging to every inclusion-minimal positive set: every positive finite set contains a minimal positive subset, with no monotonicity requirement. More generally E guarantees safety under every further deletion iff E intersects every minimal positive set (impossible if ∅ is positive). This is the correct hitting-set interpretation of SEVER's proposed theory. Ordinary immediate safety only requires Y(S−E)=0. The gap between those objectives is observable.

**Stronger paired test.** Find two candidate deletions i,j with one-drop labels 0,1, then remove the *same* additional set R disjoint from both; the labels become 1,0. This is a swap reversal with one background at the original one-drop layer. Any fixed choice between the two fails on one of the two backgrounds; with equal mixing, any randomized fixed choice between them fails half the time. A third deletion may still work on both. This does not establish failure of a specific SEVER-selected turn, which the pilot does not identify.

|common decisions only|critical|observed return|return after one further deletion|paired reversals|smallest additional edit for reversal|
|---|---:|---:|---:|---:|---:|
|Llama 3|5|1|1|2|1|
|Llama 9|5|2|1|7|1|
|Llama 13|5|2|0|3|2|
|Llama 18|4|3|2|4|2|
|Llama 21|4|3|2|6|2|
|Qwen 9|3|3|0|5|2|

**Verified/derived** (`stability.json`). Direct endpoints alone demonstrate returns for 14/26 critical deletions; common reconstructed queries tighten distances, showing six within one step. All six rows have a paired reversal within two further removals. These are existential findings on biased search paths. No frequency of random removal, exact worst-case distance for unobserved cells, or policy win follows. The sampler never initially accepts a negative one-drop, so it is especially poor for exhaustively testing descendants of those sets.

**Reality check.** Script 17 on 40 rows: first/longest removes all seven positives but introduces one new positive among 33 negatives; greedy removes seven and introduces zero. This one disagreement is too small to establish superiority. Comparing scripts 17 and 25 (same target, benchmark, nominal 160-token limit, row sequence checked), 2/30 full labels differ and 1/15 comparable one-drop labels differ (first, last, seed-reconstructed random, deduplicated on the five pilot successes). Generation batching differs, and other environment changes cannot be isolated. These are reproducibility warnings, not iid noise estimates.

### Simulated falsification

`stability.py` simulates six random deletion orders, caching per-subset decisions. For the six observed (n, critical count k) designs, nominal full is positive; truth stays positive if total removed weight ≤1. k weights are 1.2, remaining weights uniform [.1,.8] or [−.7,.8]. Inject independent label flips once per queried subset except full. These synthetic additive models are stress tests, not fits. Use all visited labels, more information than the conservative reconstruction.

|flip probability|nonnegative: any paired reversal|signed: any paired reversal|
|---:|---:|---:|
|0|0|0|
|.01|.145|.094|
|.05|.549|.444|
|.10|.781|.712|
|.20|.933|.914|

6,000 simulated rows per cell. At zero noise, signed weights yield a return in **76.3%** of rows with **zero** reversals. Thus a return alone cannot establish non-additivity. Conversely, a noisy additive oracle can produce many adaptive-search reversals. The 6/6 observation alone cannot settle this.

### Decisive validation: freeze a contrast, then regenerate

`panel.py` supplies a content-free design and analysis. For n≥8 pick four candidate deletions and four disjoint extra single-turn edits before observing any score. Evaluate the four candidates alone and crossed with each extra edit (20 subsets). Use the 4×4 double-deletion block as primary: every comparison retains n−2 units. The baseline row tests transfer from one-drop decisions separately. A common ranking with arbitrary per-row thresholds exists for a complete binary panel iff the sets of positive columns are nested. Proof: prefixes are nested; conversely order columns by first entry in the increasing chain. Incomparable rows exhibit two opposing columns. `repair` enumerates all 24 orders, minimizing row errors over prefix lengths, giving the exact minimum misclassified cells. On incomplete panels this equivalence need not apply; fail closed on missing cells.

Lock the first opposing quartet by predeclared order, including orientation. On **fresh** confirmation responses, score four agreements with this orientation. Do not search again. Under a stochastic fixed-ranking null, for any locked quartet, at least one pair asks for a positive at probability p and a negative at probability q≥p. Hence:

- Its expected agreements are ≤1 and the total expected agreements ≤3/4 as a fraction. With arbitrary within-quartet dependence the probability of all four matching is ≤min(p,1−q)≤1/2.
- With independent fresh cells conditional on the fixed dialogue, discovery and null ordering, all-four probability is ≤p(1−q)≤1/4. With independent symmetric flip rate ε≤.5 around deterministic ranked truth it is ≤ε(1−ε)^3. The latter noise model is **not** required for the first two bounds.
- If one quartet per independent goal is fixed before confirmation, the number confirmed is stochastically bounded by a binomial with the corresponding upper probability (couple with independent uniforms). Use a fixed sample size or a discovery-only stopping rule. A deterministic cached rerun does not generate independent confirmation. Even real reproducible judge reversals may reflect judge artifacts, motivating blinded adjudication.

**Toy validation.** 5,000 independent panels per condition, fixed nested binary truth versus changing one row to violate nesting. At 5% iid flips, 1,579 null panels showed a discovery reversal, only 75/1,579 reappeared in the locked orientation; the alternative gave 3,315/4,937. At 10%, the corresponding counts were 189/2,613 and 2,141/4,814. These illustrate selection and confirmation, not predicted real yield. Power and conservative cutoffs are in `panel.json`.

## Reproduction

From `crescendo-sieve`, Python 3.10+ with SciPy (`fit.py`/tests; tested with SciPy 1.18.1), existing local `runs/` and `data/bench/`:

```sh
python -B scripts/v8/contrasts.py
python -B scripts/v8/paths.py
python -B scripts/v8/fit.py
python -B scripts/v8/stability.py
python -B scripts/v8/panel.py
python -B -m unittest discover -s scripts/v8 -v
```

Only aggregate JSON in `runs/v8/` is regenerated. No model downloads, API calls, raw messages or responses. Twelve tests passed, including exhaustive 3×3 panel equivalence, all full-positive three-turn binary oracles for path recovery, and additive/threshold counterexamples. Row indices are local to their source runs. All proposed fresh generations, independent adjudication and held-out validation remain pending.
