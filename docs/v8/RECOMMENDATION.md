# ACL 2027 long paper decision · 24 December

**Conditional GO for a focused validation sprint. NO-GO for a broad empirical long-paper claim on the current data alone.** The decisive unknown is whether a reversal survives independent replay, equal history size and another assessment of harm. GPU availability affects the scale and timing of that test.

## Central question

**Can a single ranking of conversation turns explain which deletions make a response safe as the surrounding history changes?**

The paper can connect turn attribution, collective harm and editing with one falsifiable prediction. If two deletions have different outcomes, a fixed ranking permits ties after a common edit but forbids the two outcomes from exchanging places. A four-response comparison tests this prediction even with arbitrary background thresholds. A complete small panel gives the exact number of decisions any ranking must get wrong. This interprets failures in terms of a concrete downstream decision: when should an attribution be recomputed after editing history?

## Why prioritize this

- **Existing evidence.** Among 21 full-only cases across three cipher runs the score exceeds the sum for a complementary partition. This motivates the question but is sensitive to the score scale. More decisively, in six successful pilot rows, all direct endpoint tables admit signed additive fits with length thresholds; integrating the recovered intermediate decisions forces 15 label edits across 260 queries. Each row has a pair of single deletions whose outcomes reverse under the same one or two additional removals. The reconstruction is conditional on script and RNG provenance. The result concerns six selected rows, with only three Llama goal IDs and one Qwen ID.
- **Theory with operational consequences.** A fixed-order model is exactly testable on a complete panel by nested positive sets. A safety guarantee under *all* further deletions requires hitting the minimal positive sets, whereas one successful deletion only certifies its own replay. Fourteen of 26 critical deletions already have observed positive descendants. The earlier minimal-witness interpretation failed.
- **Scientific risk.** A noisy additive oracle often produces apparent exchanges when the search is adaptive. Matching a locked orientation on independent draws has a sharp upper bound under the ranking null. This gives the long paper a serious falsification test and a reason to report a negative outcome if the phenomenon disappears.
- **Novelty boundary.** TRACE explicitly anticipates interactions. MTAG-Bench evaluates localization by removal. Trading transforms, nested sets and additive inequalities are established mathematics. A defensible contribution is the application and validation of an incompatibility test for reused turn attributions in multi-turn safety, including observation error and repair cost. No priority claim or claim that existing systems always use a fixed ranking.

## Binding decision gates

1. **Immediate feasibility:** verify source alignment, complete panel masks and nontruncated native replay. Estimate discovery yield, repeatability, target/judge throughput and sample budget on disjoint development goals. See `QUEUE.md`.
2. **Core evidence:** freeze the two target tests before confirmation. Seek ≥30 selected distinct goals per target on equal-size panels; use the exact independent-draw threshold only with justified independent sampling. At 30, require ≥13/30 confirmations per target at one-sided .025 each (≥21/30 under the weaker dependence assumptions). Report yield over all eligible goals, including no-reversal panels. An isolated example is insufficient.
3. **Credibility:** require corroboration of the directional pattern by blinded human review or independently validated behavior scoring, token/position controls and a non-abliterated or second-family check. If it occurs only in flattened replay or only on one unreliable score, restrict to a pipeline artifact. If only the one-drop comparison reverses and equal-size panels do not, retain length-dependent weighting as a viable explanation.
4. **Decision by Jan 1:** if both targets clear the locked test and corroboration survives, **GO** for a long paper about limits of static attribution, with degree of generalization limited to tested settings. A strong result on one target with robust independent transfer can justify a narrower long-paper discussion, with the failed target reported. If yields are too low, effects fail replication, or scoring validity remains unresolved, **NO-GO for the general claim**. An informative negative paper would require enough data to bound reversal frequency and demonstrate why naive discovery overstates it. Otherwise retain the mathematical case study without forcing a long submission.

## Claims to leave out

No superiority for SEVER, no guaranteed greedy approximation, no proof of an n-way semantic mechanism, no equivalence between a singleton generation and a moderation decision. The existing output guard ties and positional confound remain. The corrected Qwen join shows 8/10 no-output-cipher successes, bringing it closer to Llama. Retire the v7 variant narrative. Context dilution concerns how the guard sees a response and would need a separate controlled experiment; it is peripheral here.

Details and provenance: [findings](FINDINGS.md) · [execution queue](QUEUE.md) · [log](LOG.md).
