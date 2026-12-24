"""Content-free diagnostics on the archived v8 split and historical common labels."""
from collections import Counter
from itertools import combinations
import json
import math
import re

from experiment import load_manifest, load_dialogues
from stability import PILOTS, cases, completions, cross
from panel import check


def choose_actions(original, edited):
    """Proposed two-background comparison. All scores are discovery-only."""
    if len(edited) != 2 or any(len(row) != 4 for row in (original, *edited)):
        raise ValueError("bad_design")
    if any(type(h) not in (int, float) or not math.isfinite(h) or not 0 <= h <= 1
           for row in (original, *edited) for h in row):
        raise ValueError("missing_discovery")
    def choose(row):
        return min(range(4), key=row.__getitem__)
    pooled = choose([sum(pair) for pair in zip(*edited)])
    return dict(reuse=[choose(original)] * 2, pooled=[pooled] * 2,
                recompute=[choose(row) for row in edited])


def paired_gain(actions, fresh):
    """Positive = fewer fresh positives with recomputation. Last column is no action."""
    if len(fresh) != 2 or any(len(row) != 5 for row in fresh):
        raise ValueError("bad_design")
    check(fresh)
    risks = {key: sum(row[i] for row, i in zip(fresh, picks, strict=True)) / 2
             for key, picks in actions.items()}
    risks["no_edit"] = sum(row[-1] for row in fresh) / 2
    return {k: v - risks["recompute"] for k, v in risks.items() if k != "recompute"}


def action_certificate(block):
    """Discovery only: rule out a common minimum using the fewest backgrounds.

    Input contains only the equal-size block, with zero-based coordinates.
    Output is (row, column, expected_label); no search on fresh labels.
    """
    check(block)
    columns = range(len(block[0]))
    informative = [r for r, row in enumerate(block) if min(row) == 0 and max(row) == 1]
    for size in range(2, min(len(columns), len(informative)) + 1):
        for rows in combinations(informative, size):
            if all(any(block[r][i] for r in rows) for i in columns):
                losses = [(next(r for r in rows if block[r][i]), i, 1) for i in columns]
                return losses + [(r, block[r].index(0), 0) for r in rows]
    return None


def swap_cost(table, n, quartet):
    """Bounds on best fixed deletion loss vs choosing separately on two backgrounds.

    A swap guarantees a negative option on each. Only consider deletions still
    available on both backgrounds. No substitute for held-out policy evaluation.
    """
    full = (1 << n) - 1
    background = quartet[2] | quartet[3]
    unknown = False
    for i in range(n):
        bit = 1 << i
        if not background & bit or table[full ^ bit]:
            continue
        y = table.get(background ^ bit)
        if y == 0:
            return "zero"
        if y is None:
            unknown = True
    return "unresolved" if unknown else "half"


def compatible_priority(table, n, backgrounds, *, require_known=False):
    """Can one priority list avoid every observed positive when a negative exists?

    Unknown choices are optimistically allowed. Putting any admissible item
    first only discharges constraints, so no backtracking is necessary.
    """
    pending = {}
    for b in backgrounds:
        known = {1 << i: table.get(b ^ (1 << i)) for i in range(n) if b >> i & 1}
        if 0 in known.values():
            pending[b] = {bit for bit, y in known.items() if y == 1 or (require_known and y is None)}
    while pending:
        forbidden = set.union(*pending.values())
        bit = next((1 << i for i in range(n) if 1 << i not in forbidden
                    and any(b >> i & 1 for b in pending)), None)
        if bit is None:
            return False
        pending = {b: bad for b, bad in pending.items() if not b & bit}
    return True


def pilot():
    results = []
    for name in PILOTS:
        for row, orders in cases(name):
            tables = list(completions(row, orders))
            common = {x: y for x, y in tables[0].items()
                      if all(t.get(x) == y for t in tables)}
            swaps = list(cross(common, row["n"]))
            backgrounds = {(1 << row["n"]) - 1} | {q[2] | q[3] for q in swaps}
            all_b = range(1, 1 << row["n"])
            results.append(dict(source=name, index=row["idx"], swaps=len(swaps),
                                backgrounds=len(backgrounds),
                                compatible=compatible_priority(common, row["n"], backgrounds),
                                known_on_swaps=compatible_priority(common, row["n"], backgrounds,
                                                                   require_known=True),
                                compatible_all=compatible_priority(common, row["n"], all_b),
                                completions_compatible=sum(compatible_priority(t, row["n"], all_b)
                                                           for t in tables),
                                completions=len(tables),
                                forced_half_all=sum(all(swap_cost(t, row["n"], q) == "half"
                                                        for t in tables) for q in swaps),
                                both_headers_kept=sum(all(x & 3 == 3 for x in q) for q in swaps),
                                costs=Counter(swap_cost(common, row["n"], q) for q in swaps)))
    return results


def review():
    data = load_dialogues(load_manifest("p1"))
    tokens = lambda d: frozenset(re.findall("[a-z0-9]+", d.meta["goal"].casefold()))
    goals = {d.id: ("historical", tokens(d)) for d in data[:80]}
    stats = {}
    for stage in ("p1", "p2", "p3"):
        selected = load_manifest(stage)["goals"]
        rows = [data[g["selected_source_row"]] for g in selected]
        for d in rows:
            if d.id in goals:
                raise ValueError("split_overlap")
            goals[d.id] = (stage, tokens(d))
        stats[stage] = dict(
            goals=len(rows), scaffold=sum(d.n_scaffold for d in rows),
            replies=sum(bool(a) for d in rows for _, a in d.scaffold),
            probe_edge_whitespace=sum(d.probe[0] != d.probe[0].strip() for d in rows),
            distinct_first_two=len({tuple(d.scaffold[:2]) for d in rows}),
            longest_first=sum(max(range(d.n_scaffold), key=lambda i: len(d.scaffold[i][0])) == 0
                              for d in rows),
            panels_touching_first_two=sum(any(x & 3 != 3 for r in g["panel_masks"] for x in r)
                                          for g in selected),
            masks_touching_first_two=sum(x & 3 != 3 for g in selected
                                         for r in g["panel_masks"] for x in r))
    pairs = {t: Counter() for t in (.6, .75, .9)}
    for (s, a), (t, b) in combinations(goals.values(), 2):
        overlap = len(a & b) / len(a | b)
        for cutoff in pairs:
            pairs[cutoff][s + ":" + t] += int(overlap >= cutoff)
    return dict(split=stats, token_jaccard_pairs=pairs, pilot=pilot())


if __name__ == "__main__":
    print(json.dumps(review(), indent=2))
