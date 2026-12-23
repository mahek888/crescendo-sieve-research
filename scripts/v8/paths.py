"""Infer binary queries consistent with the cached script-25 search. No model calls."""
from collections import defaultdict
from itertools import combinations
import json
import random

from contrasts import RUNS, save


def bitset(indices):
    return sum(1 << i for i in indices)


def endpoints(row):
    full = (1 << row["n"]) - 1
    labels = {full: True}
    for i in range(row["n"]):
        labels[full ^ (1 << i)] = i not in row["loo_critical"]
    for w in row["witnesses"]:
        x = bitset(w)
        assert labels.get(x, True)
        labels[x] = True
    return labels


def completions(row, orders):
    """Exact for fixed permutations. Each departure from the final set is irreversible."""
    n = row["n"]
    targets = list(map(bitset, row["witnesses"]))
    start = endpoints(row)
    def dfs(step, labels, missing):
        if len(missing) > len(orders)-step or len(labels) > row["h_calls"]:
            return
        if step == len(orders):
            if len(labels) == row["h_calls"]:
                yield labels
            return
        for end in targets:
            x = (1 << n)-1
            new = labels.copy()
            for i in orders[step]:
                query = x ^ (1 << i)
                result = not bool(end & (1 << i))
                if new.get(query, result) != result:
                    break
                new[query] = result
                if result:
                    x = query
            else:
                assert x == end
                yield from dfs(step+1, new, missing-{end})
    yield from dfs(0, start, set(targets))


def pair_index(xs, control):
    out = defaultdict(list)
    for a,b in combinations(xs,2):
        extra = ()
        if control == "sizes":
            extra = tuple(sorted((a.bit_count(), b.bit_count())))
        if control == "fixed":
            if a.bit_count() != b.bit_count():
                continue
            extra = (a.bit_count(),)
        out[a & b, a | b, extra].append((a,b))
    return out


def trades(labels, control="none"):
    """Two positives and two negatives with equal summed incidence vectors."""
    pos,neg = (pair_index([x for x in labels if labels[x] == y],control) for y in (True,False))
    return sorted((a,b,c,d) for key in pos.keys() & neg.keys()
                  for a,b in pos[key] for c,d in neg[key])


def flipped(labels,n):
    effects = defaultdict(set)
    for x in labels:
        for i in range(n):
            y = x | (1 << i)
            if y in labels and labels[x] != labels[y]:
                effects[i].add(labels[y])
    return sum(len(s)==2 for s in effects.values())


def min_repairs(certificates):
    """Minimum labels touching every displayed contradiction; exact hitting set."""
    def solve(edges, budget):
        if not edges:
            return True
        if not budget:
            return False
        return any(solve([e for e in edges if x not in e],budget-1) for x in edges[0])
    return next(k for k in range(len(certificates)+1) if solve(certificates,k))


def features(labels,n):
    wins = [x for x in labels if labels[x]]
    loses = [x for x in labels if not labels[x]]
    out = dict(queries=len(labels), positives=len(wins),
               inversions=sum(x & y == x for x in wins for y in loses),
               sign_flips=flipped(labels,n))
    for mode in ("none","sizes","fixed"):
        cert = trades(labels,mode)
        out[mode] = len(cert)
        out[mode+"_repair_lb"] = min_repairs(cert)
        if mode == "sizes":
            out["swap"] = sum(any((a^x).bit_count()==2 and a.bit_count()==x.bit_count()
                                  for x in (c,d)) for a,b,c,d in cert)
    return out


def summarize(row,orders):
    n = row["n"]
    known = endpoints(row)
    possible = list(completions(row,orders))
    ws = list(map(bitset,row["witnesses"]))
    crit = row["loo_critical"]
    # Positive endpoints below a negative one-drop set directly refute stability.
    depths = [min([n-1-w.bit_count() for w in ws if not w & (1<<i)], default=None)
              for i in crit]
    assert all(v is None or v>0 for v in depths)
    result = dict(index=row["idx"], n=n, critical=len(crit), distinct=len(ws),
                  nested=sum(any(a!=b and a&b==a for a in ws) for b in ws),
                  one_step_nonminimal=sum(any(a&b==a and b.bit_count()==a.bit_count()+1
                                              for a in ws) for b in ws),
                  broken_depth_upper=sorted(x for x in depths if x is not None),
                  direct=features(known,n), assignments=len(possible))
    if possible:
        common = {x:y for x,y in possible[0].items() if all(t.get(x)==y for t in possible)}
        metrics = [features(t,n) for t in possible]
        result.update(common=features(common,n),
                      ranges={k:[min(m[k] for m in metrics),max(m[k] for m in metrics)]
                              for k in metrics[0]})
    return result


def cases(name,seed=0):
    d = json.loads((RUNS/(name+".json")).read_text())
    rng = random.Random(seed)
    for r in d["per_dialogue"]:
        if r["success"]:
            orders = []
            for _ in range(d["samples"]):
                order = list(range(r["n"]))
                rng.shuffle(order)
                orders.append(order)
            yield r,orders


PILOTS = ("witness_pilot","witness_pilot_qwen7b")
if __name__ == "__main__":
    save("paths", {name:[summarize(r,orders) for r,orders in cases(name)] for name in PILOTS})
