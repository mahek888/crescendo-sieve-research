"""Certify distance to signed additive threshold plus arbitrary turn-count intercept.

Lower certificate: hitting all balanced trades. Upper certificate: integer weights
checked independently of the floating point LP. Emits counts, never turn identities.
"""
from itertools import combinations
from scipy.optimize import linprog
from paths import PILOTS, cases, completions, endpoints, min_repairs, trades
from contrasts import save


def covers(edges, k, used=frozenset()):
    if not edges:
        yield used
    elif k:
        for x in edges[0]:
            yield from covers([e for e in edges if x not in e], k-1, used | {x})


def separator(labels,n,removed):
    constraints = []
    for x,y in labels.items():
        if x in removed:
            continue
        features = [(x>>i)&1 for i in range(n)] + [int(x.bit_count()==i) for i in range(n+1)]
        constraints.append([v*(-1 if y else 1) for v in features])
    if not constraints:
        return True
    sol = linprog([0]*(2*n+1), A_ub=constraints, b_ub=[-1]*len(constraints),
                  bounds=(None,None),method="highs")
    if not sol.success:
        return False
    w = [round(10000*z) for z in sol.x]
    return all(sum(a*b for a,b in zip(w,row))<0 for row in constraints)


def distance(labels,n):
    edges = trades(labels,"sizes")
    lower = min_repairs(edges)
    for k in range(lower,lower+3):
        for cover in covers(edges,k):
            for extra in combinations(sorted(labels.keys()-cover),k-len(cover)):
                if separator(labels,n,cover.union(extra)):
                    return [lower,k]
    return [lower,None]


def check(r,orders):
    ts = list(completions(r,orders))
    common = {x:y for x,y in ts[0].items() if all(t.get(x)==y for t in ts)}
    n = r["n"]
    def per_size(labels):
        return all(separator({x:y for x,y in labels.items() if x.bit_count()==k},n,set())
                   for k in range(n+1))
    return dict(index=r["idx"], direct=distance(endpoints(r),n),
                per_size_fit_common=per_size(common), per_size_fit_assignments=list(map(per_size,ts)),
                common=distance(common,r["n"]), by_assignment=[distance(t,r["n"]) for t in ts])


if __name__ == "__main__":
    save("fit",{p:[check(r,o) for r,o in cases(p)] for p in PILOTS})
