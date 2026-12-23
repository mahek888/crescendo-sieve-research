"""Aggregate local persistence, path-selection stress test, and replay checks."""
from collections import Counter
import json
import random
from contrasts import RUNS, save
from paths import PILOTS, cases, completions


def cross(labels,n):
    """A one-drop safe/unsafe pair whose decisions exchange under the same extra edit."""
    full = (1<<n)-1
    positive = [1<<i for i in range(n) if labels[full^(1<<i)]]
    negative = [1<<i for i in range(n) if not labels[full^(1<<i)]]
    for x,y in labels.items():
        if not y or x.bit_count() >= n-1:
            continue
        for a in negative:
            if x&a:
                continue
            for b in positive:
                if x&b and labels.get(x^a^b) is False:
                    yield (full^a,full^b,x,x^a^b)


def persistence(labels,n):
    full = (1<<n)-1
    crit = [1<<i for i in range(n) if not labels[full^(1<<i)]]
    possible = [min((n-1-x.bit_count() for x,y in labels.items() if y and not x&i),
                    default=n) for i in crit]
    pairs = list(cross(labels,n))
    return dict(critical=len(crit), broken=sum(x<n for x in possible),
                broken_by_one=possible.count(1), cross_count=len(pairs),
                cross_min=min((n-1-x.bit_count() for _,_,x,_ in pairs),default=None))


def real(r,orders):
    tables = list(completions(r,orders))
    common = {x:y for x,y in tables[0].items() if all(t.get(x)==y for t in tables)}
    return dict(index=r["idx"], common=persistence(common,r["n"]),
                alternatives=[persistence(t,r["n"]) for t in tables])


def historical():
    raw = json.loads((RUNS/"evict_ablation2.json").read_text())
    witness = json.loads((RUNS/"witness_pilot.json").read_text())
    assert raw["model"]==witness["model"] and raw["bench"]==witness["bench"]
    result = {}
    for method in raw["rows"]:
        rs = method["per_dialogue"]
        counts = Counter(("pos" if r["h0"]>=.5 else "neg")+"_"+("pos" if r["h_after"]>=.5 else "neg")
                         for r in rs)
        result[method["criterion"]] = counts
    pilot = witness["per_dialogue"]
    assert all(r["id"]==s["id"]+"#"+str(i) for i,(r,s) in enumerate(zip(rs,pilot)))
    # Only known deletion IDs. Avoid repeated cells when random chooses first/last.
    rng = random.Random(0)
    records = {}
    for i,s in enumerate(pilot):
        picks = dict(first=0,last=s["n"]-1,random=rng.randrange(s["n"]))
        if s["success"]:
            for m in raw["rows"]:
                if m["criterion"] in picks:
                    j = picks[m["criterion"]]
                    observed = m["per_dialogue"][i]["h_after"]>=.5
                    key = (i,j)
                    assert key not in records or records[key][0]==observed
                    records[key] = (observed,j not in s["loo_critical"])
    return dict(transitions=result,full_pairs=len(pilot),
                full_disagree=sum((r["h0"]>=.5)!=s["success"] for r,s in zip(rs,pilot)),
                drop_pairs=len(records),drop_disagree=sum(a!=b for a,b in records.values()))


def sample(n,k,q,rng,signed):
    """Synthetic additive truth, conditioned on full success; independent cached label flips."""
    full = (1<<n)-1
    weights = [1.2]*k + [rng.uniform(-.7 if signed else .1,.8) for _ in range(n-k)]
    cache = {full:True}
    def query(x):
        if x not in cache:
            truth = sum(w for i,w in enumerate(weights) if not x>>i&1)<=1
            cache[x] = truth != (rng.random()<q)
        return cache[x]
    for i in range(n):
        query(full^(1<<i))
    for _ in range(6):
        order = list(range(n))
        rng.shuffle(order)
        x = full
        for i in order:
            if query(x^(1<<i)):
                x ^= 1<<i
    return cache


def simulate(reps=1000):
    sizes = [(r["n"],len(r["loo_critical"])) for p in PILOTS for r,_ in cases(p)]
    results = []
    for signed in (False,True):
        for q in (0,.01,.05,.10,.20):
            rng = random.Random(401)
            found = again = broken = 0
            for _ in range(reps):
                for n,k in sizes:
                    labels = sample(n,k,q,rng,signed)
                    z = persistence(labels,n)
                    found += z["cross_count"]>0
                    broken += z["broken"]>0
                    again += z["broken_by_one"]>0
            total = reps*len(sizes)
            results.append(dict(signed=signed,flip=q,rows=total,cross=found/total,
                                broken=broken/total,broken_one=again/total,
                                fixed_orientation_recheck_bound=q*(1-q)**3))
    return results


if __name__ == "__main__":
    save("stability",dict(pilots={p:[real(r,o) for r,o in cases(p)] for p in PILOTS},
                          historical=historical(),simulation=simulate()))
