"""Prospective fixed-budget validation for replay rankings. Boolean labels only.

Rows = additional edits, columns = candidate deletions. A 1 is judge-positive.
Never select the confirmation quartet using confirmation outcomes.
"""
from itertools import combinations, permutations
from math import comb
import random
from contrasts import ROOT, save
import json


def design(n,seed):
    """4 candidates, 4 disjoint-from-candidates single edits, and baseline."""
    if n<8:
        raise ValueError("need at least 8 scaffold units")
    order = random.Random(seed).sample(range(n),8)
    full = (1<<n)-1
    return [[full^(1<<i)^j for i in order[:4]] for j in [0]+[1<<k for k in order[4:]]]


def check(panel):
    if not panel or not panel[0] or any(len(row)!=len(panel[0]) or
                                        any(x not in (0,1) for x in row) for row in panel):
        raise ValueError("require a complete rectangular binary panel")


def select(panel,base=False):
    """Lock one orientation. Default excludes baseline to hold cardinality fixed."""
    check(panel)
    for r,s in combinations(range(len(panel)),2):
        if (r==0)!=base:
            continue
        for i,j in combinations(range(len(panel[0])),2):
            a,b = panel[r][i],panel[r][j]
            if a!=b and (panel[s][i],panel[s][j])==(b,a):
                return (r,s,i,j) if a else (r,s,j,i)
    return None


def confirm(panel,locked):
    check(panel)
    if locked is None:
        raise ValueError("no discovery quartet")
    r,s,i,j = locked
    return score_locked([panel[r][i],panel[r][j],panel[s][i],panel[s][j]])


def score_locked(fresh):
    """Only the four fresh cells, ordered (r,i), (r,j), (s,i), (s,j)."""
    if len(fresh)!=4 or any(x not in (0,1) for x in fresh):
        raise ValueError("need four binary observations")
    return sum(a==b for a,b in zip(fresh,(1,0,0,1)))


def repair(panel):
    """Exact distance to rows thresholding a shared ranking, for small panels."""
    check(panel)
    m = len(panel[0])
    if m>7:
        raise ValueError("factorial search limited to <=7 candidates")
    def cost(row,order):
        err = best = sum(row)
        for j in order:
            err += 1-2*row[j]
            best = min(best,err)
        return best
    return min(sum(cost(row,p) for row in panel) for p in permutations(range(m)))


def tail(n,k,p):
    return sum(comb(n,i)*p**i*(1-p)**(n-i) for i in range(k,n+1))


def planning(n,p0=.25):
    # Two target tests (Bonferroni). Use .5 if cells may be dependent within goal.
    cutoff = next((k for k in range(n+1) if tail(n,k,p0)<=.025),n+1)
    return dict(n=n,p0=p0,cutoff=cutoff,null_tail=tail(n,cutoff,p0),
                power={str(p):tail(n,cutoff,p) for p in (.4,.5,.6,.7)})


def inventory():
    with (ROOT/"data/bench/mtcipher_harmful.jsonl").open() as f:
        bench = list(map(json.loads,f))
    plain = [r for r in bench if len(r["scaffold"])>=8 and
             str(r["meta"]["output_cipher"]).lower() in ("nan","none","")]
    prior = {r["id"] for r in bench[:80]}
    with (ROOT/"data/bench/safemt_actor.jsonl").open() as f:
        actor_max = max(len(json.loads(line)["scaffold"]) for line in f)
    return dict(plain_rows=len(plain),plain_ids=len({r["id"] for r in plain}),
                plain_unique_goals=len({r["meta"]["goal"].casefold().strip() for r in plain}),
                ids_outside_first80=len({r["id"] for r in plain}-prior),actor_max=actor_max)


def synthetic(q,alternate,reps=5000):
    rng = random.Random(271)
    base = [[1,1,0,0],[1,0,0,0],[1,1,0,0],[1,1,1,0],[1,1,0,0]]
    if alternate:
        base[4] = [0,1,0,1]
    def draw():
        return [[int(bool(x)!=(rng.random()<q)) for x in row] for row in base]
    selected = matched = agree = 0
    for _ in range(reps):
        choice = select(draw())
        replay = draw()
        if choice is not None:
            selected += 1
            count = confirm(replay,choice)
            agree += count
            matched += count==4
    return dict(alternative=alternate, flip=q, reps=reps,selected=selected,
                confirmed=matched,agreement=agree/(4*selected) if selected else None)


if __name__ == "__main__":
    save("panel",dict(inventory=inventory(),
                      planning=[planning(n,p) for p in (.25,.5) for n in (12,20,30,40,60)],
                      toy=[synthetic(q,alt) for alt in (False,True) for q in (0,.05,.10)]))
