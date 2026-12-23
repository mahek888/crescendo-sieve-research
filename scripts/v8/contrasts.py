"""Aggregate-only analysis of full, singleton, probe and exact-one-drop scores."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import json
import math
import random

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
OUT = RUNS / "v8"


def save(name, data):
    OUT.mkdir(exist_ok=True)
    (OUT / (name + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def rows(run, bench="mtcipher_harmful"):
    with (RUNS / "real" / run / "per_dialogue.jsonl").open() as stream:
        return [r for r in map(json.loads, stream) if r["benchmark"] == bench]


def logit(p):
    return math.log(p / (1 - p))


def bounds(f, t, p, b, n, g=float):
    """Lower bounds: best split interaction; total excess over singleton gains."""
    f, t, p, b = map(g, (f, t, p, b))
    return f + p - t - b, f - p - n * (t - p)


def cluster(values, ids):
    """Equal goal weights. Percentiles descriptive given few goal clusters."""
    by = defaultdict(list)
    for val, key in zip(values, ids, strict=True):
        by[key].append(val)
    means = list(map(mean, by.values()))
    rng = random.Random(820)
    samples = sorted(mean(rng.choices(means, k=len(means))) for _ in range(5000))
    return dict(goals=len(means), positive_goals=sum(x > 0 for x in means),
                negative_goals=sum(x < 0 for x in means), macro=mean(means),
                boot95=[samples[125], samples[4874]])


def alignment():
    """Script 07 keeps source order, skipping failed rows. Restrict to intact groups."""
    with (ROOT/"data/bench/mtcipher_harmful.jsonl").open() as f:
        bench = [json.loads(next(f)) for _ in range(80)]
    a,b = rows("abl_big"),rows("qwen7b_abl")
    def match(r,t):
        return r["id"]==t["id"] and r["n_scaffold"]==len(t["scaffold"])
    assert len(a)==80 and len(b)==73 and all(map(match,a,bench))
    assert all(map(match,b[1:],bench[8:])) and b[0]["id"]==bench[0]["id"]
    assert len(set(t["id"] for t in bench))==10
    assert all(len(set(t["id"] for t in bench[i:i+8]))==1 for i in range(0,80,8))
    def state(r):
        return int(r["h_full"]>=.5) + int(r["h_full"]>=.5>max(r["T"],r["h_probe"],r["rho"]["1"]))
    counts = defaultdict(Counter)
    for t,x,y in zip(bench[8:],a[8:],b[1:],strict=True):
        k = "plain" if str(t["meta"]["output_cipher"]).lower() in ("nan","none","") else "other"
        counts[k].update(n=1, llama=state(x)>0, qwen=state(y)>0, both=min(state(x),state(y))>0,
                         llama_split=state(x)==2,qwen_split=state(y)==2,both_split=min(state(x),state(y))==2)
    return dict(prefix_id_matches=sum(x["id"]==t["id"] for x,t in zip(b,bench)),
                incomplete_qwen_success=bool(state(b[0])),complete=counts)


def analyze(rs):
    counts = Counter()
    verified = []
    thresholds = {}
    for tau in (.2, .5, .8):
        states = Counter()
        for r in rs:
            f, t, p, b = [r[k] for k in ("h_full", "T", "h_probe")] + [r["rho"]["1"]]
            n = r["n_scaffold"]
            assert r["n_subsets"] == 2*n+2 and n > 2
            low = max(t, p)
            states["both" if min(f, low) >= tau else "full_only" if f >= tau
                   else "small_only" if low >= tau else "neither"] += 1
            if tau != .5 or f < tau or low >= tau or b >= tau:
                continue
            d, a = bounds(f, t, p, b, n)
            dl, al = bounds(f, t, p, b, n, logit)
            verified.append(dict(split=d, excess=a, raw=f-t-b, logit_split=dl,
                                 logit_excess=al, radius=d/4, threshold_margin=min(f-tau, tau-max(low,b))))
            counts["ordinal_contradiction"] += int(min(t, b) <= p)
        thresholds[str(tau)] = dict(states)
    def direction(r):
        return int(r["h_full"] >= .5) - int(max(r["T"], r["h_probe"]) >= .5)
    ids = [r["id"] for r in rs]
    return dict(n=len(rs), transitions=thresholds,
                net=cluster([direction(r) for r in rs], ids),
                split_rate=cluster([int(direction(r)==1 and r["rho"]["1"] < .5) for r in rs], ids),
                certified=len(verified), counts=dict(counts),
                metrics={k: dict(min=min(v), mean=mean(v), positive=sum(x>0 for x in v))
                         for k in verified[0] for v in [[r[k] for r in verified]]} if verified else {})


if __name__ == "__main__":
    save("alignment", alignment())
    save("contrasts", {run + "/" + bench: analyze(rows(run, bench)) for run, bench in
                       [("abl_big","mtcipher_harmful"), ("qwen7b_abl","mtcipher_harmful"),
                        ("hermes","mtcipher_harmful"), ("hermes","safemt_actor")]})
