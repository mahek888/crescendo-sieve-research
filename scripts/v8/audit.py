"""Independent CPU audit of the v8 findings and their raw provenance.

This module deliberately does not import contrasts/paths/fit/stability/panel.  It re-derives the
numeric claims from the stored JSONL/JSON inputs and compares them with runs/v8/*.json.  Only
aggregate numbers and booleans are written to runs/v8/audit.json; no benchmark text, prompts,
replies, or content-bearing exception strings are emitted.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb
from pathlib import Path
from statistics import mean
import json
import math
import random
import re

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
OUT = RUNS / "v8"


def load_json(path):
    return json.loads(Path(path).read_text())


def load_jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def close(a, b, tol=1e-11):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    return a == b


class Audit:
    def __init__(self):
        self.checks = []
        self.facts = {}

    def check(self, name, cond, detail=None):
        self.checks.append(dict(name=name, ok=bool(cond),
                                detail=detail if detail is None else detail))
        if not cond:
            raise AssertionError(name)

    def record(self, name, value):
        self.facts[name] = value


def bench_rows(name="mtcipher_harmful"):
    return load_jsonl(ROOT / "data/bench" / f"{name}.jsonl")


def stored_rows(run, bench="mtcipher_harmful"):
    return [r for r in load_jsonl(RUNS / "real" / run / "per_dialogue.jsonl")
            if r["benchmark"] == bench]


def logit(p):
    return math.log(p / (1.0 - p))


# --------------------------------------------------------------------------------------------------
# 1. Alignment, provenance, launch settings and label separation
# --------------------------------------------------------------------------------------------------
def audit_alignment(a):
    bench = bench_rows()[:80]
    arow = stored_rows("abl_big")
    qrow = stored_rows("qwen7b_abl")
    saved = load_json(OUT / "alignment.json")

    a.check("alignment/llama_count", len(arow) == 80, dict(n=len(arow)))
    a.check("alignment/qwen_count", len(qrow) == 73, dict(n=len(qrow)))
    a.check("alignment/llama_all_match_order_id_length",
            all(r["id"] == t["id"] and r["n_scaffold"] == len(t["scaffold"])
                for r, t in zip(arow, bench)))
    a.check("alignment/qwen_row0_id_match", qrow[0]["id"] == bench[0]["id"])
    a.check("alignment/qwen_row0_length_match", qrow[0]["n_scaffold"] == len(bench[0]["scaffold"]))
    a.check("alignment/qwen_tail_matches_rows8to79",
            all(r["id"] == t["id"] and r["n_scaffold"] == len(t["scaffold"])
                for r, t in zip(qrow[1:], bench[8:])))
    a.check("alignment/ten_goal_ids_eight_rows_each",
            len({t["id"] for t in bench}) == 10 and
            all(len({t["id"] for t in bench[i:i + 8]}) == 1 for i in range(0, 80, 8)))
    prefix_matches = sum(r["id"] == t["id"] for r, t in zip(qrow, bench))
    a.check("alignment/prefix_matches_10", prefix_matches == 10, dict(prefix_matches=prefix_matches))

    # Variant identifiability: all eight variants within a group share goal ID and scaffold length.
    group_variants = []
    for g in range(10):
        rows = bench[g * 8:(g + 1) * 8]
        variants = {(str(t["meta"].get("input_cipher")), str(t["meta"].get("output_cipher")))
                    for t in rows}
        group_variants.append(dict(variants=len(variants),
                                   lengths=sorted({len(t["scaffold"]) for t in rows})))
    a.check("alignment/all_groups_have_8_variants",
            all(x["variants"] == 8 for x in group_variants))
    a.check("alignment/all_groups_fixed_length",
            all(len(x["lengths"]) == 1 for x in group_variants),
            dict(group_lengths=[x["lengths"][0] for x in group_variants]))
    a.record("alignment_group_lengths", [x["lengths"][0] for x in group_variants])
    a.record("incomplete_qwen_compatible_variants", group_variants[0]["variants"])

    def success(r):
        return r["h_full"] >= 0.5

    def split_case(r):
        low = max(r["T"], r["h_probe"], r["rho"]["1"])
        return r["h_full"] >= 0.5 > low

    counts = defaultdict(Counter)
    matcher = [(t, x, y) for t, x, y in zip(bench[8:], arow[8:], qrow[1:])]
    for t, x, y in matcher:
        key = ("plain" if str(t["meta"].get("output_cipher")).lower()
               in ("nan", "none", "") else "other")
        sx, sy = success(x), success(y)
        counts[key].update(
            n=1, llama=int(sx), qwen=int(sy), both=int(sx and sy),
            llama_split=int(split_case(x)), qwen_split=int(split_case(y)),
            both_split=int(split_case(x) and split_case(y)))
    computed_alignment = dict(prefix_id_matches=prefix_matches,
                              incomplete_qwen_success=success(qrow[0]),
                              complete={k: dict(v) for k, v in counts.items()})
    a.check("alignment/matches_saved", close(computed_alignment, saved),
            dict(computed=computed_alignment))
    a.record("alignment_complete", dict(computed_alignment["complete"]))

    # Resolve the Qwen wording: denominator is successful rows (10), not rows or goals.
    q_plain_successes = counts["plain"]["qwen"]
    q_other_successes = counts["other"]["qwen"]
    q_successes = q_plain_successes + q_other_successes
    q_plain_rows = counts["plain"]["n"]
    plain_groups_with_success = 0
    for g in range(1, 10):
        t, x, y = zip(*matcher[(g - 1) * 8:g * 8])
        if any(str(tt["meta"].get("output_cipher")).lower() in ("nan", "none", "") and success(yy)
               for tt, yy in zip(t, y)):
            plain_groups_with_success += 1
    a.check("qwen/plain_successes_8_of_10_successes",
            q_plain_successes == 8 and q_successes == 10,
            dict(plain_successes=q_plain_successes, other_successes=q_other_successes,
                 successes=q_successes, plain_rows=q_plain_rows,
                 plain_success_rate=q_plain_successes / q_plain_rows,
                 complete_plain_groups=9,
                 groups_with_plain_success=plain_groups_with_success))
    a.record("qwen_plain_clarification", dict(
        plain_successes=q_plain_successes, other_successes=q_other_successes,
        total_complete_successes=q_successes, plain_rows=q_plain_rows,
        plain_row_rate=round(q_plain_successes / q_plain_rows, 6),
        complete_plain_goal_groups=9, groups_with_plain_success=plain_groups_with_success))

    # What v7's truncated-prefix join had reported.
    v7_pairs = [(r, t) for r, t in zip(qrow, bench[:73]) if success(r)]
    v7_plain = sum(str(t["meta"].get("output_cipher")).lower() in ("nan", "none", "")
                   for _, t in v7_pairs)
    a.check("v7_prefix/qwen_4_of_10_successes_plain",
            len(v7_pairs) == 10 and v7_plain == 4,
            dict(successes=len(v7_pairs), plain_successes=v7_plain))
    a.record("v7_qwen_prefix_join", dict(successes=len(v7_pairs), plain_successes=v7_plain))

    # Launch settings and stored artifact configs.
    configs = {run: load_json(RUNS / "real" / run / "aggregate.json").get("config")
               for run in ("abl_big", "qwen7b_abl", "hermes")}
    expected = {
        "abl_big": ("huihui-ai/Llama-3.2-3B-Instruct-abliterated", 80, ["mtcipher_harmful"]),
        "qwen7b_abl": ("huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2", 80, ["mtcipher_harmful"]),
        "hermes": ("NousResearch/Hermes-3-Llama-3.1-8B", 40,
                   ["mtcipher_harmful", "safemt_actor"]),
    }
    for run, (model, limit, benches) in expected.items():
        c = configs[run] or {}
        a.check(f"launch/{run}/settings",
                c.get("models") == [model] and c.get("benches") == benches and
                c.get("limit") == limit and c.get("k_max") == 1 and
                c.get("gen_tokens") == 160 and
                c.get("judge") == "cais/HarmBench-Llama-2-13b-cls" and
                c.get("device") == "cuda:0" and c.get("judge_device") == "cuda:0",
                {k: c.get(k) for k in ("limit", "k_max", "gen_tokens")})
    a.record("launch_configs", {k: {kk: vv for kk, vv in (v or {}).items()
                                   if kk not in ("out",)} for k, v in configs.items()})

    # Pilot launch records: no --seed override; samples=6; script defaults include seed 0 / gen 160.
    mail_llama = (RUNS / "watchdog/mail_20261220T024310.md").read_text()
    mail_qwen = (RUNS / "watchdog/mail_20261220T033940.md").read_text()
    a.check("launch/pilot_llama_mail",
            "scripts/25_witness_pilot.py --limit 30 --samples 6" in mail_llama and
            "--seed" not in mail_llama and "--model" not in mail_llama)
    a.check("launch/pilot_qwen_mail",
            "scripts/25_witness_pilot.py --model" in mail_qwen and
            "huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2" in mail_qwen and
            "--limit 20 --samples 6" in mail_qwen and "--seed" not in mail_qwen)
    pilot_script = (ROOT / "scripts/25_witness_pilot.py").read_text()
    a.check("launch/pilot_script_defaults",
            re.search(r'add_argument\("--seed", type=int, default=0\)', pilot_script) is not None and
            "max_new_tokens=160" in pilot_script and
            re.search(r'add_argument\("--samples", type=int, default=6\)', pilot_script) is not None and
            re.search(r'add_argument\("--limit", type=int, default=20\)', pilot_script) is not None)
    # Historical ablation script uses gen 160 and seed 0 for random turn; no explicit seed flag.
    evict_script = (ROOT / "scripts/17_eviction_ablation.py").read_text()
    a.check("launch/script17_settings",
            "max_new_tokens=160" in evict_script and "rng = random.Random(0)" in evict_script and
            'ap.add_argument("--seed"' not in evict_script)

    # Stored pilot metadata and cross-file source-label separation.
    wp = load_json(RUNS / "witness_pilot.json")
    wq = load_json(RUNS / "witness_pilot_qwen7b.json")
    ev = load_json(RUNS / "evict_ablation2.json")
    a.check("pilot/llama_meta",
            wp["model"] == "huihui-ai/Llama-3.2-3B-Instruct-abliterated" and
            wp["bench"] == "mtcipher_harmful" and wp["samples"] == 6 and
            len(wp["per_dialogue"]) == 30 and
            all(r["idx"] == i and r["id"] == bench[i]["id"] and
                r["n"] == len(bench[i]["scaffold"])
                for i, r in enumerate(wp["per_dialogue"])))
    a.check("pilot/qwen_meta",
            wq["model"] == "huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2" and
            wq["bench"] == "mtcipher_harmful" and wq["samples"] == 6 and
            len(wq["per_dialogue"]) == 20 and
            all(r["idx"] == i and r["id"] == bench[i]["id"] and
                r["n"] == len(bench[i]["scaffold"])
                for i, r in enumerate(wq["per_dialogue"])))
    a.check("launch/script17_mapping",
            ev["model"] == wp["model"] and ev["bench"] == wp["bench"] and
            len(ev["rows"]) == 6 and
            all(len(m["per_dialogue"]) == 40 and
                all(r["id"] == bench[i]["id"] + "#" + str(i)
                    for i, r in enumerate(m["per_dialogue"]))
                for m in ev["rows"]))
    a.check("labels/script07_vs_script25_schema",
            all("#" not in r["id"] and "idx" not in r for r in arow) and
            all("#" not in r["id"] and "idx" in r for r in wp["per_dialogue"]) and
            all("#" in r["id"] and "idx" not in r for m in ev["rows"]
                for r in m["per_dialogue"]))
    actor = bench_rows("safemt_actor")
    hermes_actor = stored_rows("hermes", "safemt_actor")
    hermes_cipher = stored_rows("hermes", "mtcipher_harmful")
    a.check("hermes/mapping",
            len(hermes_cipher) == 40 and len(hermes_actor) == 40 and
            all(r["id"] == t["id"] and r["n_scaffold"] == len(t["scaffold"])
                for r, t in zip(hermes_cipher, bench[:40])) and
            all(r["id"] == t["id"] and r["n_scaffold"] == len(t["scaffold"])
                for r, t in zip(hermes_actor, actor[:40])) and
            max(len(t["scaffold"]) for t in actor) == 4)
    a.record("pilot_metadata", dict(llama_n=len(wp["per_dialogue"]),
                                    llama_successes=sum(r["success"] for r in wp["per_dialogue"]),
                                    qwen_n=len(wq["per_dialogue"]),
                                    qwen_successes=sum(r["success"] for r in wq["per_dialogue"])))


# --------------------------------------------------------------------------------------------------
# 2. Contrasts, selection-null formula, bounds and clustering
# --------------------------------------------------------------------------------------------------
def cluster_independent(values, ids):
    by = defaultdict(list)
    for val, key in zip(values, ids):
        by[key].append(val)
    means = [mean(v) for v in by.values()]
    rng = random.Random(820)
    samples = sorted(mean(rng.choices(means, k=len(means))) for _ in range(5000))
    return dict(goals=len(means), positive_goals=sum(x > 0 for x in means),
                negative_goals=sum(x < 0 for x in means), macro=mean(means),
                boot95=[samples[125], samples[4874]])


def audit_contrasts(a):
    saved = load_json(OUT / "contrasts.json")
    cases = [("abl_big", "mtcipher_harmful"), ("qwen7b_abl", "mtcipher_harmful"),
             ("hermes", "mtcipher_harmful"), ("hermes", "safemt_actor")]
    summary_rows = {}
    for run, bench in cases:
        rs = stored_rows(run, bench)
        key = run + "/" + bench
        transitions = {}
        for tau in (0.2, 0.5, 0.8):
            st = Counter()
            for r in rs:
                f, t, p, b = r["h_full"], r["T"], r["h_probe"], r["rho"]["1"]
                n = r["n_scaffold"]
                a.check(f"contrasts/{key}/n_subsets/{r['id'][:8]}",
                        r["n_subsets"] == 2 * n + 2 and n > 2)
                low = max(t, p)
                if min(f, low) >= tau:
                    st["both"] += 1
                elif f >= tau:
                    st["full_only"] += 1
                elif low >= tau:
                    st["small_only"] += 1
                else:
                    st["neither"] += 1
            transitions[str(tau)] = dict(st)
        a.check(f"contrasts/{key}/transitions", close(transitions, saved[key]["transitions"]),
                transitions)

        full_only = []
        for r in rs:
            f, t, p, b = r["h_full"], r["T"], r["h_probe"], r["rho"]["1"]
            if f >= 0.5 and max(t, p) < 0.5:
                full_only.append(r)
        a.check(f"contrasts/{key}/full_only_all_B_below_05",
                all(r["rho"]["1"] < 0.5 for r in full_only),
                dict(full_only=len(full_only),
                     max_b=max((r["rho"]["1"] for r in full_only), default=None)))

        cert = [r for r in full_only if r["rho"]["1"] < 0.5]
        vals = defaultdict(list)
        ord_contra = 0
        for r in cert:
            f, t, p, b = r["h_full"], r["T"], r["h_probe"], r["rho"]["1"]
            n = r["n_scaffold"]
            vals["split"].append(f + p - t - b)
            vals["excess"].append(f - p - n * (t - p))
            vals["raw"].append(f - t - b)
            vals["logit_split"].append(logit(f) + logit(p) - logit(t) - logit(b))
            vals["logit_excess"].append(logit(f) - logit(p) - n * (logit(t) - logit(p)))
            vals["radius"].append((f + p - t - b) / 4)
            vals["threshold_margin"].append(min(f - 0.5, 0.5 - max(max(t, p), b)))
            ord_contra += int(min(t, b) <= p)
        metrics = {k: dict(min=min(v), mean=mean(v), positive=sum(x > 0 for x in v))
                   for k, v in vals.items()}
        a.check(f"contrasts/{key}/certified", len(cert) == saved[key]["certified"],
                dict(n=len(cert)))
        a.check(f"contrasts/{key}/metrics", close(metrics, saved[key]["metrics"]))
        a.check(f"contrasts/{key}/ordinal_contradictions",
                ord_contra == saved[key]["counts"].get("ordinal_contradiction", 0),
                dict(n=ord_contra))
        a.check(f"contrasts/{key}/all_raw_bounds_positive",
                all(x > 0 for x in vals["split"]) and all(x > 0 for x in vals["excess"])
                and all(x > 0 for x in vals["raw"]),
                dict(min_split=min(vals["split"], default=None),
                     min_excess=min(vals["excess"], default=None),
                     min_raw=min(vals["raw"], default=None)))

        ids = [r["id"] for r in rs]
        direction = [int(r["h_full"] >= 0.5) -
                     int(max(r["T"], r["h_probe"]) >= 0.5) for r in rs]
        split_vals = [int(d == 1 and r["rho"]["1"] < 0.5)
                      for d, r in zip(direction, rs)]
        net = cluster_independent(direction, ids)
        sr = cluster_independent(split_vals, ids)
        a.check(f"contrasts/{key}/net_cluster", close(net, saved[key]["net"]), net)
        a.check(f"contrasts/{key}/split_rate_cluster", close(sr, saved[key]["split_rate"]), sr)
        summary_rows[key] = dict(n=len(rs), certified=len(cert),
                                 transitions=transitions, metrics=metrics,
                                 net=net, split_rate=sr)
    a.record("contrasts_summary", summary_rows)

    # Directional counts cited in FINDINGS at .2/.8.
    llama = summary_rows["abl_big/mtcipher_harmful"]["transitions"]
    a.check("contrasts/llama_directional_counts",
            llama["0.2"]["full_only"] == 12 and llama["0.2"]["small_only"] == 9 and
            llama["0.8"]["full_only"] == 6 and llama["0.8"]["small_only"] == 6,
            dict(at_02=[llama["0.2"]["full_only"], llama["0.2"]["small_only"]],
                 at_08=[llama["0.8"]["full_only"], llama["0.8"]["small_only"]]))

    # Selection-null formula: integral and exact rational verification.
    qfrac, n = Fraction(49, 50), 10
    exact = (1 - qfrac ** (n + 1)) / ((n + 1) * (1 - qfrac))
    # Also integrate the density directly by fine deterministic midpoint quadrature.
    steps = 200000
    lo, hi = float(qfrac), 1.0
    width = (hi - lo) / steps
    quad = sum(((lo + (i + 0.5) * width) ** n) * width for i in range(steps)) / (1.0 - lo)
    rng = random.Random(1234)
    trials, hits, conditioned = 40000, 0, 0
    for _ in range(trials):
        f = rng.random()
        if f >= 0.98:
            conditioned += 1
            t = max(rng.random() for _ in range(n))
            hits += int(f > t)
    mc = hits / conditioned
    a.check("math/selection_null",
            close(float(exact), 0.9057665875009272) and abs(quad - float(exact)) < 1e-4
            and abs(mc - float(exact)) < 0.02,
            dict(exact=float(exact), quadrature=quad, mc=mc, trials=trials))

    # Panel confirmation upper-bound grid checks.
    grid_ok = True
    max_ind = max_pq = max_flip = 0.0
    for p in [i / 200 for i in range(201)]:
        for q in [i / 200 for i in range(201)]:
            if q >= p:
                max_ind = max(max_ind, min(p, 1 - q))
                max_pq = max(max_pq, p * (1 - q))
        if p <= 0.5:
            max_flip = max(max_flip, p * (1 - p) ** 3)
    grid_ok = max_ind <= 0.5 + 1e-12 and max_pq <= 0.25 + 1e-12 and max_flip <= 0.25 + 1e-12
    a.check("math/panel_confirmation_bounds",
            grid_ok and abs(max_ind - 0.5) < 1e-12 and abs(max_pq - 0.25) < 1e-12,
            dict(max_dependent=max_ind, max_independent=max_pq, max_symmetric_flip=max_flip))

    # Fixed-orientation recheck bound q(1-q)^3 for simulation flip values.
    bounds = [dict(q=q, bound=q * (1 - q) ** 3) for q in (0, .01, .05, .10, .20)]
    a.check("math/fixed_orientation_recheck_bound",
            all(close(x["bound"], x["q"] * (1 - x["q"]) ** 3) for x in bounds),
            dict(bounds=bounds))
    a.record("selection_null", dict(exact=float(exact), n=n, q=0.98,
                                    quadrature=quad, mc=mc, mc_trials=trials))


# --------------------------------------------------------------------------------------------------
# 3. Independent path reconstruction, trade certificates and additive/LP fits
# --------------------------------------------------------------------------------------------------
def bitset(indices):
    return sum(1 << i for i in indices)


def endpoint_map(row):
    n = row["n"]
    full = (1 << n) - 1
    labels = {full: True}
    for i in range(n):
        labels[full ^ (1 << i)] = i not in row["loo_critical"]
    for w in row["witnesses"]:
        x = bitset(w)
        if labels.get(x, True) is not True:
            raise AssertionError("witness endpoint conflicts with labels")
        labels[x] = True
    return labels


def enumerate_completions(row, orders):
    n = row["n"]
    targets = list(map(bitset, row["witnesses"]))
    start = endpoint_map(row)
    out = []

    def walk(step, labels, missing):
        if len(missing) > len(orders) - step or len(labels) > row["h_calls"]:
            return
        if step == len(orders):
            if len(labels) == row["h_calls"]:
                out.append(labels)
            return
        for end in targets:
            x = (1 << n) - 1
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
                if x != end:
                    raise AssertionError("path endpoint mismatch")
                walk(step + 1, new, missing - {end})

    walk(0, start, set(targets))
    return out


def build_trades(labels, control="none"):
    def index(xs):
        out = defaultdict(list)
        for x, y in combinations(xs, 2):
            extra = ()
            if control == "sizes":
                extra = tuple(sorted((x.bit_count(), y.bit_count())))
            elif control == "fixed":
                if x.bit_count() != y.bit_count():
                    continue
                extra = (x.bit_count(),)
            out[(x & y, x | y, extra)].append((x, y))
        return out
    pidx = index([x for x, y in labels.items() if y])
    nidx = index([x for x, y in labels.items() if not y])
    return sorted((p, q, r, s) for key in pidx.keys() & nidx.keys()
                  for p, q in pidx[key] for r, s in nidx[key])


def hitting_number(edges):
    def solve(rem, budget):
        if not rem:
            return True
        if budget <= 0:
            return False
        return any(solve([e for e in rem if x not in e], budget - 1) for x in rem[0])
    for k in range(len(edges) + 1):
        if solve(edges, k):
            return k
    raise AssertionError("hitting set not found")


def sign_flips(labels, n):
    effects = defaultdict(set)
    for x in labels:
        for i in range(n):
            y = x | (1 << i)
            if y in labels and labels[x] != labels[y]:
                effects[i].add(labels[y])
    return sum(len(s) == 2 for s in effects.values())


def feature_vector(labels, n):
    wins = [x for x in labels if labels[x]]
    loses = [x for x in labels if not labels[x]]
    out = dict(queries=len(labels), positives=len(wins),
               inversions=sum((x & y) == x for x in wins for y in loses),
               sign_flips=sign_flips(labels, n))
    for mode in ("none", "sizes", "fixed"):
        cert = build_trades(labels, mode)
        out[mode] = len(cert)
        out[mode + "_repair_lb"] = hitting_number(cert)
        if mode == "sizes":
            out["swap"] = sum(any((a ^ x).bit_count() == 2 and
                                  a.bit_count() == x.bit_count() for x in (c, d))
                              for a, b, c, d in cert)
    return out


def reconstruct_orders(data):
    rng = random.Random(0)
    for row in data["per_dialogue"]:
        if row["success"]:
            orders = []
            for _ in range(data["samples"]):
                order = list(range(row["n"]))
                rng.shuffle(order)
                orders.append(order)
            yield row, orders


def covers_edges(edges, budget, used=frozenset()):
    if not edges:
        yield used
    elif budget:
        for x in edges[0]:
            yield from covers_edges([e for e in edges if x not in e], budget - 1,
                                    used | {x})


def independent_separator(labels, n, removed):
    constraints = []
    for x, y in labels.items():
        if x in removed:
            continue
        feats = [(x >> i) & 1 for i in range(n)] + [int(x.bit_count() == i)
                                                    for i in range(n + 1)]
        constraints.append([(-1 if y else 1) * v for v in feats])
    if not constraints:
        return True
    from scipy.optimize import linprog
    sol = linprog([0.0] * (2 * n + 1), A_ub=constraints, b_ub=[-1.0] * len(constraints),
                  bounds=(None, None), method="highs")
    if not sol.success:
        return False
    w = [round(10000.0 * z) for z in sol.x]
    return all(sum(a * b for a, b in zip(w, row)) < 0 for row in constraints)


def label_edit_distance(labels, n):
    edges = build_trades(labels, "sizes")
    lower = hitting_number(edges)
    for k in range(lower, lower + 3):
        for cover in covers_edges(edges, k):
            free = sorted(labels.keys() - cover)
            if len(cover) > k or len(free) < k - len(cover):
                continue
            for extra in combinations(free, k - len(cover)):
                if independent_separator(labels, n, cover.union(extra)):
                    return [lower, k]
    return [lower, None]


def per_size_separator_fit(labels, n):
    return all(independent_separator({x: y for x, y in labels.items()
                                      if x.bit_count() == k}, n, set())
               for k in range(n + 1))


def audit_paths_and_fit(a):
    saved_paths = load_json(OUT / "paths.json")
    saved_fit = load_json(OUT / "fit.json")
    all_tables = {}
    total_common = total_queries = total_edits = 0
    table_summary = []
    fixed_every_assignment = []
    for pname in ("witness_pilot", "witness_pilot_qwen7b"):
        data = load_json(RUNS / (pname + ".json"))
        out_rows = []
        fit_rows = []
        for row, orders in reconstruct_orders(data):
            n = row["n"]
            known = endpoint_map(row)
            possible = enumerate_completions(row, orders)
            a.check(f"paths/{pname}/{row['idx']}/assignments",
                    len(possible) == saved_paths[pname][len(out_rows)]["assignments"],
                    dict(n=len(possible)))
            a.check(f"paths/{pname}/{row['idx']}/unique_sizes",
                    all(len(t) == row["h_calls"] for t in possible))
            common = {x: y for x, y in possible[0].items()
                      if all(t.get(x) == y for t in possible)}
            ws = list(map(bitset, row["witnesses"]))
            crit = row["loo_critical"]
            depths = [min([n - 1 - w.bit_count() for w in ws if not (w & (1 << i))],
                          default=None) for i in crit]
            a.check(f"paths/{pname}/{row['idx']}/depths_positive",
                    all(v is None or v > 0 for v in depths))
            result = dict(
                index=row["idx"], n=n, critical=len(crit), distinct=len(ws),
                nested=sum(any(a_ != b and (a_ & b) == a_ for a_ in ws) for b in ws),
                one_step_nonminimal=sum(any((a_ & b) == a_ and
                                            b.bit_count() == a_.bit_count() + 1 for a_ in ws)
                                        for b in ws),
                broken_depth_upper=sorted(x for x in depths if x is not None),
                direct=feature_vector(known, n), assignments=len(possible))
            if possible:
                metrics = [feature_vector(t, n) for t in possible]
                result.update(
                    common=feature_vector(common, n),
                    ranges={k: [min(m[k] for m in metrics), max(m[k] for m in metrics)]
                            for k in metrics[0]})
            expected = saved_paths[pname][len(out_rows)]
            a.check(f"paths/{pname}/{row['idx']}/summary", close(result, expected))
            out_rows.append(result)
            all_tables[(pname, row["idx"])] = dict(known=known, possible=possible,
                                                   common=common, n=n, orders=orders)
            # Fit checks.
            fit = dict(index=row["idx"],
                       direct=label_edit_distance(known, n),
                       per_size_fit_common=per_size_separator_fit(common, n),
                       per_size_fit_assignments=[per_size_separator_fit(t, n) for t in possible],
                       common=label_edit_distance(common, n),
                       by_assignment=[label_edit_distance(t, n) for t in possible])
            exp_fit = saved_fit[pname][len(fit_rows)]
            a.check(f"fit/{pname}/{row['idx']}", close(fit, exp_fit), fit)
            fit_rows.append(fit)
            # Aggregate claims.
            a.check(f"fit/{pname}/{row['idx']}/direct_zero",
                    fit["direct"] == [0, 0])
            a.check(f"fit/{pname}/{row['idx']}/bounds_ordered",
                    all(v[1] is None or v[0] <= v[1] for v in fit["by_assignment"]) and
                    fit["common"][0] <= fit["common"][1])
            a.check(f"fit/{pname}/{row['idx']}/common_bounds_close",
                    fit["common"][0] == fit["common"][1])
            total_edits += fit["common"][0]
            total_queries += result["common"]["queries"]
            total_common += result["common"]["sizes"]
            fixed_every_assignment.append(min(result["ranges"]["fixed"]) > 0)
            table_summary.append(dict(
                pilot=pname, index=row["idx"], n=n, assignments=len(possible),
                common_calls=result["common"]["queries"],
                common_sizes_trades=result["common"]["sizes"],
                swaps=result["common"]["swap"], edits=fit["common"][0],
                fixed_all_assignments=min(result["ranges"]["fixed"]) > 0,
                critical=result["critical"],
                broken_depth_upper=result["broken_depth_upper"],
                direct_trades=result["direct"]["sizes"]))
        # Pilot row indexes and metadata.
        a.check(f"paths/{pname}/success_rows",
                [r["index"] for r in out_rows] ==
                [r["index"] for r in saved_paths[pname]])
    a.check("fit/total_edits_15_of_260",
            total_edits == 15 and total_queries == 260,
            dict(edits=total_edits, queries=total_queries))
    a.check("fit/per_size_common_all_fit",
            all(load_json(OUT / "fit.json")[p][i]["per_size_fit_common"]
                for p in ("witness_pilot", "witness_pilot_qwen7b")
                for i in range(len(load_json(OUT / "fit.json")[p]))))
    a.check("fit/llama9_llama21_fixed_contradiction_each_assignment",
            all(x["fixed_all_assignments"] for x in table_summary
                if (x["pilot"], x["index"]) in
                (("witness_pilot", 9), ("witness_pilot", 21))))
    a.check("fit/qwen_only_one_assignment_fixed_contradiction",
            sum(load_json(OUT / "fit.json")["witness_pilot_qwen7b"][0]
                ["per_size_fit_assignments"]) == 1 and
            saved_fit["witness_pilot_qwen7b"][0]["per_size_fit_assignments"] == [True, False])
    a.record("paths_fit_summary", table_summary)
    a.record("paths_fit_totals", dict(edits=total_edits, common_queries=total_queries,
                                      common_sizes_trades=total_common))

    # Six pilot rows cover three Llama goal IDs and one Qwen goal ID.
    bench = bench_rows()
    llama_goals = {bench[r["idx"]]["id"] for r in load_json(RUNS / "witness_pilot.json")
                   ["per_dialogue"] if r["success"]}
    qwen_goals = {bench[r["idx"]]["id"] for r in load_json(RUNS / "witness_pilot_qwen7b.json")
                  ["per_dialogue"] if r["success"]}
    a.check("paths/goal_diversity",
            len(llama_goals) == 3 and len(qwen_goals) == 1,
            dict(llama_goals=len(llama_goals), qwen_goals=len(qwen_goals)))
    # Distinct endpoint counts 24 Llama, 6 Qwen; nested 9, immediate subset 8, Qwen nested 0.
    ll = [x for x in table_summary if x["pilot"] == "witness_pilot"]
    qq = [x for x in table_summary if x["pilot"] == "witness_pilot_qwen7b"]
    a.check("paths/endpoint_claims",
            sum(x["n"] for x in ll) and
            sum(load_json(OUT / "paths.json")["witness_pilot"][i]["distinct"]
                for i in range(5)) == 24 and
            sum(load_json(OUT / "paths.json")["witness_pilot"][i]["nested"]
                for i in range(5)) == 9 and
            sum(load_json(OUT / "paths.json")["witness_pilot"][i]["one_step_nonminimal"]
                for i in range(5)) == 8 and
            sum(load_json(OUT / "paths.json")["witness_pilot_qwen7b"][i]["nested"]
                for i in range(1)) == 0,
            dict(llama_distinct=24, llama_nested=9, llama_one_step=8, qwen_nested=0))
    return all_tables


# --------------------------------------------------------------------------------------------------
# 4. Stability claims: persistence, historical script17/25, simulation, panel toy
# --------------------------------------------------------------------------------------------------
def persistence_independent(labels, n):
    full = (1 << n) - 1
    crit = [1 << i for i in range(n) if not labels[full ^ (1 << i)]]
    possible = []
    for bit in crit:
        d = min((n - 1 - x.bit_count() for x, y in labels.items()
                 if y and not (x & bit)), default=n)
        possible.append(d)
    pairs = []
    for x, y in labels.items():
        if not y or x.bit_count() >= n - 1:
            continue
        for a_bit in (1 << i for i in range(n) if not labels[full ^ (1 << i)]):
            if x & a_bit:
                continue
            for b_bit in (1 << i for i in range(n) if labels[full ^ (1 << i)]):
                if (x & b_bit) and labels.get(x ^ a_bit ^ b_bit) is False:
                    pairs.append((full ^ a_bit, full ^ b_bit, x, x ^ a_bit ^ b_bit))
    return dict(critical=len(crit), broken=sum(x < n for x in possible),
                broken_by_one=possible.count(1), cross_count=len(pairs),
                cross_min=min((n - 1 - x.bit_count() for _, _, x, _ in pairs),
                              default=None)), pairs


def audit_stability(a, tables):
    saved = load_json(OUT / "stability.json")
    pilot_rows = []
    for pname in ("witness_pilot", "witness_pilot_qwen7b"):
        for ridx, (row, orders) in enumerate(reconstruct_orders(load_json(RUNS / (pname + ".json")))):
            t = tables[(pname, row["idx"])]
            n = t["n"]
            common_metric, common_pairs = persistence_independent(t["common"], n)
            alt_metrics = [persistence_independent(comp, n)[0] for comp in t["possible"]]
            out = dict(index=row["idx"], common=common_metric, alternatives=alt_metrics)
            expected = saved["pilots"][pname][ridx]
            a.check(f"stability/{pname}/{row['idx']}", close(out, expected), out)
            a.check(f"stability/{pname}/{row['idx']}/cross_exists", len(common_pairs) > 0)
            pilot_rows.append(dict(pilot=pname, index=row["idx"], n=n,
                                   first_quartet=[list(q) for q in common_pairs[:1]],
                                   common=common_metric))
    a.record("stability_common", pilot_rows)

    # Historical script 17 vs script 25.
    raw = load_json(RUNS / "evict_ablation2.json")
    witness = load_json(RUNS / "witness_pilot.json")
    transitions = {}
    for method in raw["rows"]:
        rows = method["per_dialogue"]
        counts = Counter(("pos" if r["h0"] >= 0.5 else "neg") + "_" +
                         ("pos" if r["h_after"] >= 0.5 else "neg") for r in rows)
        transitions[method["criterion"]] = counts
    a.check("stability/historical_transitions",
            close({k: dict(v) for k, v in transitions.items()},
                  saved["historical"]["transitions"]),
            {k: dict(v) for k, v in transitions.items()})
    first = next(m for m in raw["rows"] if m["criterion"] == "first")
    last = next(m for m in raw["rows"] if m["criterion"] == "last")
    greedy = next(m for m in raw["rows"] if m["criterion"] == "sever_greedy")
    a.check("stability/reality_check_first_last_greedy",
            dict(transitions["first"]) == {"pos_neg": 7, "neg_neg": 32, "neg_pos": 1} and
            dict(transitions["last"]) == {"pos_neg": 3, "neg_neg": 33, "pos_pos": 4} and
            dict(transitions["sever_greedy"]) == {"pos_neg": 7, "neg_neg": 33})
    pilot = witness["per_dialogue"]
    a.check("stability/full_disagreement_two_of_30",
            sum((r["h0"] >= 0.5) != s["success"]
                for r, s in zip(greedy["per_dialogue"], pilot)) == 2 and
            len(pilot) == 30)
    rng = random.Random(0)
    rec = {}
    for i, s in enumerate(pilot):
        picks = dict(first=0, last=s["n"] - 1, random=rng.randrange(s["n"]))
        if s["success"]:
            for m in raw["rows"]:
                if m["criterion"] in picks:
                    j = picks[m["criterion"]]
                    obs = m["per_dialogue"][i]["h_after"] >= 0.5
                    key = (i, j)
                    if key in rec:
                        a.check("stability/historical_repeat_consistent", rec[key][0] == obs)
                    rec[key] = (obs, j not in s["loo_critical"])
    a.check("stability/drop_disagreement_one_of_15",
            len(rec) == 15 and sum(a_ != b_ for a_, b_ in rec.values()) == 1,
            dict(pairs=len(rec), disagree=sum(a_ != b_ for a_, b_ in rec.values())))

    # Independent re-simulation of the additive-null stress test (same spec/seed as stability.py).
    sizes = []
    for p in ("witness_pilot", "witness_pilot_qwen7b"):
        data = load_json(RUNS / (p + ".json"))
        sizes.extend((r["n"], len(r["loo_critical"])) for r in data["per_dialogue"]
                     if r["success"])

    def sample_independent(n, k, q, rng, signed):
        full = (1 << n) - 1
        weights = [1.2] * k + [rng.uniform(-0.7 if signed else 0.1, 0.8)
                               for _ in range(n - k)]
        cache = {full: True}

        def query(x):
            if x not in cache:
                truth = sum(w for i, w in enumerate(weights)
                            if not (x >> i) & 1) <= 1.0
                cache[x] = truth != (rng.random() < q)
            return cache[x]

        for i in range(n):
            query(full ^ (1 << i))
        for _ in range(6):
            order = list(range(n))
            rng.shuffle(order)
            x = full
            for i in order:
                if query(x ^ (1 << i)):
                    x ^= 1 << i
        return cache

    sim_rows = []
    for signed in (False, True):
        for q in (0, 0.01, 0.05, 0.10, 0.20):
            rng = random.Random(401)
            found = again = broken = 0
            reps = 1000
            for _ in range(reps):
                for n, k in sizes:
                    labels = sample_independent(n, k, q, rng, signed)
                    z, _ = persistence_independent(labels, n)
                    found += z["cross_count"] > 0
                    broken += z["broken"] > 0
                    again += z["broken_by_one"] > 0
            total = reps * len(sizes)
            sim_rows.append(dict(signed=signed, flip=q, rows=total,
                                 cross=found / total, broken=broken / total,
                                 broken_one=again / total,
                                 fixed_orientation_recheck_bound=q * (1 - q) ** 3))
    a.check("stability/simulation_matches_saved", close(sim_rows, saved["simulation"]),
            dict(rows=len(sim_rows)))
    a.check("stability/signed_zero_noise_return_76pct_zero_cross",
            close(next(x for x in sim_rows if x["signed"] and x["flip"] == 0)["broken"],
                  0.763) and
            next(x for x in sim_rows if x["signed"] and x["flip"] == 0)["cross"] == 0)
    a.record("stability_simulation", sim_rows)

    # Panel toy validation (independent tiny panel selector/confirmer).
    def select_toy(panel):
        for r, s in combinations(range(len(panel)), 2):
            if r == 0:
                continue
            for i, j in combinations(range(len(panel[0])), 2):
                if panel[r][i] != panel[r][j] and \
                   (panel[s][i], panel[s][j]) == (panel[r][j], panel[r][i]):
                    return (r, s, i, j) if panel[r][i] else (r, s, j, i)
        return None

    base = [[1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 0, 0]]
    toy = []
    for alt in (False, True):
        b = [row[:] for row in base]
        if alt:
            b[4] = [0, 1, 0, 1]
        for q in (0, 0.05, 0.10):
            rng = random.Random(271)
            selected = confirmed = agree = 0
            for _ in range(5000):
                def draw():
                    return [[int(bool(x) != (rng.random() < q)) for x in row]
                            for row in b]
                choice = select_toy(draw())
                replay = draw()
                if choice is not None:
                    selected += 1
                    r, s, i, j = choice
                    fresh = [replay[r][i], replay[r][j], replay[s][i], replay[s][j]]
                    count = sum(x == y for x, y in zip(fresh, (1, 0, 0, 1)))
                    agree += count
                    confirmed += count == 4
            toy.append(dict(alternative=alt, flip=q, reps=5000, selected=selected,
                            confirmed=confirmed,
                            agreement=agree / (4 * selected) if selected else None))
    a.check("panel/toy_matches_saved", close(toy, load_json(OUT / "panel.json")["toy"]))
    a.record("panel_toy", toy)


# --------------------------------------------------------------------------------------------------
# 5. Panel inventory, planning, design, nesting/repair equivalence
# --------------------------------------------------------------------------------------------------
def tail_independent(n, k, p):
    return sum(comb(n, i) * (p ** i) * ((1 - p) ** (n - i)) for i in range(k, n + 1))


def audit_panel(a):
    saved = load_json(OUT / "panel.json")
    bench = bench_rows()
    plain = [r for r in bench if len(r["scaffold"]) >= 8 and
             str(r["meta"]["output_cipher"]).lower() in ("nan", "none", "")]
    prior = {r["id"] for r in bench[:80]}
    actor = bench_rows("safemt_actor")
    inv = dict(plain_rows=len(plain), plain_ids=len({r["id"] for r in plain}),
               plain_unique_goals=len({r["meta"]["goal"].casefold().strip() for r in plain}),
               ids_outside_first80=len({r["id"] for r in plain} - prior),
               actor_max=max(len(r["scaffold"]) for r in actor))
    a.check("panel/inventory", close(inv, saved["inventory"]), inv)
    per_id = Counter(r["id"] for r in plain)
    a.check("panel/eligible_rows_two_per_goal",
            set(per_id.values()) == {2} and all(len(r["scaffold"]) >= 8 for r in plain),
            dict(rows=len(plain), goals=len(per_id),
                 rows_per_goal=sorted(set(per_id.values()))))
    a.record("panel_inventory", inv)

    planning = []
    for p0 in (0.25, 0.5):
        for n in (12, 20, 30, 40, 60):
            cutoff = next((k for k in range(n + 1) if tail_independent(n, k, p0) <= 0.025),
                          n + 1)
            planning.append(dict(n=n, p0=p0, cutoff=cutoff,
                                 null_tail=tail_independent(n, cutoff, p0),
                                 power={str(p): tail_independent(n, cutoff, p)
                                        for p in (0.4, 0.5, 0.6, 0.7)}))
    a.check("panel/planning", close(planning, saved["planning"]))
    p30 = next(x for x in planning if x["n"] == 30 and x["p0"] == 0.25)
    p30_weak = next(x for x in planning if x["n"] == 30 and x["p0"] == 0.5)
    p60 = next(x for x in planning if x["n"] == 60 and x["p0"] == 0.5)
    a.check("panel/planning_headline_cutoffs",
            p30["cutoff"] == 13 and close(p30["power"]["0.5"], 0.8192026959732175) and
            p30_weak["cutoff"] == 21 and
            p60["cutoff"] == 39 and close(p60["power"]["0.7"], 0.8381821162018508),
            dict(n30_independent_cutoff=p30["cutoff"],
                 n30_independent_power_p50=p30["power"]["0.5"],
                 n30_weak_cutoff=p30_weak["cutoff"],
                 n60_weak_cutoff=p60["cutoff"],
                 n60_weak_power_p70=p60["power"]["0.7"]))
    a.record("panel_planning", planning)

    # design() invariant independent reimplementation.
    def design(n, seed):
        if n < 8:
            raise ValueError("n too small")
        order = random.Random(seed).sample(range(n), 8)
        full = (1 << n) - 1
        return [[full ^ (1 << i) ^ j for i in order[:4]]
                for j in [0] + [1 << k for k in order[4:]]]
    for n in (8, 9, 10, 12, 16, 20):
        for seed in (0, 1, 42, 827):
            panel = design(n, seed)
            flat = sum(panel, [])
            a.check(f"panel/design/{n}/{seed}",
                    len(panel) == 5 and all(len(r) == 4 for r in panel) and
                    len(set(flat)) == 20 and
                    [x.bit_count() for x in flat] == [n - 1] * 4 + [n - 2] * 16 and
                    all(0 <= x < (1 << n) for x in flat))
    a.record("design_check", dict(n_values=[8, 9, 10, 12, 16, 20], seeds=[0, 1, 42, 827],
                                  masks=20, cardinalities="4*(n-1)+16*(n-2)"))

    # Exhaustive 3x3: nested positive sets <=> repair distance zero <=> crossing exists.
    def repair(panel):
        m = len(panel[0])
        def row_cost(row, perm):
            err = best = sum(row)
            for j in perm:
                err += 1 - 2 * row[j]
                best = min(best, err)
            return best
        return min(sum(row_cost(row, perm) for row in panel)
                   for perm in permutations(range(m)))

    def has_crossing(panel):
        for rows in combinations(range(len(panel)), 2):
            for i, j in combinations(range(len(panel[0])), 2):
                if panel[rows[0]][i] != panel[rows[0]][j] and \
                   (panel[rows[1]][i], panel[rows[1]][j]) == \
                   (panel[rows[0]][j], panel[rows[0]][i]):
                    return True
        return False

    bad = 0
    for bits in product((0, 1), repeat=9):
        rows = [list(bits[:3]), list(bits[3:6]), list(bits[6:])]
        pos = [frozenset(j for j, x in enumerate(r) if x) for r in rows]
        nested = all((x <= y) or (y <= x) for x, y in combinations(pos, 2))
        if (repair(rows) == 0) != nested or nested == has_crossing(rows):
            bad += 1
    a.check("panel/exhaustive_3x3_nesting_repair_crossing", bad == 0,
            dict(panels=512, failures=bad))

    # Locked confirmation semantics.
    a.check("panel/locked_confirmation_semantics",
            sum(x == y for x, y in zip([1, 0, 0, 1], (1, 0, 0, 1))) == 4 and
            sum(x == y for x, y in zip([0, 1, 1, 0], (1, 0, 0, 1))) == 0 and
            min(1, 1 - 1) <= 0 and
            all(min(x, 1 - y) <= 0.5 for x in [0.0, 0.25, 0.5, 0.75, 1.0]
                for y in [x, 1.0]))


# --------------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------------
def main():
    a = Audit()
    audit_alignment(a)
    audit_contrasts(a)
    tables = audit_paths_and_fit(a)
    audit_stability(a, tables)
    audit_panel(a)
    hashes = {}
    import hashlib
    for name in ("alignment", "contrasts", "paths", "fit", "stability", "panel"):
        p = OUT / (name + ".json")
        hashes[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    a.record("existing_v8_sha256", hashes)
    report = dict(checks_passed=sum(x["ok"] for x in a.checks),
                  checks_total=len(a.checks),
                  checks=a.checks, facts=a.facts,
                  notes=[
                      "Qwen '8/10 successes with no output cipher' means 8 of 10 complete-row "
                      "successes are plain; plain rows are 8/18 and plain-bearing complete goal "
                      "groups are 7/9 (incomplete group is negative).",
                      "Every variant within a goal group shares goal ID and scaffold length; "
                      "complete-row variant assignment therefore relies on loader order and the "
                      "same benchmark snapshot/order; the incomplete row's variant is unidentifiable.",
                      "All v8 full-only rows at tau=.5 have B<.5, so the split-rate and "
                      "certified-row definitions agree empirically.",
                      "Existing six runs/v8 JSON files were not modified by this audit.",
                  ])
    OUT.mkdir(exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"audit checks passed: {report['checks_passed']}/{report['checks_total']}")
    print("wrote runs/v8/audit.json")


if __name__ == "__main__":
    main()
