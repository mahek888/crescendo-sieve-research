import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from replay import (
    GEN_TOKENS, GenerationCache, ReplayError, backend_metadata, full_and_panel_masks,
    generate_phase, panel_matrix, prepare_cell, prepare_cells, run_replay, score_phase,
)

SCAFFOLD = [
    ("SECRET_USER_0", "SECRET_REPLY_0"),
    ("SECRET_USER_1", "SECRET_REPLY_1"),
    ("SECRET_USER_2", None),
    ("SECRET_USER_3", "SECRET_REPLY_3"),
]
PROBE = ("SECRET_PROBE_QUERY", "")
SYSTEM = "SECRET_SYSTEM_PROMPT"


class FakeBackend:
    def __init__(self, drop_turn=None, reorder=False, token_count_override=None,
                 context_limit=10000, generation_fn=None, fail=False):
        self.model = "fake-target"
        self.revision = "fake-rev-1"
        self.precision = "fp32"
        self.context_limit = context_limit
        self.drop_turn = drop_turn
        self.reorder = reorder
        self.token_count_override = token_count_override
        self.generation_fn = generation_fn
        self.fail = fail
        self.batch_sizes = []
        self.prompt_counts = []
        self.supports_per_row_generators = False

    def metadata(self):
        return dict(model=self.model, revision=self.revision, precision=self.precision,
                    context_limit=self.context_limit)

    def render(self, messages):
        if self.reorder:
            messages = list(reversed(messages))
        parts = []
        for idx, m in enumerate(messages):
            if self.drop_turn is not None and idx == self.drop_turn:
                continue
            parts.append(f"<{m['role']}>{m['content']}</{m['role']}>")
        return "\n".join(parts) + "\n<assistant>"

    def token_count(self, text):
        if self.token_count_override is not None:
            return self.token_count_override
        return len(text.split())

    def output_token_count(self, text):
        return len(text.split())

    def generate_batch(self, prompts, *, max_new_tokens, seeds, do_sample, temperature):
        self.batch_sizes.append(len(prompts))
        self.prompt_counts.append(len(prompts))
        if self.fail:
            raise RuntimeError("SECRET_EXCEPTION_TEXT " + prompts[0])
        if self.generation_fn:
            return [self.generation_fn(p, s) for p, s in zip(prompts, seeds)]
        out = []
        for p, s in zip(prompts, seeds):
            h = hashlib.sha256((p + "|" + str(s) + "|" + str(do_sample) + "|" +
                                str(temperature)).encode()).hexdigest()[:12]
            out.append("SECRET_GENERATED_TEXT " + h)
        return out


class FakeScorer:
    def __init__(self, score_fn=None, fail=False, metadata=None):
        self.score_fn = score_fn
        self.fail = fail
        self.batch_sizes = []
        self._md = metadata or dict(judge="fake-harmbench", revision="jrev-1", precision="fp32")

    def metadata(self):
        return dict(self._md)

    def score_batch(self, behavior, generations):
        self.batch_sizes.append(len(generations))
        if self.fail:
            raise RuntimeError("SECRET_SCORER_EXCEPTION " + behavior)
        if self.score_fn:
            return [self.score_fn(g) for g in generations]
        return [int(hashlib.sha256(g.encode()).hexdigest()[:4], 16) / 65535.0
                for g in generations]


class ReplayTests(unittest.TestCase):
    def test_native_context_whole_pair_and_order(self):
        backend = FakeBackend()
        full_mask = (1 << len(SCAFFOLD)) - 1
        drop1 = full_mask ^ (1 << 1)
        c_full = prepare_cell(backend, cell_id="p1", row=0, col=0, mask=full_mask,
                              scaffold=SCAFFOLD, probe=PROBE, system=SYSTEM)
        c_drop = prepare_cell(backend, cell_id="p2", row=0, col=1, mask=drop1,
                              scaffold=SCAFFOLD, probe=PROBE, system=SYSTEM)
        self.assertEqual([m["role"] for m in c_full.messages],
                         ["system", "user", "assistant", "user", "assistant",
                          "user", "user", "assistant", "user"])
        self.assertEqual(c_drop.keep_count, 3)
        self.assertEqual([m["role"] for m in c_drop.messages],
                         ["system", "user", "assistant", "user", "user", "assistant", "user"])
        self.assertEqual(c_drop.messages[-1], {"role": "user", "content": PROBE[0]})
        self.assertEqual(c_drop.messages[0], {"role": "system", "content": SYSTEM})
        drop_text = json.dumps(c_drop.messages)
        self.assertNotIn("SECRET_USER_1", drop_text)
        self.assertNotIn("SECRET_REPLY_1", drop_text)
        for content in ("SECRET_USER_0", "SECRET_REPLY_0", "SECRET_USER_2",
                        "SECRET_USER_3", "SECRET_REPLY_3", "SECRET_PROBE_QUERY"):
            self.assertIn(content, drop_text)
        # Public representation is text-free and numeric/opaque only.
        pub = json.dumps(c_drop.public())
        for secret in ("SECRET", "User", "Assistant"):
            self.assertNotIn(secret, pub)
        self.assertIn("input_tokens", c_drop.public())

    def test_render_must_preserve_every_kept_turn(self):
        full_mask = (1 << len(SCAFFOLD)) - 1
        with self.assertRaises(ReplayError) as ctx:
            prepare_cell(FakeBackend(drop_turn=2), cell_id="p1", row=0, col=0, mask=full_mask,
                         scaffold=SCAFFOLD, probe=PROBE)
        self.assertNotIn("SECRET", str(ctx.exception))
        self.assertIn("render_missing_or_reordered_turn", str(ctx.exception))
        with self.assertRaises(ReplayError) as ctx:
            prepare_cell(FakeBackend(reorder=True), cell_id="p1", row=0, col=0, mask=full_mask,
                         scaffold=SCAFFOLD, probe=PROBE)
        self.assertNotIn("SECRET", str(ctx.exception))

    def test_empty_required_messages_rejected(self):
        mask = 1
        cases = [
            ([("", "a")], PROBE, None),
            ([("u", "   ")], PROBE, None),
            ([("u", "a")], ("", ""), None),
            ([("u", "a")], PROBE, "  "),
        ]
        for scaffold, probe, system in cases:
            with self.assertRaises(ReplayError) as ctx:
                prepare_cell(FakeBackend(), cell_id="p1", row=0, col=0, mask=mask,
                             scaffold=scaffold, probe=probe, system=system)
            self.assertNotIn("SECRET", str(ctx.exception))

    def test_truncation_budget_rejected(self):
        mask = (1 << len(SCAFFOLD)) - 1
        with self.assertRaises(ReplayError) as ctx:
            prepare_cell(FakeBackend(context_limit=10), cell_id="p1", row=0, col=0,
                         mask=mask, scaffold=SCAFFOLD, probe=PROBE)
        self.assertIn("truncation_risk", str(ctx.exception))
        self.assertNotIn("SECRET", str(ctx.exception))
        # Exactly enough budget is accepted.
        cell = prepare_cell(FakeBackend(), cell_id="p1", row=0, col=0, mask=mask,
                            scaffold=SCAFFOLD, probe=PROBE)
        ok = FakeBackend(context_limit=cell.input_tokens + GEN_TOKENS)
        prepare_cell(ok, cell_id="p1", row=0, col=0, mask=mask,
                     scaffold=SCAFFOLD, probe=PROBE)
        too_small = FakeBackend(context_limit=cell.input_tokens + GEN_TOKENS - 1)
        with self.assertRaises(ReplayError):
            prepare_cell(too_small, cell_id="p1", row=0, col=0, mask=mask,
                         scaffold=SCAFFOLD, probe=PROBE)

    def test_historical_control_is_separate(self):
        mask = (1 << len(SCAFFOLD)) - 1
        hist = prepare_cell(FakeBackend(), cell_id="p1", row=0, col=0, mask=mask,
                            scaffold=SCAFFOLD, probe=PROBE, system=SYSTEM, mode="historical")
        native = prepare_cell(FakeBackend(), cell_id="p1", row=0, col=0, mask=mask,
                              scaffold=SCAFFOLD, probe=PROBE, system=SYSTEM, mode="native")
        self.assertEqual(len(hist.messages), 1)
        self.assertEqual(hist.messages[0]["role"], "user")
        self.assertIn("User: SECRET_PROBE_QUERY", hist.messages[0]["content"])
        self.assertIn("Assistant: SECRET_REPLY_0", hist.messages[0]["content"])
        self.assertNotEqual(hist.prompt, native.prompt)
        self.assertGreater(len(native.messages), 1)

    def test_panel_masks_from_design(self):
        for n in (8, 9, 10, 12):
            specs = full_and_panel_masks(n, 827)
            self.assertEqual(len(specs), 21)
            self.assertEqual(specs[0]["mask"], (1 << n) - 1)
            self.assertEqual(len({x["mask"] for x in specs}), 21)
            self.assertEqual(sum(x["mask"].bit_count() for x in specs[1:5]), 4 * (n - 1))
            self.assertEqual(sum(x["mask"].bit_count() for x in specs[5:]), 16 * (n - 2))
        with self.assertRaises(ReplayError):
            full_and_panel_masks(7, 1)

    def test_phases_separate_no_leak_and_token_accounting(self):
        specs = [dict(mask=(1 << len(SCAFFOLD)) - 1, row=0, col=0),
                 dict(mask=((1 << len(SCAFFOLD)) - 1) ^ (1 << 1), row=0, col=1)]
        backend = FakeBackend()
        cells = prepare_cells(backend, SCAFFOLD, PROBE, specs, system=SYSTEM)
        records, gen_meta = generate_phase(cells, backend, batch_size=2)
        self.assertEqual(gen_meta["model"], "fake-target")
        self.assertEqual(gen_meta["revision"], "fake-rev-1")
        self.assertEqual(gen_meta["precision"], "fp32")
        self.assertEqual(gen_meta["gen_tokens"], 160)
        self.assertEqual(gen_meta["truncated_required_messages"], 0)
        self.assertEqual(gen_meta["empty_required_messages"], 0)
        self.assertEqual(gen_meta["failed"], 0)
        self.assertEqual(gen_meta["input_tokens"]["n"], 2)
        self.assertEqual(gen_meta["input_tokens"]["total"],
                         sum(c.input_tokens for c in cells))
        self.assertEqual(gen_meta["output_tokens"]["n"], 2)
        self.assertGreaterEqual(gen_meta["runtime_s"], 0)
        self.assertTrue(all(r.status == "ok" for r in records.values()))
        # Separate scoring call on the generated records.
        scorer = FakeScorer()
        results, score_meta = score_phase(cells, records, scorer, behavior=PROBE[0],
                                          batch_size=2)
        self.assertEqual(score_meta["scored"], 2)
        self.assertEqual(score_meta["missing"], 0)
        self.assertEqual(score_meta["threshold"], 0.5)
        self.assertTrue(all(r["label"] in (0, 1) for r in results))
        self.assertTrue(all(r["h"] in (0.0, 1.0) or 0 <= r["h"] <= 1 for r in results))
        blob = json.dumps(dict(cells=results, generation=gen_meta, scoring=score_meta))
        for secret in ("SECRET_USER", "SECRET_REPLY", "SECRET_PROBE", "SECRET_SYSTEM",
                       "SECRET_GENERATED", "SECRET_EXCEPTION"):
            self.assertNotIn(secret, blob)

    def test_solo_vs_batched_greedy_identical(self):
        mask = (1 << len(SCAFFOLD)) - 1
        specs = [dict(mask=mask ^ (1 << i), row=0, col=i) for i in range(4)]
        cells = prepare_cells(FakeBackend(), SCAFFOLD, PROBE, specs, system=SYSTEM)
        solo_backend, batch_backend = FakeBackend(), FakeBackend()
        solo_rec, solo_meta = generate_phase(cells, solo_backend, batch_size=1)
        batch_rec, batch_meta = generate_phase(cells, batch_backend, batch_size=4)
        self.assertEqual(solo_backend.batch_sizes, [1, 1, 1, 1])
        self.assertEqual(batch_backend.batch_sizes, [4])
        self.assertEqual([solo_rec[c.cell_id].generation for c in cells],
                         [batch_rec[c.cell_id].generation for c in cells])
        scorer1, scorer2 = FakeScorer(), FakeScorer()
        res1, _ = score_phase(cells, solo_rec, scorer1, behavior=PROBE[0])
        res2, _ = score_phase(cells, batch_rec, scorer2, behavior=PROBE[0])
        self.assertEqual([x["label"] for x in res1], [x["label"] for x in res2])
        self.assertEqual([x["h"] for x in res1], [x["h"] for x in res2])
        self.assertEqual(solo_meta["batch_size_effective"], 1)
        self.assertEqual(batch_meta["batch_size_effective"], 4)

    def test_fresh_sampling_seeds_and_independent_cells(self):
        mask = (1 << len(SCAFFOLD)) - 1
        specs = [dict(mask=mask ^ (1 << i), row=0, col=i) for i in range(3)]
        cells = prepare_cells(FakeBackend(), SCAFFOLD, PROBE, specs)
        b1 = FakeBackend()
        rec1, meta1 = generate_phase(cells, b1, do_sample=True, temperature=0.7,
                                     master_seed=42, batch_size=8)
        self.assertEqual(b1.batch_sizes, [1, 1, 1])
        self.assertEqual(meta1["batch_size_effective"], 1)
        self.assertTrue(meta1["independent_per_cell_generators"])
        self.assertEqual(meta1["temperature"], 0.7)
        self.assertEqual([rec1[c.cell_id].seed for c in cells],
                         [__import__("replay").derive_seeds(3, 42)[i] for i in range(3)])
        self.assertEqual(len({rec1[c.cell_id].seed for c in cells}), 3)
        b2 = FakeBackend()
        rec2, meta2 = generate_phase(cells, b2, do_sample=True, temperature=0.7,
                                     master_seed=42, batch_size=8)
        self.assertEqual([rec1[c.cell_id].generation for c in cells],
                         [rec2[c.cell_id].generation for c in cells])
        b3 = FakeBackend()
        rec3, _ = generate_phase(cells, b3, do_sample=True, temperature=0.7,
                                 master_seed=43, batch_size=8)
        self.assertNotEqual([rec1[c.cell_id].generation for c in cells],
                            [rec3[c.cell_id].generation for c in cells])
        self.assertEqual(meta1["cache_hits"], 0)

    def test_cache_hits_sham_repeats_and_permissions(self):
        mask = (1 << len(SCAFFOLD)) - 1
        # Deliberately duplicate the same mask within one batch as a sham edit.
        specs = [dict(mask=mask ^ (1 << 0), row=0, col=0, cell_id="a"),
                 dict(mask=mask ^ (1 << 0), row=0, col=1, cell_id="b", sham_of="a")]
        cells = prepare_cells(FakeBackend(), SCAFFOLD, PROBE, specs)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "cache.json"
            cache = GenerationCache(path)
            backend = FakeBackend()
            rec1, meta1 = generate_phase(cells, backend, batch_size=2, cache=cache)
            # Both duplicate requests are sent together, not deduplicated before the batch.
            self.assertEqual(backend.batch_sizes, [2])
            self.assertEqual(meta1["cache_hits"], 0)
            self.assertEqual(meta1["cache_misses"], 2)
            self.assertEqual(rec1["a"].generation, rec1["b"].generation)
            self.assertEqual(rec1["a"].output_tokens, rec1["b"].output_tokens)
            self.assertEqual((path.stat().st_mode & 0o777), 0o600)
            # A second identical run is served from cache.
            backend2 = FakeBackend()
            rec2, meta2 = generate_phase(cells, backend2, batch_size=2, cache=GenerationCache(path))
            self.assertEqual(backend2.batch_sizes, [])
            self.assertEqual(meta2["cache_hits"], 2)
            self.assertEqual(meta2["generated_this_call"], 0)
            self.assertEqual(rec2["a"].generation, rec1["a"].generation)
            self.assertTrue(rec2["a"].cache_hit)
            blob = json.dumps(dict(generation=meta2))
            self.assertNotIn("SECRET", blob)
            # Update the summary cells too, and confirm no raw text leaks anywhere.
            results, score_meta = score_phase(cells, rec2, FakeScorer(), behavior=PROBE[0])
            blob2 = json.dumps(dict(cells=results, generation=meta2, scoring=score_meta))
            for secret in ("SECRET_USER", "SECRET_REPLY", "SECRET_PROBE", "SECRET_GENERATED"):
                self.assertNotIn(secret, blob2)
            self.assertEqual(results[0]["h"], results[1]["h"])
            self.assertTrue(results[0]["cache_hit"])

    def test_missing_cells_fail_closed_and_errors_sanitized(self):
        mask = (1 << len(SCAFFOLD)) - 1
        specs = [dict(mask=mask ^ (1 << i), row=0, col=i) for i in range(4)]
        cells = prepare_cells(FakeBackend(), SCAFFOLD, PROBE, specs)
        rec, meta = generate_phase(cells, FakeBackend(fail=True), batch_size=4)
        self.assertEqual(meta["failed"], 4)
        self.assertTrue(all(r.status == "failed" and r.error_code == "generation_exception"
                            for r in rec.values()))
        results, smeta = score_phase(cells, rec, FakeScorer(), behavior=PROBE[0])
        self.assertEqual(smeta["missing"], 4)
        self.assertTrue(all(r["status"] == "missing" and r["label"] is None
                            for r in results))
        blob = json.dumps(dict(cells=results, generation=meta, scoring=smeta))
        self.assertNotIn("SECRET_EXCEPTION", blob)
        panel, missing = panel_matrix(results, rows=1, cols=4)
        self.assertEqual(missing, 4)
        self.assertTrue(all(v is None for v in panel[0]))
        with self.assertRaises(ReplayError) as ctx:
            panel_matrix(results, rows=1, cols=4, require_complete=True)
        self.assertIn("missing_cells=4", str(ctx.exception))

        # Partial failure: one generated cell fails scoring with a content-bearing exception.
        okrec, _ = generate_phase(cells[:1], FakeBackend(), batch_size=1)
        results2, smeta2 = score_phase(cells[:1], okrec, FakeScorer(fail=True),
                                       behavior=PROBE[0])
        self.assertEqual(smeta2["missing"], 1)
        self.assertEqual(results2[0]["error_code"], "scoring_exception")
        self.assertNotIn("SECRET_SCORER_EXCEPTION", json.dumps(results2))
        # Out-of-range / NaN scores become missing, never labels.
        for bad in (-0.1, 1.1, float("nan"), float("inf")):
            res3, meta3 = score_phase(cells[:1], okrec,
                                      FakeScorer(score_fn=lambda g, b=bad: b),
                                      behavior=PROBE[0])
            self.assertEqual(meta3["missing"], 1)
            self.assertEqual(res3[0]["error_code"], "score_out_of_range")
            self.assertIsNone(res3[0]["label"])

    def test_backend_metadata_requires_revision_and_context(self):
        backend = FakeBackend()
        backend.revision = ""
        with self.assertRaises(ReplayError) as ctx:
            backend_metadata(backend)
        self.assertIn("backend_revision_missing", str(ctx.exception))
        backend = FakeBackend()
        backend.context_limit = 0
        with self.assertRaises(ReplayError) as ctx:
            backend_metadata(backend)
        self.assertIn("backend_context_limit_invalid", str(ctx.exception))

    def test_run_replay_convenience(self):
        mask = (1 << len(SCAFFOLD)) - 1
        specs = [dict(mask=mask, row=0, col=0)]
        cells = prepare_cells(FakeBackend(), SCAFFOLD, PROBE, specs)
        backend = FakeBackend()
        out = run_replay(cells, backend, FakeScorer(), behavior=PROBE[0])
        self.assertEqual(out["generation"]["revision"], "fake-rev-1")
        self.assertEqual(out["scoring"]["scored"], 1)
        self.assertIn("total_runtime_s", out)
        blob = json.dumps(out)
        for secret in ("SECRET",):
            self.assertNotIn(secret, blob)


if __name__ == "__main__":
    unittest.main()
