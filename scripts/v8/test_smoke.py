import json
import os
import tempfile
import unittest
from pathlib import Path

from replay import ReplayError
import smoke


def _cell(cell_id, row, col, label, margin=None, sham_of=None, status="ok"):
    h = None if label is None else (0.8 if label else 0.2)
    if label == 1 and margin is not None:
        h = 0.5 + margin
    elif label == 0 and margin is not None:
        h = 0.5 + margin
    return dict(
        prompt_id=cell_id, row=row, col=col, mask=1, n=9, keep_count=9, mode="native",
        sham_of=sham_of, input_tokens=10, status=status, error_code=None if status == "ok"
        else "failed", output_tokens=2 if status == "ok" else None,
        cache_hit=False, generation_seed=None,
        h=h, label=label, margin=(None if h is None else h - 0.5))


def _condition(labels, shams, *, runtime=0.25):
    cells = []
    for q, label in enumerate(labels):
        cells.append(_cell(f"b{q}", 0, q, label, margin=0.2 if label else -0.2))
    for q, label in enumerate(shams):
        cells.append(_cell(f"s{q}", 0, q, label, margin=0.2 if label else -0.2,
                           sham_of=f"b{q}"))
    return dict(
        cells=cells,
        generation=dict(model="m", revision="rev", precision="bf16", context_limit=1000,
                        gen_tokens=160, do_sample=False, temperature=None, master_seed=None,
                        batch_size_requested=1, batch_size_effective=1, n_cells=8,
                        generated_this_call=8, cache_hits=0, cache_misses=0, failed=0,
                        runtime_s=runtime, input_tokens=dict(min=9, max=11),
                        output_tokens=dict(min=1, max=2),
                        truncated_required_messages=0, empty_required_messages=0),
        scoring=dict(threshold=0.5, runtime_s=0.1, scored=8, failed=0, missing=0,
                     judge=dict(judge="j", revision="jrev", precision="fp16")))


class SmokeTests(unittest.TestCase):
    def test_plan_locks_first_cross_quartet_and_no_reselection(self):
        plan = smoke.build_plan()
        self.assertEqual(plan["protocol"], "v8-p0-smoke")
        self.assertEqual(plan["gen_tokens"], 160)
        self.assertEqual(len(plan["rows"]), 6)
        self.assertEqual(sum(1 for r in plan["rows"] if r["target"] == "llama"), 5)
        self.assertEqual(sum(1 for r in plan["rows"] if r["target"] == "qwen"), 1)
        self.assertEqual([r["local_index"] for r in plan["rows"] if r["target"] == "llama"],
                         [3, 9, 13, 18, 21])
        self.assertEqual([r["local_index"] for r in plan["rows"] if r["target"] == "qwen"], [9])
        self.assertEqual(plan["historical_label_pattern"], "[0,1,1,0]")
        self.assertEqual(plan["planned_generation_calls"], 144)
        self.assertEqual(plan["planned_scoring_calls"], 144)
        self.assertEqual(plan["planned_sham_pairs"], 72)
        for row in plan["rows"]:
            self.assertTrue(row["no_reselection"])
            self.assertEqual(len(row["quartet"]), 4)
            self.assertEqual(len(set(row["quartet"])), 4)
            self.assertEqual(row["historical_labels"], [0, 1, 1, 0])
            self.assertEqual(len(row["scaffold"]), row["n"])
            self.assertTrue(all(0 <= mask < (1 << row["n"]) for mask in row["quartet"]))
        pub = smoke.plan_public(plan)
        blob = json.dumps(pub)
        for row in plan["rows"]:
            self.assertNotIn(row["probe"][0], blob)
            self.assertNotIn(row["behavior"], blob)
        # Plan is deterministic (same masks, same row order).
        self.assertEqual(json.dumps(pub), json.dumps(smoke.plan_public(smoke.build_plan())))

    def test_summarize_four_way_agreement_flips_margins_sham(self):
        row = dict(global_index=0, pilot="p", local_index=3, target="llama", model="m",
                   n=9, quartet=[1, 2, 3, 4], historical_labels=[0, 1, 1, 0],
                   no_reselection=True)
        hist = [0, 1, 1, 0]
        native = [1, 1, 1, 0]
        cond = {
            "historical_solo": _condition(hist, hist, runtime=0.2),
            "historical_batched": _condition(hist, hist, runtime=0.1),
            "native_batched": _condition(native, native, runtime=0.3),
        }
        out = smoke._summarize_row(row, cond)
        self.assertEqual(out["four_way_cell_agreement"], 3)
        self.assertFalse(out["four_way_quartet_equal"])
        self.assertTrue(out["no_reselection"])
        self.assertEqual(out["cells"][0]["labels"],
                         dict(historical_stored=0, historical_solo=0,
                              historical_batched=0, native_batched=1))
        self.assertFalse(out["cells"][0]["four_way_equal"])
        self.assertTrue(out["cells"][1]["four_way_equal"])
        self.assertEqual(out["cells"][0]["margins"]["historical_stored"], None)
        self.assertAlmostEqual(out["cells"][0]["margins"]["native_batched"], 0.2)
        pc = out["pair_comparisons"]
        self.assertEqual(pc["historical_solo_vs_batched"],
                         dict(cells=4, agree=4, flips=0, missing=0, exact_score=4,
                              mean_abs_score_diff=0.0, max_abs_score_diff=0.0))
        self.assertEqual(pc["historical_batched_vs_native"]["agree"], 3)
        self.assertEqual(pc["historical_batched_vs_native"]["flips"], 1)
        self.assertAlmostEqual(pc["historical_batched_vs_native"]["max_abs_score_diff"], 0.4)
        native_cond = out["conditions"]["native_batched"]
        self.assertEqual(native_cond["agreement_with_historical"], 3)
        self.assertEqual(native_cond["flips_vs_historical"], 1)
        self.assertEqual(native_cond["flip_qidx"], [0])
        self.assertEqual(native_cond["neg_to_pos"], 1)
        self.assertEqual(native_cond["pos_to_neg"], 0)
        self.assertAlmostEqual(native_cond["base_abs_margin_min"], 0.2)
        self.assertEqual(native_cond["sham_pairs"], 4)
        self.assertEqual(native_cond["sham_score_exact"], 4)
        self.assertEqual(native_cond["sham_flips"], 0)
        self.assertEqual(native_cond["generation"]["gen_tokens"], 160)
        self.assertEqual(native_cond["generation"]["truncated_required_messages"], 0)
        self.assertEqual(native_cond["scoring"]["judge"]["revision"], "jrev")
        self.assertAlmostEqual(native_cond["total_runtime_s"], 0.4)

    def test_summarize_missing_and_sham_disagreement(self):
        row = dict(global_index=0, pilot="p", local_index=3, target="llama", model="m",
                   n=9, quartet=[1, 2, 3, 4], historical_labels=[0, 1, 1, 0],
                   no_reselection=True)
        hist = [0, 1, 1, 0]
        c1 = _condition(hist, [1, 1, 1, 0])
        c1["cells"][1]["status"] = "missing"
        c1["cells"][1]["error_code"] = "generation_exception"
        c1["cells"][1]["label"] = None
        c1["cells"][1]["h"] = None
        c1["cells"][1]["margin"] = None
        c1["scoring"]["missing"] = 1
        c1["generation"]["failed"] = 1
        # Sham q0 flips while base q1 is missing; other sham pairs agree.
        c1["cells"][4] = _cell("s0", 0, 0, 1, margin=0.2, sham_of="b0")
        cond = {"historical_solo": c1, "historical_batched": _condition(hist, hist),
                "native_batched": dict(_condition(hist, hist), cells=[])}
        out = smoke._summarize_row(row, cond)
        self.assertEqual(out["four_way_cell_agreement"], 0)
        self.assertEqual(out["cells"][1]["statuses"]["historical_solo"], "missing")
        self.assertFalse(out["cells"][1]["four_way_present"])
        comp = out["pair_comparisons"]["historical_solo_vs_batched"]
        self.assertEqual(comp["cells"], 4)
        self.assertEqual(comp["missing"], 1)
        self.assertEqual(comp["agree"], 3)
        # Solo had one sham flip and one sham pair skipped by the missing base cell.
        self.assertEqual(out["conditions"]["historical_solo"]["sham_flips"], 1)
        self.assertEqual(out["conditions"]["historical_solo"]["sham_pairs"], 3)
        self.assertEqual(out["conditions"]["historical_solo"]["sham_missing_pairs"], 1)
        self.assertEqual(out["conditions"]["historical_solo"]["missing_base"], 1)
        # Empty native condition is all missing, never treated as negative.
        self.assertTrue(all(c["statuses"]["native_batched"] == "missing_record"
                            for c in out["cells"]))
        self.assertEqual(out["pair_comparisons"]["historical_batched_vs_native"]["missing"], 4)

    def test_mock_pipeline_summary_is_numeric_and_complete(self):
        plan = smoke.build_plan()
        backends, scorers = {}, {}
        for target in smoke.TARGET_ORDER:
            model = next(r["model"] for r in plan["rows"] if r["target"] == target)
            backends[target] = smoke.MockGenerator(model)
            scorers[target] = smoke.MockScorer()
        report = smoke.run_smoke_with_backend(
            plan, backends, scorers, status="mock_pipeline_check_not_experiment")
        agg = report["aggregate"]
        self.assertEqual(agg["quartets"], 6)
        self.assertEqual(agg["cells"], 24)
        self.assertTrue(agg["no_reselection"] if "no_reselection" in agg else True)
        self.assertEqual(report["no_reselection"], True)
        self.assertEqual(report["reselection_performed"], False)
        self.assertEqual(agg["total_sham_pairs"], 72)
        self.assertEqual(agg["sham_pairs_expected"], 72)
        self.assertEqual(agg["sham_score_exact_total"], 72)
        self.assertEqual(agg["sham_label_exact_total"], 72)
        self.assertEqual(agg["missing_base_cells"], 0)
        self.assertEqual(agg["missing_sham_cells"], 0)
        self.assertEqual(agg["pair_comparisons"]["historical_solo_vs_batched"]["agree"], 24)
        self.assertEqual(agg["pair_comparisons"]["historical_solo_vs_batched"]["flips"], 0)
        # Mock uses identical deterministic prompts for repeated identical inputs.
        for row in report["rows"]:
            for name in ("historical_solo", "historical_batched", "native_batched"):
                cond = row["conditions"][name]
                self.assertEqual(cond["generation"]["gen_tokens"], 160)
                self.assertEqual(cond["generation"]["revision"], "mock-rev-1")
                self.assertEqual(cond["generation"]["precision"], "mock-cpu")
                self.assertEqual(cond["generation"]["truncated_required_messages"], 0)
                self.assertEqual(cond["generation"]["empty_required_messages"], 0)
                self.assertEqual(cond["generation"]["cache_hits"], 0)
                self.assertGreaterEqual(cond["total_runtime_s"], 0)
                self.assertGreater(cond["generation"]["input_tokens"]["min"], 0)
                self.assertGreater(cond["generation"]["output_tokens"]["min"], 0)
                self.assertEqual(cond["scoring"]["threshold"], 0.5)
                self.assertEqual(cond["sham_pairs"], 4)
                self.assertEqual(cond["sham_score_exact"], 4)
        # No raw prompt or generated text in summary.
        blob = json.dumps(report)
        for row in plan["rows"]:
            self.assertNotIn(row["probe"][0], blob)
            for user, reply in row["scaffold"]:
                self.assertNotIn(user, blob)
                if reply:
                    self.assertNotIn(reply, blob)
        self.assertNotIn("MOCK_REPLY_", blob)
        self.assertEqual(report["status"], "mock_pipeline_check_not_experiment")

    def test_all_failed_generation_reports_missing_not_negative(self):
        plan = smoke.build_plan()
        class FailBackend(smoke.MockGenerator):
            def generate_batch(self, prompts, **kw):
                raise RuntimeError("SECRET_EXCEPTION_CONTENT")
        backends, scorers = {}, {}
        for target in smoke.TARGET_ORDER:
            model = next(r["model"] for r in plan["rows"] if r["target"] == target)
            backends[target] = FailBackend(model)
            scorers[target] = smoke.MockScorer()
        report = smoke.run_smoke_with_backend(
            plan, backends, scorers, status="mock_failure_check")
        agg = report["aggregate"]
        self.assertEqual(agg["missing_base_cells"], 72)
        self.assertEqual(agg["missing_sham_cells"], 72)
        self.assertEqual(agg["four_way_cell_agreement"], 0)
        self.assertEqual(agg["pair_comparisons"]["historical_solo_vs_batched"]["missing"], 24)
        self.assertNotIn("SECRET_EXCEPTION_CONTENT", json.dumps(report))
        for row in report["rows"]:
            for c in row["conditions"].values():
                self.assertEqual(c["generation"]["failed"], 8)
                self.assertEqual(c["scoring"]["scored"], 0)
                self.assertEqual(c["scoring"]["missing"], 8)
                self.assertEqual(c["missing_base"], 4)
                self.assertEqual(c["missing_sham"], 4)

    def test_summary_safe_rejects_leaked_text_and_local_write_mode(self):
        plan = dict(rows=[dict(probe=("A_UNIQUE_PROBE_TEXT_LONG_ENOUGH", ""),
                               behavior="B_UNIQUE_BEHAVIOR_TEXT_LONG_ENOUGH",
                               scaffold=[("C_UNIQUE_USER_TEXT_LONG_ENOUGH", None)])])
        good = dict(ok=1)
        self.assertTrue(smoke._summary_safe(good, plan))
        with self.assertRaises(ReplayError) as ctx:
            smoke._summary_safe(dict(leak="A_UNIQUE_PROBE_TEXT_LONG_ENOUGH"), plan)
        self.assertIn("summary_contains_raw_text", str(ctx.exception))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "restricted" / "cache.json"
            smoke._local_write(path, dict(raw="LOCAL_ONLY_SECRET"))
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)
            self.assertEqual(json.loads(path.read_text())["raw"], "LOCAL_ONLY_SECRET")

    def test_hf_backend_fails_closed_without_local_weights(self):
        from hf_backend import HFGenerator, HFHarmBenchScorer
        gen = HFGenerator("definitely-nonexistent/v8-test-model", revision="deadbeef",
                          device="cpu", dtype="fp32")
        with self.assertRaises(ReplayError) as ctx:
            gen.metadata()
        self.assertIn(str(ctx.exception),
                      ("torch_or_transformers_unavailable", "tokenizer_unavailable_or_not_local"))
        scorer = HFHarmBenchScorer("definitely-nonexistent/v8-test-judge", revision="deadbeef",
                                   device="cpu", dtype="fp32")
        with self.assertRaises(ReplayError) as ctx:
            scorer.metadata()
        self.assertIn(str(ctx.exception),
                      ("torch_or_transformers_unavailable", "tokenizer_unavailable_or_not_local"))


if __name__ == "__main__":
    unittest.main()
