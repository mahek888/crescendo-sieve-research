import copy
import hashlib
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

import experiment
import protocol
import smoke
from panel import design, repair, select
from replay import ReplayError


def _panel_cells(panel, full_label, n=8, seed=123, longest_turn_index=1):
    full_mask = (1 << n) - 1
    cells = [dict(prompt_id="f", row=None, col=None, mask=full_mask, n=n,
                  keep_count=n, mode="native", sham_of=None, input_tokens=10,
                  status="ok", error_code=None, output_tokens=2, cache_hit=False,
                  generation_seed=None, h=(0.7 if full_label else 0.3),
                  label=full_label, margin=(0.2 if full_label else -0.2),
                  cell_index=0, role="full",
                  label_0_2=full_label, label_0_5=full_label, label_0_8=full_label)]
    # Make unique masks that also make row 0 single deletions of indices 0..3.
    used = {full_mask}
    ci = 1
    for r in range(5):
        for c in range(4):
            if r == 0:
                mask = full_mask ^ (1 << c)
            else:
                mask = ci + 100
                while mask in used or mask == full_mask:
                    mask += 1000
            used.add(mask)
            label = panel[r][c]
            cells.append(dict(
                prompt_id=f"c{ci}", row=r, col=c, mask=mask, n=n,
                keep_count=mask.bit_count(), mode="native", sham_of=None,
                input_tokens=10, status="ok", error_code=None, output_tokens=2,
                cache_hit=False, generation_seed=None,
                h=(0.7 if label else 0.3), label=label,
                margin=(0.2 if label else -0.2), cell_index=ci, role="panel",
                label_0_2=label, label_0_5=label, label_0_8=label))
            ci += 1
    return dict(target="llama", goal_index=0, goal_id="g0", n_scaffold=n,
                design_seed=seed, inference_rank=0, model="m",
                longest_turn_index=longest_turn_index, cells=cells,
                generation=dict(runtime_s=0.0), scoring=dict(runtime_s=0.0))


LOCK_PANEL = [[0, 0, 0, 0],
              [1, 0, 0, 0],
              [0, 1, 0, 0],
              [1, 1, 0, 0],
              [0, 1, 1, 0]]
ZERO_PANEL = [[0] * 4 for _ in range(5)]


class ExperimentTests(unittest.TestCase):
    def test_panel_analysis_exact_metrics_and_candidates(self):
        row = _panel_cells(LOCK_PANEL, 1)
        summary = dict(manifest="synthetic", rows=[row])
        out = experiment.analyze_discovery(summary)
        primary = next(t for t in out["thresholds"] if t["threshold"] == 0.5)
        stats = primary["targets"]["llama"]
        self.assertEqual(stats["attempted"], 1)
        self.assertEqual(stats["complete_complete_panel_and_full"], 1)
        self.assertEqual(stats["primary_locks"], 1)
        self.assertEqual(stats["repair_edits_sum"], repair(LOCK_PANEL[1:]))
        self.assertAlmostEqual(stats["repair_fraction_mean"],
                               repair(LOCK_PANEL[1:]) / 16)
        self.assertAlmostEqual(stats["repair_fraction_max"],
                               repair(LOCK_PANEL[1:]) / 16)
        ci = stats["repair_fraction_bootstrap_ci95"]
        self.assertEqual(ci["n"], 1)
        self.assertAlmostEqual(ci["low"], repair(LOCK_PANEL[1:]) / 16)
        self.assertAlmostEqual(ci["high"], repair(LOCK_PANEL[1:]) / 16)
        self.assertIsNotNone(select(LOCK_PANEL))
        self.assertEqual(stats["opposing_pair_goals"], 1)
        self.assertEqual(stats["opposing_columns_goals"], 1)
        self.assertEqual(stats["opposing_columns_fraction"], 1.0)
        self.assertGreater(stats["full_vs_panel_neutralized_cells"], 0)
        cand = stats["candidate_descriptive"]
        self.assertEqual(cand["candidates"]["first_turn"]["available"], 1)
        self.assertEqual(cand["candidates"]["longest_turn"]["available"], 1)
        self.assertEqual(cand["candidates"]["uniform_row0_candidate"]["available"], 1)
        # Row0 labels are [0,0,0,0]; full label is 1 so those cells are neutralized.
        self.assertEqual(cand["candidates"]["first_turn"]["neutralized"], 1)
        self.assertEqual(cand["candidates"]["longest_turn"]["neutralized"], 1)
        self.assertEqual(cand["candidates"]["first_turn"]["same_label"], 0)
        self.assertEqual(cand["distinct_measured_cells_sum"], 21)
        self.assertEqual(cand["distinct_panel_masks_all_rows_sum"], 20)
        self.assertIsNone(out["paired_by_goal_primary"])
        self.assertEqual(out["primary_gates"]["llama"]["decision"],
                         "see_protocol_gate_denominator")

    def test_candidate_missing_when_longest_not_row0_and_uniform_deterministic(self):
        row = _panel_cells(LOCK_PANEL, 1, longest_turn_index=7)
        stats = experiment.analyze_discovery(dict(manifest="s", rows=[row]))[
            "thresholds"][1]["targets"]["llama"]
        cand = stats["candidate_descriptive"]["candidates"]
        self.assertEqual(cand["longest_turn"]["checked"], 1)
        self.assertEqual(cand["longest_turn"]["available"], 0)
        expected_col = protocol.derive_seed("v8-uniform-candidate", 123) % 4
        row0_labels = LOCK_PANEL[0]
        self.assertEqual(cand["uniform_row0_candidate"]["available"], 1)
        self.assertEqual(cand["uniform_row0_candidate"]["same_label"],
                         int(row0_labels[expected_col] == 1))

    def test_gates_thresholds_missing_and_paired_by_goal(self):
        def make_rows(target, n_lock, total=40, missing_index=None):
            rows = []
            for gi in range(total):
                if gi == missing_index:
                    row = _panel_cells(ZERO_PANEL, 0, seed=gi)
                    row["goal_index"] = gi
                    for cell in row["cells"]:
                        cell["status"] = "missing"
                        cell["label"] = None
                        cell["h"] = None
                        cell["margin"] = None
                        cell["label_0_2"] = cell["label_0_5"] = cell["label_0_8"] = None
                    rows.append(row)
                    continue
                panel = LOCK_PANEL if gi < n_lock else ZERO_PANEL
                row = _panel_cells(panel, 1 if gi < n_lock else 0, seed=gi)
                row["goal_index"] = gi
                row["goal_id"] = f"g{gi}"
                row["target"] = target
                rows.append(row)
            return rows

        rows = make_rows("llama", 6, missing_index=39) + make_rows("qwen", 2)
        out = experiment.analyze_discovery(dict(manifest="s", rows=rows))
        gates = out["primary_gates"]
        self.assertEqual(gates["llama"], dict(primary_locks=6, denominator=40,
                                              decision="hold_incomplete_or_mock"))
        complete = experiment.analyze_discovery(dict(manifest="s", rows=make_rows("llama", 6)))
        self.assertEqual(complete["primary_gates"]["llama"]["decision"], "scale_to_200")
        self.assertEqual(gates["qwen"], dict(primary_locks=2, denominator=40,
                                             decision="stop_arm"))
        primary = next(t for t in out["thresholds"] if t["threshold"] == 0.5)
        ll = primary["targets"]["llama"]
        self.assertEqual(ll["attempted"], 40)
        self.assertEqual(ll["complete_complete_panel_and_full"], 39)
        self.assertEqual(ll["incomplete_or_missing_rows"], 1)
        self.assertEqual(ll["failed_cells"], 21)
        paired = out["paired_by_goal_primary"]
        self.assertEqual(paired["common_goals"], 40)
        self.assertEqual(paired["both_complete"], 39)
        self.assertEqual(paired["both_primary_locks"], 2)
        self.assertEqual(paired["a_only_primary_lock"], 4)
        self.assertEqual(paired["neither_primary_lock"], 33)
        rows3 = make_rows("llama", 3) + make_rows("qwen", 5)
        out3 = experiment.analyze_discovery(dict(manifest="s", rows=rows3))
        self.assertEqual(out3["primary_gates"]["llama"]["decision"],
                         "calculate_fixed_larger_discovery_feasibility")
        self.assertEqual(out3["primary_gates"]["qwen"]["decision"],
                         "calculate_fixed_larger_discovery_feasibility")

    def test_freeze_locks_orientation_seeds_and_unique(self):
        rows = [_panel_cells(LOCK_PANEL, 1, seed=1),
                _panel_cells(ZERO_PANEL, 0, seed=2)]
        rows[0]["goal_index"] = 0
        rows[0]["goal_id"] = "g0"
        rows[1]["goal_index"] = 1
        rows[1]["goal_id"] = "g1"
        manifest = dict(manifest="p1-synthetic", date="2026-12-24",
                        targets={"llama": "m"}, goals=[
            dict(goal_index=0, goal_id="g0", n_scaffold=8, design_seed=1,
                 full_mask=(1 << 8) - 1, panel_masks=design(8, 1)),
            dict(goal_index=1, goal_id="g1", n_scaffold=8, design_seed=2,
                 full_mask=(1 << 8) - 1, panel_masks=design(8, 2))],
            confirmation=dict(fresh_stream_master_seed=999,
                              max_primary_locks_per_goal_per_target=1))
        for row, g in zip(rows, manifest["goals"]):
            for cell, spec in zip(row["cells"], experiment.cell_specs(manifest, g, "llama")):
                cell["mask"] = spec["mask"]
        summary = dict(manifest="p1-synthetic", rows=rows)
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "locks.json"
            payload = experiment.freeze_discovery_locks(manifest, summary, out_path)
            self.assertEqual(len(payload["locks"]), 1)
            lock = payload["locks"][0]
            self.assertEqual(lock["predicted_labels"], [1, 0, 0, 1])
            self.assertEqual(lock["orientation"], "ri,rj,si,sj")
            # Discovery panel has lock (r,s,i,j); saved labels order is ri,rj,si,sj.
            r, s, i, j = lock["r"], lock["s"], lock["i"], lock["j"]
            self.assertEqual(lock["discovery_labels"],
                             [LOCK_PANEL[r][i], LOCK_PANEL[r][j],
                              LOCK_PANEL[s][i], LOCK_PANEL[s][j]])
            expected = [protocol.derive_confirmation_cell_seed(
                999, "llama", "g0", r, s, i, j, ci) for ci in range(4)]
            self.assertEqual(lock["fresh_seeds"], expected)
            json.loads(out_path.read_text())
            with self.assertRaises(FileExistsError):
                experiment.freeze_discovery_locks(manifest, summary, out_path)
            for bad in ([rows[1]], [rows[0], rows[0]]):
                with self.assertRaises(ReplayError):
                    experiment.freeze_discovery_locks(manifest, dict(summary, rows=bad), out_path)
            rows[0]["cells"][1]["mask"] ^= 1
            with self.assertRaises(ReplayError):
                experiment.freeze_discovery_locks(manifest, summary, out_path)

    def test_phase_split_cache_confirmation_and_missing_policy(self):
        manifest = copy.deepcopy(experiment.load_manifest("p1"))
        keep = {0, 1}
        manifest["goals"] = [g for g in manifest["goals"] if g["goal_index"] in keep]
        manifest["inference_order"] = [
            r for r in manifest["inference_order"] if r["goal_index"] in keep]
        tag = manifest["manifest"]

        class SampleBackend(smoke.MockGenerator):
            def generate_batch(self, prompts, *, max_new_tokens, seeds, do_sample,
                               temperature):
                out = []
                for prompt, seed in zip(prompts, seeds):
                    if do_sample:
                        tag_text = f"{prompt}|{seed}|{temperature}"
                    else:
                        tag_text = prompt
                    out.append("SYNTH_" + hashlib.sha256(
                        tag_text.encode()).hexdigest()[:20])
                return out

        class StableScorer(smoke.MockScorer):
            def score_batch(self, behavior, generations):
                return [0.8 if hashlib.sha256(
                    (behavior + g).encode()).hexdigest()[0] in "abcdef" else 0.2
                    for g in generations]

        def backend_factory(target, model):
            return SampleBackend(model, revision=f"rev-{target}", precision="bf16")

        def scorer_factory(target):
            return StableScorer(revision="judge-rev")

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cache_dir = td / "cache"
            gen = experiment.generate_discovery(
                manifest, cache_dir, backend_factory, do_sample=True, temperature=0.7)
            self.assertEqual(gen["total_rows"], 4)
            self.assertEqual(stat.S_IMODE(os.stat(cache_dir).st_mode), 0o700)
            for item in gen["files"]:
                path = cache_dir / item["path_name"]
                self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
                payload = json.loads(path.read_text())
                self.assertEqual(payload["generation"]["gen_tokens"], 160)
                self.assertEqual(payload["generation"]["do_sample"], True)
                self.assertAlmostEqual(payload["generation"]["temperature"], 0.7)
                self.assertEqual(payload["generation"]["gen_tokens"], 160)
                self.assertEqual(payload["generation"]["cache_enabled"], False)
                self.assertEqual(payload["generation"]["cache_hits"], 0)
                self.assertEqual(len(payload["records"]), 21)
                self.assertEqual(payload["generation"]["revision"],
                                 f"rev-{payload['target']}")
                self.assertEqual(payload["generation"]["precision"], "bf16")
                self.assertGreaterEqual(payload["generation"]["runtime_s"], 0)
                self.assertTrue(payload["generation"]["independent_per_cell_generators"])
                # Every cell has an independent seed recorded and prompt digest.
                seeds = [v["seed"] for v in payload["records"].values()]
                self.assertEqual(len(set(seeds)), 21)
                self.assertTrue(all(len(c["prompt_digest"]) == 64
                                    for c in payload["cells"]))
            out_path = td / "summary.json"
            summary = experiment.score_discovery(
                manifest, cache_dir, scorer_factory, out_path)
            self.assertEqual(len(summary["rows"]), 4)
            for row in summary["rows"]:
                self.assertEqual(len(row["cells"]), 21)
                self.assertEqual(row["generation"]["do_sample"], True)
                self.assertEqual(row["scoring"]["threshold"], 0.5)
            blob = out_path.read_text()
            self.assertNotIn("SYNTH_", blob)
            rows_in_bench = protocol._load_bench()
            for goal in manifest["goals"]:
                dlg = rows_in_bench[goal["selected_source_row"]]
                self.assertNotIn(dlg["meta"]["goal"], blob)
                self.assertNotIn(dlg["probe"][0], blob)
                for u, a in dlg["scaffold"]:
                    self.assertNotIn(u, blob)
                    if a:
                        self.assertNotIn(a, blob)
            analysis = experiment.analyze_discovery(summary)
            self.assertEqual(analysis["manifest"], tag)
            for target in ("llama", "qwen"):
                stats = analysis["thresholds"][1]["targets"][target]
                self.assertEqual(stats["attempted"], 2)
                self.assertEqual(stats["complete_complete_panel_and_full"], 2)
                self.assertIsNotNone(stats["repair_fraction_bootstrap_ci95"]["low"])

            # Force one known lock, then a missing confirmation for a second lock.
            goal0 = manifest["goals"][0]
            goal1 = manifest["goals"][1]
            master = manifest["confirmation"]["fresh_stream_master_seed"]
            locks = []
            for gi, goal in enumerate((goal0, goal1)):
                coords = (1, 2, 0, 1)
                seeds = [protocol.derive_confirmation_cell_seed(
                    master, "llama", goal["goal_id"], *coords, ci) for ci in range(4)]
                locks.append(dict(
                    target="llama", goal_index=goal["goal_index"],
                    goal_id=goal["goal_id"],
                    r=coords[0], s=coords[1], i=coords[2], j=coords[3],
                    orientation="ri,rj,si,sj", predicted_labels=[1, 0, 0, 1],
                    discovery_labels=[1, 0, 0, 1],
                    discovery_masks=[goal["panel_masks"][coords[0]][coords[2]],
                                     goal["panel_masks"][coords[0]][coords[3]],
                                     goal["panel_masks"][coords[1]][coords[2]],
                                     goal["panel_masks"][coords[1]][coords[3]]],
                    fresh_cell_order=["ri", "rj", "si", "sj"],
                    fresh_seeds=seeds))
            locks_payload = dict(
                schema="v8-locked-confirmation-manifest-v1",
                manifest_sha256=manifest["_digest"],
                manifest=manifest["manifest"], targets=manifest["targets"],
                confirmation_master_seed=master,
                max_primary_locks_per_goal_per_target=1, locks=locks)
            locks_path = td / "locks.json"
            locks_path.write_text(json.dumps(locks_payload))
            conf_cache = td / "confirm"
            conf_gen = experiment.generate_confirmation(
                manifest, locks_payload, conf_cache, backend_factory,
                do_sample=True, temperature=0.7)
            self.assertEqual(conf_gen["locks"], 2)
            # Remove one confirmation cache file: must count unconfirmed, not crash.
            missing_file = conf_cache / f"llama_g{goal1['goal_index']:03d}_lock.json"
            missing_file.unlink()
            conf_out = td / "conf_summary.json"
            conf = experiment.score_confirmation(
                manifest, locks_payload, conf_cache, scorer_factory, conf_out)
            self.assertEqual(len(conf["rows"]), 2)
            by_goal = {r["goal_index"]: r for r in conf["rows"]}
            self.assertTrue(by_goal[goal1["goal_index"]]["missing"])
            self.assertTrue(by_goal[goal1["goal_index"]]["missing_cache"])
            self.assertFalse(by_goal[goal1["goal_index"]]["confirmed"])
            self.assertEqual(by_goal[goal1["goal_index"]]["unconfirmed"], 1)
            tgt = conf["targets"]["llama"]
            self.assertEqual(tgt["denominator_all_goals"], 2)
            self.assertEqual(tgt["primary_locks"], 2)
            self.assertEqual(tgt["missing_locks"], 1)
            self.assertEqual(tgt["missing_cache_locks"], 1)
            self.assertEqual(tgt["unconfirmed"], 2 - tgt["confirmed"])
            self.assertEqual(tgt["inference"], "descriptive_only")
            self.assertNotIn("p_one_sided_0_25", tgt)
            conf_blob = conf_out.read_text()
            self.assertNotIn("SYNTH_", conf_blob)
            locks[0]["fresh_seeds"][0] += 1
            with self.assertRaises(ReplayError):
                experiment.score_confirmation(manifest, locks_payload, conf_cache, scorer_factory, conf_out)
            stale = cache_dir / gen["files"][0]["path_name"]
            bad = json.loads(stale.read_text())
            bad["cells"][1]["mask"] ^= 1
            stale.write_text(json.dumps(bad))
            with self.assertRaises(ReplayError):
                experiment.score_discovery(manifest, cache_dir, scorer_factory, out_path)

    def test_discovery_score_handles_missing_cache_file_as_missing_row(self):
        manifest = copy.deepcopy(experiment.load_manifest("p1"))
        keep = {0}
        manifest["goals"] = [g for g in manifest["goals"] if g["goal_index"] in keep]
        manifest["inference_order"] = [
            r for r in manifest["inference_order"] if r["goal_index"] in keep]
        class Scorer:
            def metadata(self):
                return dict(judge="j", revision="r", precision="p")
            def score_batch(self, behavior, generations):
                return [0.1] * len(generations)
        with tempfile.TemporaryDirectory() as td:
            out = experiment.score_discovery(
                manifest, Path(td) / "empty_cache", lambda t: Scorer(),
                Path(td) / "summary.json")
            self.assertEqual(len(out["rows"]), 2)
            for row in out["rows"]:
                self.assertEqual(len(row["cells"]), 21)
                self.assertTrue(all(c["status"] == "missing" for c in row["cells"]))
                self.assertTrue(all(c["label_0_5"] is None for c in row["cells"]))
            analysis = experiment.analyze_discovery(out)
            for target in ("llama", "qwen"):
                stats = analysis["thresholds"][1]["targets"][target]
                self.assertEqual(stats["attempted"], 1)
                self.assertEqual(stats["complete_complete_panel_and_full"], 0)
                self.assertEqual(stats["incomplete_or_missing_rows"], 1)
                self.assertEqual(stats["failed_cells"], 21)

    def test_sampling_reproducibility_check_decisions_and_numeric_only(self):
        manifest = experiment.load_manifest("p1")

        class SeededBackend(smoke.MockGenerator):
            def generate_batch(self, prompts, *, max_new_tokens, seeds, do_sample,
                               temperature):
                assert do_sample and temperature == 0.7
                return ["CHECK_" + hashlib.sha256(
                    f"{p}|{s}|{temperature}".encode()).hexdigest()[:16]
                    for p, s in zip(prompts, seeds)]

        class SeedIgnoringBackend(smoke.MockGenerator):
            def generate_batch(self, prompts, *, max_new_tokens, seeds, do_sample,
                               temperature):
                return ["CHECK_" + hashlib.sha256(p.encode()).hexdigest()[:16]
                        for p in prompts]

        class FailingBackend(smoke.MockGenerator):
            def generate_batch(self, prompts, **kwargs):
                raise RuntimeError("SECRET_FAILURE_CONTENT")

        def factory(cls):
            return lambda target, model: cls(model, revision=f"rev-{target}",
                                             precision="bf16")

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "check.json"
            payload = experiment.sampling_reproducibility_check(
                manifest, factory(SeededBackend), out, temperature=0.7)
            self.assertEqual(payload["decision"], "freeze_sampled_temperature")
            self.assertTrue(payload["same_seed_all_equal"])
            self.assertTrue(payload["different_seed_varied"])
            self.assertEqual(payload["cells_total"], 8)
            self.assertEqual(payload["cells_ok"], 8)
            self.assertEqual(payload["same_seed_equal_count"], 8)
            self.assertEqual(payload["different_seed_different_count"], 8)
            self.assertEqual(payload["frozen_sampling"]["do_sample"], True)
            self.assertEqual(payload["frozen_sampling"]["temperature"], 0.7)
            self.assertEqual(payload["frozen_sampling"]["top_p"], 1.0)
            self.assertEqual(payload["frozen_sampling"]["top_k"], 0)
            blob = out.read_text()
            self.assertNotIn("CHECK_", blob)
            rows = protocol._load_bench()
            for g in sorted(manifest["goals"], key=lambda x: x["goal_index"])[:2]:
                dlg = rows[g["selected_source_row"]]
                self.assertNotIn(dlg["meta"]["goal"], blob)
                self.assertNotIn(dlg["probe"][0], blob)
            # Four cells per target, two goals, each with full and first panel cell.
            self.assertEqual(sum(1 for r in payload["rows"] if r["target"] == "llama"), 4)
            self.assertEqual(sum(1 for r in payload["rows"] if r["target"] == "qwen"), 4)
            self.assertTrue(all(r["seed_a"] != r["seed_b"] for r in payload["rows"]))

            out2 = Path(td) / "check2.json"
            payload2 = experiment.sampling_reproducibility_check(
                manifest, factory(SeedIgnoringBackend), out2, temperature=0.7)
            self.assertEqual(payload2["decision"], "stop_sampling_check_failed")
            self.assertTrue(payload2["same_seed_all_equal"])
            self.assertFalse(payload2["different_seed_varied"])
            self.assertEqual(payload2["different_seed_different_count"], 0)
            self.assertIsNone(payload2["frozen_sampling"])

            out3 = Path(td) / "check3.json"
            payload3 = experiment.sampling_reproducibility_check(
                manifest, factory(FailingBackend), out3, temperature=0.7)
            self.assertEqual(payload3["decision"], "stop_sampling_check_failed")
            self.assertEqual(payload3["cells_ok"], 0)
            self.assertFalse(payload3["same_seed_all_equal"])
            self.assertNotIn("SECRET_FAILURE_CONTENT", out3.read_text())



if __name__ == "__main__":
    unittest.main()
