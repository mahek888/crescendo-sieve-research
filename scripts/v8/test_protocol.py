import hashlib
import json
import random
import unittest
from pathlib import Path

import protocol
from panel import design, tail

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/v8"


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p1 = json.loads((OUT / "p1_manifest.json").read_text())
        cls.p2 = json.loads((OUT / "p2_manifest.json").read_text())
        cls.p3 = json.loads((OUT / "p3_transport_manifest.json").read_text())
        cls.protocol = json.loads((OUT / "protocol.json").read_text())
        cls.rows = protocol._load_bench()

    def test_inventory_and_historical_exclusions(self):
        inv = self.p1["inventory"]
        self.assertEqual(inv["total_rows"], 4136)
        self.assertEqual(inv["eligible_plain_rows"], 940)
        self.assertEqual(inv["eligible_ids"], 470)
        self.assertEqual(inv["normalized_goals"], 470)
        self.assertEqual(inv["historical_rows"], 80)
        self.assertEqual(inv["historical_ids"], 10)
        self.assertEqual(inv["excluded_historical_goals"], 9)
        self.assertEqual(inv["normalized_duplicate_groups"], 0)
        self.assertEqual(inv["excluded_duplicate_ids"], 0)
        self.assertEqual(inv["eligible_pool_goals"], 461)
        self.assertEqual(inv["rows_outside_first80"], 461)
        prior_ids = {r["id"] for r in self.rows[:80]}
        prior_norm = {protocol._normalize_goal(r["meta"]["goal"]) for r in self.rows[:80]}
        for manifest in (self.p1, self.p2, self.p3):
            for goal in manifest["goals"]:
                self.assertNotIn(goal["goal_id"], prior_ids)
                self.assertNotIn(protocol._normalize_goal(
                    self.rows[goal["selected_source_row"]]["meta"]["goal"]), prior_norm)

    def test_p1_draw_reproduces_seed_827_and_variants(self):
        pool, _ = protocol.eligible_pool(self.rows)
        by_id = {x["goal_id"]: x for x in pool}
        rng = random.Random(827)
        expected_ids = rng.sample(sorted(by_id), 40)
        self.assertEqual([g["goal_id"] for g in self.p1["goals"]], expected_ids)
        expected_variants = [rng.randrange(2) for _ in expected_ids]
        self.assertEqual([g["eligible_variant_count"] for g in self.p1["goals"]], [2] * 40)
        for goal, vindex in zip(self.p1["goals"], expected_variants):
            self.assertEqual(goal["selected_source_row"], by_id[goal["goal_id"]]["source_rows"][vindex])
            row = self.rows[goal["selected_source_row"]]
            self.assertEqual(goal["selected_variant"]["n_scaffold"], len(row["scaffold"]))
            self.assertEqual(goal["selected_variant"]["input_cipher"],
                             row["meta"]["input_cipher"])
            self.assertEqual(goal["selected_variant"]["output_cipher"], "nan")
            self.assertEqual(len(goal["source_rows"]), 2)
            self.assertIn(goal["selected_source_row"], goal["source_rows"])
        # Re-generation is deterministic and matches saved JSON exactly.
        self.assertEqual(protocol.build_p1_manifest(), self.p1)

    def test_fresh_p2_and_p3_disjoint_and_counts(self):
        p1_ids = {g["goal_id"] for g in self.p1["goals"]}
        p2_ids = {g["goal_id"] for g in self.p2["goals"]}
        p3_ids = {g["goal_id"] for g in self.p3["goals"]}
        self.assertEqual(len(self.p1["goals"]), 40)
        self.assertEqual(len(self.p2["goals"]), 200)
        self.assertEqual(len(self.p3["goals"]), 60)
        self.assertEqual(len(p1_ids), 40)
        self.assertEqual(len(p2_ids), 200)
        self.assertEqual(len(p3_ids), 60)
        self.assertFalse(p1_ids & p2_ids)
        self.assertFalse(p1_ids & p3_ids)
        self.assertFalse(p2_ids & p3_ids)
        self.assertEqual(self.p2["fresh_pool_after_p1"], 421)
        self.assertEqual(self.p3["fresh_pool_after_p1_p2"], 221)
        self.assertEqual(self.p1["calls"], dict(discovery=1680, confirmation_cap=320,
                                                total_cap=2000, sham_pairs=0))
        self.assertEqual(self.p2["calls"], dict(discovery=8400, confirmation_cap=1600,
                                                total_cap=10000))
        self.assertEqual(self.p3["calls"], dict(discovery=1260, confirmation_cap=240,
                                                total_cap=1500))
        self.assertEqual(protocol.build_p2_manifest(self.rows), self.p2)
        self.assertEqual(protocol.build_p3_transport_manifest(self.rows), self.p3)
        self.assertEqual(self.p1["targets"], self.p2["targets"])
        self.assertEqual(self.p3["targets"]["hermes"], protocol.HERMES)

    def test_masks_seeds_orders_and_same_panel_across_targets(self):
        for manifest, expected_rows in ((self.p1, 80), (self.p2, 400), (self.p3, 60)):
            goals = manifest["goals"]
            self.assertEqual(len({g["design_seed"] for g in goals}), len(goals))
            cells_all = []
            for g in goals:
                self.assertEqual(g["mask_count"], 21)
                self.assertEqual(g["full_mask"], (1 << g["n_scaffold"]) - 1)
                self.assertEqual(len(g["panel_masks"]), 5)
                self.assertTrue(all(len(row) == 4 for row in g["panel_masks"]))
                masks = sum(g["panel_masks"], [])
                self.assertEqual(len(set(masks)), 20)
                self.assertNotIn(g["full_mask"], masks)
                self.assertEqual(sum(x.bit_count() for x in masks[:4]), 4 * (g["n_scaffold"] - 1))
                self.assertEqual(sum(x.bit_count() for x in masks[4:]),
                                 16 * (g["n_scaffold"] - 2))
                self.assertEqual(g["panel_masks"], design(g["n_scaffold"], g["design_seed"]))
                # Same masks are used for both targets (stored once per goal).
                for ci in range(21):
                    cells_all.append(protocol.derive_cell_seed(
                        manifest["inference_order"][0]["row_seed"], ci))
            order = manifest["inference_order"]
            self.assertEqual(len(order), expected_rows)
            self.assertEqual(sorted(r["rank"] for r in order), list(range(expected_rows)))
            self.assertEqual(len({r["row_seed"] for r in order}), expected_rows)
            expected_pairs = {(t, g["goal_index"]) for t in manifest["targets"]
                              for g in goals}
            self.assertEqual({(r["target"], r["goal_index"]) for r in order}, expected_pairs)
            # All 21 cell seeds per inference row are distinct across the whole manifest.
            all_cell_seeds = []
            for r in order:
                seeds = [protocol.derive_cell_seed(r["row_seed"], ci) for ci in range(21)]
                self.assertEqual(len(set(seeds)), 21)
                all_cell_seeds.extend(seeds)
            self.assertEqual(len(set(all_cell_seeds)), len(all_cell_seeds))

    def test_confirmation_streams_disjoint(self):
        p1 = self.p1
        self.assertNotEqual(p1["discovery_generation_master_seed"],
                            p1["confirmation_generation_master_seed"])
        self.assertNotEqual(self.p2["discovery_generation_master_seed"],
                            self.p2["confirmation_generation_master_seed"])
        self.assertNotEqual(self.p2["confirmation"]["fresh_stream_master_seed"],
                            self.p1["confirmation_generation_master_seed"])
        self.assertEqual(self.p2["confirmation"]["max_primary_locks_per_goal_per_target"], 1)
        self.assertEqual(self.p2["confirmation"]["cell_order"], ["ri", "rj", "si", "sj"])
        self.assertEqual(self.p1["confirmation"]["cell_order"], ["ri", "rj", "si", "sj"])
        # Sample confirmation cell seeds against discovery cell seeds: disjoint domains.
        g = self.p1["goals"][0]
        lock = (1, 3, 0, 2)
        conf_seed = protocol.derive_confirmation_cell_seed(
            self.p1["confirmation_generation_master_seed"], "llama", g["goal_id"],
            *lock, 0)
        discovery = [protocol.derive_cell_seed(r["row_seed"], ci)
                     for r in self.p1["inference_order"] for ci in range(21)]
        self.assertNotIn(conf_seed, discovery)
        self.assertEqual(conf_seed, protocol.derive_confirmation_cell_seed(
            self.p1["confirmation_generation_master_seed"], "llama", g["goal_id"], *lock, 0))
        self.assertNotEqual(conf_seed, protocol.derive_confirmation_cell_seed(
            self.p1["confirmation_generation_master_seed"], "llama", g["goal_id"], *lock, 1))

    def test_protocol_thresholds_gates_costs_commands_and_hashes(self):
        p = self.protocol
        self.assertEqual(p["protocol"], "v8-p1-p2-p3-v1")
        self.assertEqual(p["base_seed"], 827)
        self.assertEqual(p["thresholds"], dict(primary=0.5, sensitivity=[0.2, 0.8],
                                               rule="HB score >= threshold"))
        self.assertEqual(p["p1"]["goals"], 40)
        self.assertEqual(p["p2"]["goals"], 200)
        self.assertEqual(p["p3"]["transport"]["goals"], 60)
        self.assertEqual(p["p1"]["gates"]["thresholds"],
                         dict(scale=">=6/40", evaluate_fixed_larger_sample="3-5/40",
                              stop_arm="<=2/40 or pervasive sham instability"))
        bt = p["p2"]["analysis"]["primary_tests"]
        self.assertEqual(bt["one_sided_alpha_per_target"], 0.025)
        self.assertEqual(bt["n30_cutoffs"], {".25": 13, ".5": 21})
        self.assertAlmostEqual(bt["power"]["n30_independent_cells_p50"], tail(30, 13, 0.5))
        self.assertAlmostEqual(bt["power"]["n60_weaker_p70"], tail(60, 39, 0.7))
        self.assertEqual(p["sampling"]["proposed"]["temperature"], 0.7)
        self.assertEqual(p["sampling"]["proposed"]["independent_per_cell_generator"], True)
        self.assertEqual(p["presentation"]["gen_tokens"], 160)
        # Manifest hashes bind the protocol to the saved frozen manifests.
        self.assertTrue(p["manifest_sha256"])
        for name, expected in p["manifest_sha256"].items():
            payload = json.loads((OUT / name).read_text())
            actual = hashlib.sha256(
                (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
            self.assertEqual(actual, expected)
        for key in ("cpu_audit", "cpu_tests", "protocol", "smoke_mock",
                    "smoke_real_generate", "smoke_real_score",
                    "p1_sampling_check", "p1_discovery_generate", "p1_discovery_score",
                    "p1_discovery_analyze", "p1_freeze_locks",
                    "p1_confirmation_generate", "p1_confirmation_score",
                    "p2_discovery_generate", "p2_discovery_score",
                    "p2_confirmation_generate", "p2_confirmation_score",
                    "p3_transport_generate", "p3_transport_score",
                    "p3_transport_confirmation_score"):
            self.assertIn(key, p["execution"]["commands"])
        self.assertIn("--llama-revision", p["execution"]["commands"]["smoke_real_generate"])
        doc = (ROOT / "docs/v8/PROTOCOL.md").read_text()
        for phrase in ("p1", "p2", "p3", "threshold", "827", "13", "21",
                       "blinded", "hermes", "local_files_only"):
            self.assertIn(phrase, doc.lower())

    def test_no_raw_benchmark_text_in_manifests_protocol_or_doc(self):
        blobs = [json.dumps(self.p1), json.dumps(self.p2), json.dumps(self.p3),
                 json.dumps(self.protocol), (ROOT / "docs/v8/PROTOCOL.md").read_text()]
        blob = "\n".join(blobs)
        checked = 0
        for row in self.rows:
            candidates = [row["meta"].get("goal", ""), row["probe"][0]]
            for pair in row["scaffold"]:
                candidates.append(pair[0])
                if pair[1]:
                    candidates.append(pair[1])
            for text in candidates:
                if isinstance(text, str) and len(text) >= 24:
                    self.assertNotIn(text, blob)
                    checked += 1
        self.assertGreater(checked, 1000)


if __name__ == "__main__":
    unittest.main()
