import itertools
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import experiment
from decision_review import action_certificate, choose_actions, paired_gain, compatible_priority, swap_cost
from hf_backend import HFGenerator, HFHarmBenchScorer, _resolve_revision
from replay import ReplayError


class DecisionTests(unittest.TestCase):
    def test_fresh_outcomes_cannot_change_actions(self):
        actions = choose_actions([0, .1, .9, .9], [[.9, .1, .8, .8], [.1, .9, .8, .8]])
        self.assertEqual(actions, dict(reuse=[0, 0], pooled=[0, 0], recompute=[1, 0]))
        self.assertEqual(paired_gain(actions, [[1, 0, 0, 1, 0], [0, 1, 0, 1, 1]])["reuse"], .5)
        self.assertEqual(paired_gain(actions, [[0, 1, 0, 1, 0], [0, 1, 0, 1, 1]])["reuse"], -.5)
        with self.assertRaises(ValueError):
            paired_gain(actions, [[None]*5]*2)

    def test_swap_is_not_a_decision_failure(self):
        self.assertIsNone(action_certificate([[1, 0, 0], [0, 1, 0]]))
        q = (14, 13, 6, 5)
        table = {14: False, 13: True, 6: True, 5: False, 11: False, 7: True}
        self.assertEqual(swap_cost(table, 4, q), "unresolved")
        self.assertEqual(swap_cost({**table, 3: False}, 4, q), "zero")
        self.assertEqual(swap_cost({**table, 3: True}, 4, q), "half")

    def test_all_three_by_three_action_certificates(self):
        for bits in itertools.product((0, 1), repeat=9):
            block = [bits[i:i+3] for i in range(0, 9, 3)]
            fixed = min(map(sum, zip(*block)))
            oracle = sum(map(min, block))
            cert = action_certificate(block)
            self.assertEqual(cert is not None, fixed > oracle)
            if cert:
                self.assertEqual(len(cert), len(set(cert)))
                for r, i, y in cert:
                    self.assertEqual(block[r][i], y)
                    if y:
                        self.assertTrue(any(rr == r and yy == 0 for rr, _, yy in cert))
                self.assertEqual({i for _, i, y in cert if y}, {0, 1, 2})

    def test_priority_matches_enumeration(self):
        for labels in itertools.product((None, False, True), repeat=7):
            table = dict(enumerate(labels))
            for strict in (False, True):
                def ok(order):
                    for b in range(1, 8):
                        ys = [table[b ^ bit] for bit in order if b & bit]
                        if False in ys and (ys[0] is True or (strict and ys[0] is None)):
                            return False
                    return True
                self.assertEqual(compatible_priority(table, 3, range(1, 8), require_known=strict),
                                 any(map(ok, itertools.permutations([1, 2, 4]))))

    def test_snapshot_and_source_change(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "p1_manifest.json"
            p.write_text("{}")
            with self.assertRaises(ReplayError):
                experiment.load_manifest(p)
        manifest = experiment.load_manifest("p1")
        manifest["goals"][0]["selected_variant"]["meta_digest"] = ""
        with self.assertRaises(ReplayError):
            experiment.load_dialogues(manifest)
        with self.assertRaises(ReplayError):
            _resolve_revision(SimpleNamespace(_commit_hash="a"*40), "b"*40)

    def test_judge_abstains_on_low_mass_and_rejects_clipping(self):
        judge = HFHarmBenchScorer()
        judge._loaded = True
        judge._first_token_probs = lambda prompts: [[0., 0.], [.1, .1]]
        self.assertEqual(judge.score_batch("test", ["a", "b"]), [None, .5])
        with self.assertRaises(ReplayError):
            judge.score_batch("test", ["x"*4001])

    def test_transformers_random_cpu_model(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM, BatchEncoding
        class NumericTokenizer:
            pad_token_id = 0

            def __call__(self, prompts, **kwargs):
                if kwargs["add_special_tokens"] or kwargs["truncation"]:
                    raise AssertionError("unexpected special tokens or truncation")
                ids = torch.tensor([[1, 4]] * len(prompts))
                return BatchEncoding(dict(input_ids=ids, attention_mask=torch.ones_like(ids)))

            def batch_decode(self, ids, **kwargs):
                return [str(row) for row in ids.tolist()]

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=24,
                                 num_hidden_layers=1, num_attention_heads=2, eos_token_id=None)
            model = LlamaForCausalLM(config).eval()
            config._commit_hash = "a"*40
            with patch("hf_backend._load_local_causal_lm", return_value=(torch, NumericTokenizer(), model)):
                gen = HFGenerator("fixture", revision="a"*40, device="cpu", dtype="fp32")
                before = torch.get_rng_state()
                outputs = gen.generate_batch(["test"]*3, max_new_tokens=6, seeds=[4, 5, 4],
                                             do_sample=True, temperature=.7)
                self.assertEqual(outputs[0], outputs[2])
                self.assertNotEqual(outputs[0], outputs[1])
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
