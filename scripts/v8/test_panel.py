from itertools import product
import unittest
from panel import confirm, design, planning, repair, select, tail, score_locked


class PanelTests(unittest.TestCase):
    def test_invariants(self):
        masks = design(10,42)
        self.assertEqual(len(set(sum(masks,[]))),20)
        self.assertEqual([x.bit_count() for x in sum(masks,[])],[9]*4+[8]*16)

    def test_all_small(self):
        for flags in product((0,1),repeat=9):
            rows = [flags[:3],flags[3:6],flags[6:]]
            crossing = select(rows) or select(rows,base=True)
            self.assertEqual(repair(rows)>0, crossing is not None)
            if crossing:
                self.assertEqual(confirm(rows,crossing),4)
                self.assertEqual(confirm([[1-x for x in row] for row in rows],crossing),0)

    def test_tail(self):
        self.assertEqual(score_locked([1,0,0,1]),4)
        with self.assertRaises(ValueError):
            score_locked([1,0,None,1])
        self.assertAlmostEqual(tail(2,1,.25),.4375)
        self.assertLessEqual(planning(30)["null_tail"],.025)
        with self.assertRaises(ValueError):
            select([[1,None],[1,0]])
