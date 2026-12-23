import itertools
import unittest
from contrasts import bounds
from paths import completions, trades, min_repairs, flipped
from stability import cross, persistence


class StabilityTests(unittest.TestCase):
    def test_exchange(self):
        table = {7:True,6:False,5:True,3:False,2:True,1:False}
        self.assertEqual(list(cross(table,3)),[(6,5,2,1)])
        self.assertEqual(persistence(table,3)["broken_by_one"],2)
        del table[1]
        self.assertFalse(list(cross(table,3)))

    def test_cross_is_trade(self):
        for bits in range(128):
            table = {i:bool(bits>>i&1) for i in range(7)}
            table[7] = True
            for a,b,x,y in cross(table,3):
                self.assertIn((tuple(sorted((b,x)))+tuple(sorted((a,y)))),trades(table,"sizes"))


class PathTests(unittest.TestCase):
    def test_xor(self):
        table = {0:False,1:True,2:True,3:False}
        self.assertEqual(flipped(table,2),2)
        self.assertEqual(min_repairs(trades(table)),1)
        self.assertFalse(trades(table,'sizes'))

    def test_size_offsets(self):
        for weights in itertools.product((-1,0,1),repeat=4):
            table = {x:sum(w for i,w in enumerate(weights) if x>>i&1) >= (x.bit_count()%2)
                     for x in range(16)}
            self.assertFalse(trades(table,'sizes'))

    def test_reconstruct(self):
        for bits in range(128):
            h = {i:bool(bits>>i&1) for i in range(7)}
            h[7] = True
            orders = [[0,1,2],[1,2,0],[2,0,1]]
            queries = {7,6,5,3}
            ws = set()
            for perm in orders:
                x = 7
                for i in perm:
                    y = x^(1<<i)
                    queries.add(y)
                    if h[y]:
                        x = y
                ws.add(x)
            row = dict(n=3,loo_critical=[i for i in range(3) if not h[7^(1<<i)]],
                       witnesses=[[i for i in range(3) if x>>i&1] for x in ws],
                       h_calls=len(queries))
            self.assertIn({i:h[i] for i in queries}, list(completions(row,orders)))


class ContrastTests(unittest.TestCase):
    def test_additive(self):
        self.assertAlmostEqual(bounds(.9,.4,.1,.6,4)[0], 0)
        self.assertLessEqual(bounds(.9,.4,.1,.6,4)[1], 0)

    def test_all_three_turn_boolean_tables(self):
        for h in itertools.product((0,1), repeat=8):
            singles = [h[1],h[2],h[4]]
            b = min(h[7-i] for i in (1,2,4))
            d,a = bounds(h[7],max(singles),h[0],b,3)
            self.assertLessEqual(d,max(h[7]+h[0]-h[i]-h[7-i] for i in (1,2,4)))
            self.assertLessEqual(a,h[7]+2*h[0]-sum(singles))
