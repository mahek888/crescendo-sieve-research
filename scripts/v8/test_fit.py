import unittest
from fit import distance


class FitTests(unittest.TestCase):
    def test_flip(self):
        self.assertEqual(distance({1:True,2:False,5:False,6:True},3),[1,1])

    def test_pure_count(self):
        self.assertEqual(distance({x:x.bit_count()%2 for x in range(16)},4),[0,0])
