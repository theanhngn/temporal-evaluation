import unittest
import numpy as np
from study import ledger, asof


class Vintage(unittest.TestCase):
    def test_against_exhaustive_search(self):
        d = ledger(1, 100)
        actual = asof(d)
        for t in d.t:
            visible = d[d.release <= t]
            if visible.empty:
                self.assertTrue(np.isnan(actual[t]))
            else:
                row = visible.iloc[-1]
                self.assertEqual(actual[t], row.final if row.revision <= t else row['first'])

    def test_future_revisions(self):
        d = ledger(7)
        before = asof(d)
        d.loc[d.revision > 500, 'final'] += 100
        np.testing.assert_equal(before[:501], asof(d)[:501])

    def test_bad_ledger(self):
        for col, value in [('release', 1), ('revision', 0), ('release', 8), ('t', 1)]:
            d = ledger(0)
            d.loc[2, col] = value
            with self.assertRaises(ValueError):
                asof(d)

    def test_simultaneous(self):
        d = ledger(2, 6)
        d.loc[:2, 'release'] = 2
        d.loc[:2, 'revision'] = 3
        self.assertTrue(np.isnan(asof(d)[:2]).all())
        self.assertEqual(asof(d)[2], d['first'][2])

    def test_target_information(self):
        d = ledger(2)
        np.testing.assert_array_equal(d.target[:-1], d.final[1:])
        before = asof(d)
        d['target'] = 0
        np.testing.assert_equal(before, asof(d))
