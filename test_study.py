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
