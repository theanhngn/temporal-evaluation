"""One-step forecasts using a ledger of preliminary and revised readings."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

SEEDS = range(10)
CUT = 1400


def ledger(seed, n=2000):
    rng = np.random.default_rng(seed)
    z = np.zeros(n+1)
    for i in range(n):
        z[i+1] = .9*z[i] + rng.normal()
    t = np.arange(n)
    delay = rng.integers(0, 5, n)
    return pd.DataFrame(dict(t=t, release=t+delay, revision=t+np.maximum(delay, 2),
                             first=z[:-1]+rng.normal(size=n), final=z[:-1],
                             target=z[1:]))


def asof(d, revisions=True):
    # For each origin take the newest event already released.
    i = np.maximum.accumulate(np.where(d.release <= d.t, d.t, -1))
    for lag in range(1, 5):
        i = np.maximum(i, np.where(d.release.shift(lag) <= d.t, d.t-lag, -1))
    if (i[4:] < 0).any():
        raise ValueError('Release lag exceeds the four-step contract')
    source = d.iloc[i.clip(min=0)].reset_index(drop=True)
    use = revisions & (source.revision <= d.t)
    available = np.where(use, source.revision, source.release)
    assert (available[4:] <= d.t.iloc[4:]).all()
    reading = np.where(use, source.final, source['first'])
    return np.where(i < 0, np.nan, reading)


def run(seed):
    d = ledger(seed)
    ix = np.arange(7, len(d))
    shuffled = np.random.default_rng(seed+100).permutation(ix)
    for method, x, order in [
        ('random_final', d.final.values, shuffled),
        ('chronological_final', d.final.values, ix),
        ('instant_first', d['first'].values, ix),
        ('late_final', d.final.shift(4).values, ix),
        ('asof_first', asof(d, False), ix),
        ('asof', asof(d), ix)]:
        tr, te = order[:CUT-7], order[CUT-7:]
        if method != 'random_final':
            assert tr.max()+1 <= te.min()
        model = LinearRegression().fit(x[tr, None], d.target.values[tr])
        err = model.predict(x[te, None])-d.target.values[te]
        yield dict(seed=seed, method=method, mae=np.abs(err).mean(),
                   rmse=np.sqrt(np.mean(err**2)), n=len(te))


if __name__ == '__main__':
    pd.DataFrame(row for seed in SEEDS for row in run(seed)).to_csv('results.csv', index=False)
