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


def asof(d, revisions=True, max_delay=4):
    """Dense integer clock starting at zero. Last released event wins ties."""
    t, release, revision = (d[c].to_numpy() for c in ['t','release','revision'])
    if not all(np.issubdtype(a.dtype, np.integer) for a in [t, release, revision]):
        raise ValueError('Use integer timestamps')
    if not len(t) or not np.array_equal(t, np.arange(len(t))):
        raise ValueError('Expected consecutive unique event times from zero')
    if (release < t).any() or (revision < release).any() or (release-t > max_delay).any():
        raise ValueError('Invalid publication order or delay')
    latest = np.full(len(t), -1)
    live = release < len(t)
    np.maximum.at(latest, release[live], t[live])
    ix = np.maximum.accumulate(latest)
    source = ix.clip(min=0)
    use = revisions & (revision[source] <= t)
    reading = np.where(use, d.final.to_numpy()[source], d['first'].to_numpy()[source])
    return np.where(ix < 0, np.nan, reading)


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
