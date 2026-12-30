"""Matched innovations, release quantiles and noise across all conditions."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from study import CUT, SEEDS, asof


def error(x, y):
    tr = slice(8, CUT)
    slope, intercept = np.polyfit(x[tr], y[tr], 1)
    return np.abs(slope*x[CUT:]+intercept-y[CUT:]).mean()


def grid(seed, n=2000):
    rng = np.random.default_rng(seed)
    shocks, noise = rng.normal(size=(2, n))
    u = rng.random(n)
    t = np.arange(n)
    for rho in [.5, .9, .98]:
        z = np.zeros(n+1)
        for i in range(n):
            z[i+1] = rho*z[i]+shocks[i]
        baseline = error(z[:-1], z[1:])
        for delay in [0, 1, 2, 4, 8]:
            release = t + (u*(delay+1)).astype(int)
            for sigma in [0, .5, 1, 2]:
                for lag in [0, 2, 8]:
                    d = pd.DataFrame(dict(t=t, release=release, revision=np.maximum(release,t+lag),
                                          first=z[:-1]+sigma*noise, final=z[:-1]))
                    mae = error(asof(d, max_delay=delay), z[1:])
                    yield dict(seed=seed, rho=rho, delay=delay, sigma=sigma, lag=lag,
                               mae=mae, excess=mae-baseline)


if __name__ == '__main__':
    d = pd.DataFrame(row for seed in SEEDS for row in grid(seed))
    d.to_csv('grid.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout='constrained')
    for ax, lag in zip(axes, [0, 2, 8]):
        a = d[(d.rho == .9) & (d.lag == lag)].pivot_table(index='sigma', columns='delay', values='excess')
        im = ax.imshow(a, cmap='YlGnBu', vmin=0, vmax=1)
        ax.set(xticks=range(5), xticklabels=a.columns, yticks=range(4), yticklabels=a.index,
               xlabel='Maximum release delay', title=f'Revision lag = {lag}')
        for (i,j), v in np.ndenumerate(a.values):
            ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if v>.6 else '#102642')
    axes[0].set_ylabel('Noise SD')
    fig.colorbar(im, ax=axes, label='Excess MAE')
    fig.savefig('delays.png', dpi=160)
