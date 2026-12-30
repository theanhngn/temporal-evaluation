import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

data = pd.read_csv('results.csv')
if 'cost' in data:
    data = data[data.cost == .25].copy()
    data['method'] = data.scenario + ' / ' + data.method
    columns = ['utility', 'calls', 'unsupported']
elif 'mae' in data:
    columns = ['mae', 'rmse']
else:
    columns = ['accuracy', 'recovery', 'harm']
summary = data.groupby('method', sort=False)[columns].agg(['mean', 'std'])
summary.to_csv('summary.csv')
fig, axes = plt.subplots(1, len(columns), figsize=(11, 4), sharey=True, layout='constrained')
for ax, col in zip(axes, columns):
    m = summary[col]
    ax.barh(m.index, m['mean'], xerr=m['std'], color='#167574', capsize=3)
    ax.set_title(col.upper(), loc='left')
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.grid(axis='x', alpha=.18)
axes[0].invert_yaxis()
fig.suptitle('Mean and sample standard deviation across 10 seeds', x=.02, ha='left')
fig.savefig('comparison.png', dpi=150)
