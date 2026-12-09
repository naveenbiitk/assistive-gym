"""Reward curves for several seeds of one SB3 config (card #44).

    python tools/plot_seeds.py runs/<run>/seed0 runs/<run>/seed1 runs/<run>/seed2 --out runs/<run> [--bin 50000]

Reads each seed's monitor/*.monitor.csv, orders episodes by absolute finish
time (header t_start + column t, which is relative to each worker's own start;
card #44 review, finding 3), and bins them by cumulative env steps (--bin). Per bin and seed: median episode
return. Writes seeds_binned.csv (bin end, seed, median return, episodes, share
of episodes with return < -1e4) and reward_curve_seeds.pdf/.png: one thin line
per seed and the mean over seeds with min-max band. Prints the last bin.
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('runs', nargs='+')
p.add_argument('--out', required=True)
p.add_argument('--bin', type=int, default=50000)
a = p.parse_args()

rows = []
for run in a.runs:
    frames = []
    for f in sorted(glob.glob(os.path.join(run, 'monitor', '*.monitor.csv'))):
        with open(f) as fh:
            t_start = json.loads(fh.readline().lstrip('#'))['t_start']  # Monitor header: absolute start time (s since epoch)
        d = pd.read_csv(f, skiprows=1)
        d['t_abs'] = t_start + d['t']  # t is seconds since this worker's own start
        frames.append(d)
    ep = pd.concat(frames).sort_values('t_abs', kind='stable').reset_index(drop=True)
    ep['env_steps'] = ep['l'].cumsum()
    ep['bin_end'] = ((ep['env_steps'] - 1) // a.bin + 1) * a.bin
    for b, g in ep.groupby('bin_end'):
        rows.append({'bin_end': int(b), 'seed': os.path.basename(os.path.normpath(run)),
                     'median_return': g['r'].median(), 'episodes': len(g),
                     'blowup_share': float((g['r'] < -1e4).mean())})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(a.out, 'seeds_binned.csv'), index=False)

# only bins every seed reached
full = df.groupby('bin_end').filter(lambda g: g['seed'].nunique() == len(a.runs))
agg = full.groupby('bin_end')['median_return'].agg(['mean', 'min', 'max']).reset_index()

plt.style.use(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figstyle.mplstyle'))
fig, ax = plt.subplots(figsize=(3.4, 2.2))
for s, g in df.groupby('seed'):
    ax.plot(g['bin_end'], g['median_return'], linewidth=0.6, alpha=0.5, color='0.5')
ax.fill_between(agg['bin_end'], agg['min'], agg['max'], alpha=0.25, linewidth=0)
ax.plot(agg['bin_end'], agg['mean'], label='mean of %d seeds (band: min-max)' % len(a.runs))
ax.set_xlabel('environment steps')
ax.set_ylabel('episode return\n(median per %dk steps)' % (a.bin // 1000))
ax.legend(loc='lower right')
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(a.out, 'reward_curve_seeds.' + ext))
last = df[df['bin_end'] == df.groupby('seed')['bin_end'].transform('max')]
print(last.to_string(index=False))
print('blow-up episodes (return < -1e4), all seeds, all bins: %d' % int(round((df['blowup_share'] * df['episodes']).sum())))
