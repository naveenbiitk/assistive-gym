"""Reward curve from an SB3 run folder's Monitor CSVs (monitor/*.monitor.csv).

    python tools/plot_rewards.py runs/<run> [--window 20]

Episodes from all workers are ordered by absolute finish time (Monitor t_start + t); x is cumulative env
steps. Plots each episode's return (points) and a rolling median (line) on a
symlog axis, because a few episodes with contact-force blow-ups reach -1e12, and
writes reward_curve.pdf/.png and episodes.csv into the run folder.
"""
import argparse, glob, json, os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('run')
p.add_argument('--window', type=int, default=20)
a = p.parse_args()
frames = []
for f in sorted(glob.glob(os.path.join(a.run, 'monitor', '*.monitor.csv'))):
    with open(f) as fh:
        t_start = json.loads(fh.readline().lstrip('#'))['t_start']  # Monitor header: absolute start time (s since epoch)
    d = pd.read_csv(f, skiprows=1)
    d['t_abs'] = t_start + d['t']  # t is seconds since this worker's own start
    d['worker'] = os.path.basename(f).split('.')[0]
    frames.append(d)
ep = pd.concat(frames).sort_values('t_abs', kind='stable').reset_index(drop=True)
ep['env_steps'] = ep['l'].cumsum()
ep['rolling_median_r'] = ep['r'].rolling(a.window, min_periods=1).median()
ep['blowup'] = ep['r'] < -1e4
ep.to_csv(os.path.join(a.run, 'episodes.csv'), index=False)

plt.style.use(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figstyle.mplstyle'))
fig, ax = plt.subplots(figsize=(3.4, 2.2))
ax.plot(ep['env_steps'], ep['r'], linestyle='none', marker='.', markersize=2, alpha=0.35, label='episode return')
ax.plot(ep['env_steps'], ep['rolling_median_r'], linestyle='-', label='rolling median (%d episodes)' % a.window)
ax.set_yscale('symlog', linthresh=1000)
ax.set_yticks([-1e12, -1e9, -1e6, -1e3, 0])
ax.set_xlabel('environment steps')
ax.set_ylabel('episode return (reward units)')
ax.legend(loc='center right')
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(a.run, 'reward_curve.' + ext))
ok = ep[~ep['blowup']]
print('%d episodes, %d with return < -1e4 (blow-ups)' % (len(ep), ep['blowup'].sum()))
print('episodes without blow-up: first %d median %.2f, last %d median %.2f' % (a.window, ok['r'].head(a.window).median(), a.window, ok['r'].tail(a.window).median()))
print('blow-up rate: first half %.3f, second half %.3f' % (ep['blowup'][:len(ep)//2].mean(), ep['blowup'][len(ep)//2:].mean()))
