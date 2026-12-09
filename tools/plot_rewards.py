"""Reward curve from an SB3 run folder's Monitor CSVs (monitor/*.monitor.csv).

    python tools/plot_rewards.py runs/<run> [--window 20]

Episodes from all workers are ordered by finish time; x is cumulative env
steps. Plots each episode's return (points) and a rolling mean (line), and
writes reward_curve.pdf/.png and episodes.csv into the run folder.
"""
import argparse, glob, os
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
    d = pd.read_csv(f, skiprows=1)
    d['worker'] = os.path.basename(f).split('.')[0]
    frames.append(d)
ep = pd.concat(frames).sort_values('t').reset_index(drop=True)
ep['env_steps'] = ep['l'].cumsum()
ep['rolling_mean_r'] = ep['r'].rolling(a.window, min_periods=1).mean()
ep.to_csv(os.path.join(a.run, 'episodes.csv'), index=False)

plt.style.use(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figstyle.mplstyle'))
fig, ax = plt.subplots(figsize=(3.4, 2.2))
ax.plot(ep['env_steps'], ep['r'], linestyle='none', marker='.', markersize=2, alpha=0.35, label='episode return')
ax.plot(ep['env_steps'], ep['rolling_mean_r'], linestyle='-', label='rolling mean (%d episodes)' % a.window)
ax.set_xlabel('environment steps')
ax.set_ylabel('episode return (reward units)')
ax.legend(loc='lower right')
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(a.run, 'reward_curve.' + ext))
print('%d episodes; first-%d mean %.2f, last-%d mean %.2f' % (len(ep), a.window, ep['r'].head(a.window).mean(), a.window, ep['r'].tail(a.window).mean()))
