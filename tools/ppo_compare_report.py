"""Card #73: the figure and the table, from the saved run files only.

    python tools/ppo_compare_report.py --runs RUNS_DIR --paper-csv paper_results.csv --out <new folder>

RUNS_DIR (made by tools/ppo_compare_run_all.sh) holds the run folders <sim>-s<seed> and the evaluation files
eval_<sim>_s<seed>_<deterministic|sampled>.csv and eval_<sim>_random.csv. <sim> is upstream or mujoco; a
simulator or seed that is not there is left out and named in table.md. The paper's numbers are read from card #84's
paper_results.csv (ScratchItch, Jaco, static). Writes binned.csv, per_seed.csv, table.md, figure.pdf and figure.png.
Venv ~/venvs/assistive-mj.
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
import pandas as pd
import yaml
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIMS = ('upstream', 'mujoco')
LABEL = {'upstream': 'original code (PyBullet)', 'mujoco': 'MuJoCo port'}
COLOR = {'upstream': '#D55E00', 'mujoco': '#0072B2'}
LINE = {'upstream': '--', 'mujoco': '-'}
MARKER = {'upstream': 's', 'mujoco': 'o'}
SEEDS = (0, 1, 2)
FINAL_UPDATES = 10  # the paper ranks its seeds by the average reward over the last 10 policy updates


def load_run(run):
    """Episodes of one training run with the global env step at which each ended, and its settings."""
    with open(os.path.join(run, 'config.yaml')) as f:
        cfg = yaml.safe_load(f)
    n_envs = int(cfg['n_envs'])
    rollout = n_envs * int(cfg['algo_kwargs']['n_steps'])
    frames = []
    for path in sorted(glob.glob(os.path.join(run, 'monitor', '*.monitor.csv'))):
        d = pd.read_csv(path, skiprows=1)
        d['step'] = d['l'].cumsum() * n_envs  # the workers step together
        frames.append(d)
    if len(frames) != n_envs:
        sys.exit('%s: %d monitor files for %d workers' % (run, len(frames), n_envs))
    episodes = pd.concat(frames, ignore_index=True)
    progress = pd.read_csv(os.path.join(run, 'progress.csv'))
    last = progress.iloc[-1]
    return {'episodes': episodes, 'rollout': rollout, 'steps': int(last['time/total_timesteps']),
            'seconds': float(last['time/time_elapsed'])}


def load_eval(path):
    if not os.path.isfile(path):
        return None
    d = pd.read_csv(path)
    return {'episodes': len(d), 'return': d['return'].mean(), 'return_sd': d['return'].std(ddof=0),
            'success_pct': 100 * d['task_success'].mean(), 'scratches': d['scratches'].mean(),
            'mean_force_N': d['mean_force_N'].mean(), 'peak_force_N': d['peak_force_N'].mean(),
            'max_force_N': d['peak_force_N'].max()}


def paper_numbers(path):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f)
                if r['task'] == 'Itch scratching' and r['robot'] == 'Jaco' and r['human'] == 'static']
    if len(rows) != 1:
        sys.exit('%s: expected one ScratchItch / Jaco / static row, found %d' % (path, len(rows)))
    return float(rows[0]['avg_reward_100_trials']), float(rows[0]['task_success_pct_100_trials'])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--runs', required=True)
    p.add_argument('--paper-csv', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    os.makedirs(a.out)
    paper_reward, paper_success = paper_numbers(a.paper_csv)

    runs, missing = {}, []
    for sim in SIMS:
        for seed in SEEDS:
            path = os.path.join(a.runs, '%s-s%d' % (sim, seed))
            if os.path.isfile(os.path.join(path, 'model.zip')):
                runs[sim, seed] = load_run(path)
            else:
                missing.append('%s seed %d: no finished run' % (sim, seed))
    if not runs:
        sys.exit('No finished run in %s' % a.runs)

    # bins of whole updates, about 60 over the longest run
    rollout = max(r['rollout'] for r in runs.values())
    longest = max(r['steps'] for r in runs.values())
    width = rollout * max(1, round(longest / rollout / 60))
    binned = []
    for (sim, seed), r in runs.items():
        ep = r['episodes']
        ends = ((ep['step'] - 1) // width + 1) * width
        for end, g in ep.groupby(ends):
            binned.append({'sim': sim, 'seed': seed, 'bin_end_step': int(min(end, r['steps'])),
                           'mean_return': g['r'].mean(), 'success_pct': 100 * g['task_success'].mean(),
                           'episodes': len(g)})
    binned = pd.DataFrame(binned)
    binned.to_csv(os.path.join(a.out, 'binned.csv'), index=False)

    per_seed = []
    for sim in SIMS:
        for seed in SEEDS:
            if (sim, seed) not in runs:
                continue
            r = runs[sim, seed]
            ep = r['episodes']
            final = ep[ep['step'] > r['steps'] - FINAL_UPDATES * r['rollout']]
            row = {'sim': sim, 'seed': seed, 'steps': r['steps'], 'steps_per_s': r['steps'] / r['seconds'],
                   'train_return_last10': final['r'].mean(), 'train_success_pct_last10': 100 * final['task_success'].mean(),
                   'train_episodes_with_success': int(ep['task_success'].sum()), 'train_episodes': len(ep)}
            for policy in ('deterministic', 'sampled'):
                e = load_eval(os.path.join(a.runs, 'eval_%s_s%d_%s.csv' % (sim, seed, policy)))
                if e is None:
                    missing.append('%s seed %d: no %s evaluation' % (sim, seed, policy))
                    continue
                row.update({'%s_%s' % (policy[:3], k): v for k, v in e.items()})
            per_seed.append(row)
    per_seed = pd.DataFrame(per_seed)
    per_seed.to_csv(os.path.join(a.out, 'per_seed.csv'), index=False, float_format='%.4f')

    def over_seeds(rows, key, fmt):
        if key not in rows or rows[key].isna().any():
            return '-'
        v = rows[key].to_numpy(dtype=float)
        return (fmt % v.mean()) + (' ± ' + fmt % v.std(ddof=1) if len(v) > 1 else '')

    columns = [('train_return_last10', 'training return, last 10 updates', '%.1f'),
               ('det_return', 'eval return (mean action)', '%.1f'),
               ('det_success_pct', 'task success % (mean action)', '%.1f'),
               ('det_scratches', 'scratches / episode (mean action)', '%.2f'),
               ('det_mean_force_N', 'mean force on person, N', '%.3f'),
               ('det_peak_force_N', 'peak force per episode, N', '%.2f'),
               ('sam_return', 'eval return (sampled action)', '%.1f'),
               ('sam_success_pct', 'task success % (sampled action)', '%.1f'),
               ('sam_mean_force_N', 'mean force, N (sampled action)', '%.3f'),
               ('steps_per_s', 'training steps / s', '%.0f')]
    lines = ['# ScratchItchJaco: MuJoCo port, original code and the paper', '',
             'Mean ± sample SD over the seeds listed. Evaluation: held-out reset seeds >= 100000, force read at each '
             'control step\'s end.', '',
             '| quantity | ' + ' | '.join(LABEL[s] for s in SIMS) + ' | paper (v0.1 code, best of 3) |',
             '| --- |' + ' --- |' * (len(SIMS) + 1)]
    present = {s: per_seed[per_seed['sim'] == s] for s in SIMS}
    lines.append('| seeds; env steps each | ' + ' | '.join(
        '%s; %s' % (', '.join(str(x) for x in present[s]['seed']) or '-',
                    '{:,}'.format(int(present[s]['steps'].max())) if len(present[s]) else '-') for s in SIMS)
        + ' | 3; 10,000,000 |')
    for key, title, fmt in columns:
        paper = {'det_return': '%.1f (v0.1 reward, not comparable)' % paper_reward,
                 'det_success_pct': '%.0f' % paper_success}.get(key, '-')
        lines.append('| %s | %s | %s |' % (title, ' | '.join(
            over_seeds(present[s], key, fmt) if len(present[s]) else '-' for s in SIMS), paper))
    lines += ['', '## Per seed', '',
              '| sim | seed | training return, last 10 updates | eval return | success % | success %, sampled | '
              'training episodes with success |', '| --- | --- | --- | --- | --- | --- | --- |']
    for _, row in per_seed.iterrows():
        lines.append('| %s | %d | %.1f | %.1f | %.0f | %.0f | %d of %d |' % (
            row['sim'], row['seed'], row['train_return_last10'], row.get('det_return', np.nan),
            row.get('det_success_pct', np.nan), row.get('sam_success_pct', np.nan),
            row['train_episodes_with_success'], row['train_episodes']))
    lines += ['', '## Best of 3 (the paper\'s rule: highest training return over the last 10 updates)', '']
    for s in SIMS:
        if len(present[s]):
            best = present[s].loc[present[s]['train_return_last10'].idxmax()]
            lines.append('- %s: seed %d of %d; eval return %.1f, success %.0f %%' % (
                LABEL[s], best['seed'], len(present[s]), best.get('det_return', np.nan), best.get('det_success_pct', np.nan)))
    lines += ['', '## Random actions, same evaluation seeds', '',
              '| sim | return | success % | scratches | mean force, N | peak force, N |', '| --- | --- | --- | --- | --- | --- |']
    for s in SIMS:
        e = load_eval(os.path.join(a.runs, 'eval_%s_random.csv' % s))
        if e is None:
            missing.append('%s: no random-action evaluation' % s)
            continue
        lines.append('| %s | %.1f | %.0f | %.2f | %.3f | %.2f |' % (
            LABEL[s], e['return'], e['success_pct'], e['scratches'], e['mean_force_N'], e['peak_force_N']))
    lines += ['', 'Missing: ' + ('; '.join(missing) if missing else 'nothing') + '.']
    with open(os.path.join(a.out, 'table.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    plt.style.use(os.path.join(ROOT, 'figstyle.mplstyle'))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, key, ylabel in ((axes[0], 'mean_return', 'episode return'), (axes[1], 'success_pct', 'task success (%)')):
        for sim in SIMS:
            d = binned[binned['sim'] == sim]
            if d.empty:
                continue
            n = d['seed'].nunique()
            d = d.groupby('bin_end_step').filter(lambda g: len(g) == n)  # only bins every seed reached
            g = d.groupby('bin_end_step')[key].agg(['mean', 'min', 'max'])
            x = g.index.to_numpy() / 1e6
            ax.fill_between(x, g['min'], g['max'], color=COLOR[sim], alpha=0.2, linewidth=0)
            ax.plot(x, g['mean'], LINE[sim], color=COLOR[sim], marker=MARKER[sim], markersize=2.5,
                    markevery=max(1, len(x) // 10), label='%s, %d seed%s' % (LABEL[sim], n, 's' if n > 1 else ''))
        ax.set_xlabel('environment steps (millions)')
        ax.set_ylabel(ylabel)
    axes[0].axhline(paper_reward, color='0.35', linestyle=':', label='paper: v0.1 code, other reward formula')
    axes[1].axhline(paper_success, color='0.35', linestyle=':')
    axes[1].text(0.02, paper_success + 1, 'paper, v0.1 code, best of 3 seeds: %.0f %%' % paper_success,
                 transform=axes[1].get_yaxis_transform(), fontsize=6.5, color='0.25', va='bottom')
    end = longest / 1e6
    for sim in SIMS:  # held-out evaluation of each final policy, mean action
        key = 'det_success_pct'
        if key in per_seed:
            d = per_seed[(per_seed['sim'] == sim) & per_seed[key].notna()]
            offset = 1.025 if sim == 'mujoco' else 1.05
            axes[1].plot([end * offset] * len(d), d[key], MARKER[sim], color=COLOR[sim], markerfacecolor='none',
                         markersize=4, linestyle='none')
    axes[1].set_ylim(-3, 103)
    axes[1].text(0.98, 0.97, 'lines: training episodes (sampled actions)\nopen markers, right: final policies on\nheld-out seeds (mean action)',
                 transform=axes[1].transAxes, ha='right', va='top', fontsize=6.5, color='0.25')
    for ax in axes:
        ax.set_xlim(0, end * 1.08)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(a.out, 'figure.' + ext))


if __name__ == '__main__':
    main()
