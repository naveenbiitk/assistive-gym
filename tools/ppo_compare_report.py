"""Card #73: the figure and the table, from the saved run files only.

    python tools/ppo_compare_report.py --runs RUNS_DIR --paper-csv paper_results.csv --out <new folder>

RUNS_DIR (made by tools/ppo_compare_run_all.sh) holds the run folders <sim>-s<seed> and the evaluation files
eval_<sim>_s<seed>_<deterministic|sampled>.csv and eval_<sim>_random.csv. <sim> is upstream or mujoco; a
simulator or seed that is not there is left out and named in table.md, and so is an interrupted part (<run>.part<k>) that
was cut off before it had a policy update, a worker log or a config (listed under "Incomplete attempts"). The paper's numbers are read from card #84's
paper_results.csv (ScratchItch, Jaco, static). Writes binned.csv, per_seed.csv, table.md, figure.pdf and figure.png.
Venv ~/venvs/assistive-mj.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppo_compare_run import check_eval_csv  # noqa: E402  (stdlib, numpy and yaml only: no simulator is loaded)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIMS = ('upstream', 'mujoco')
LABEL = {'upstream': 'original code (PyBullet)', 'mujoco': 'MuJoCo port'}
COLOR = {'upstream': '#D55E00', 'mujoco': '#0072B2'}
LINE = {'upstream': '--', 'mujoco': '-'}
MARKER = {'upstream': 's', 'mujoco': 'o'}
SEEDS = (0, 1, 2)
FINAL_UPDATES = 10  # the paper ranks its seeds by the average reward over the last 10 policy updates


def segments(run):
    """The folders of one training run in order: <run>.part0, <run>.part1, ... (interrupted parts, kept whole), then
    <run>, the part that finished. A run that was never interrupted is just [run]."""
    parts = [p for p in glob.glob(run + '.part[0-9]*') if os.path.isdir(p)]   # not the kept <run>.part<k>.log files
    return sorted(parts, key=lambda p: int(p.rsplit('.part', 1)[1])) + [run]


def start_step(folder):
    """Global step at which a part began: 0, or the step counter restored from its checkpoint (resume.json)."""
    path = os.path.join(folder, 'resume.json')
    if os.path.isfile(path):
        with open(path) as f:
            return int(json.load(f)['steps'])
    return 0


class IncompletePart(Exception):
    """A training folder that stopped before it had written what the report reads (the reason is the message)."""


def load_part(folder):
    """One part's episodes with the global env step at which each ended, and its progress rows. Raises IncompletePart
    when the folder lacks its config, a worker's log, or any progress row: a restart cut off early leaves such a folder."""
    path = os.path.join(folder, 'config.yaml')
    if not os.path.isfile(path):
        raise IncompletePart('no config.yaml')
    try:
        with open(path) as f:
            cfg = yaml.safe_load(f)
        n_envs = int(cfg['n_envs'])
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError):
        raise IncompletePart('config.yaml unreadable')
    start = start_step(folder)
    paths = sorted(glob.glob(os.path.join(folder, 'monitor', '*.monitor.csv')))
    if len(paths) != n_envs:
        raise IncompletePart('%d of %d worker logs' % (len(paths), n_envs))
    frames = []
    for path in paths:
        try:
            d = pd.read_csv(path, skiprows=1)
        except pd.errors.EmptyDataError:
            raise IncompletePart('a worker log without a header')
        d['step'] = start + d['l'].cumsum() * n_envs  # the workers step together
        frames.append(d)
    try:
        progress = pd.read_csv(os.path.join(folder, 'progress.csv'))
    except (OSError, pd.errors.EmptyDataError):
        raise IncompletePart('no progress.csv')
    if progress.empty or any(f.empty for f in frames):
        raise IncompletePart('no policy update finished' if progress.empty else 'a worker log without an episode')
    return {'cfg': cfg, 'start': start, 'rollout': n_envs * int(cfg['algo_kwargs']['n_steps']),
            'episodes': pd.concat(frames, ignore_index=True), 'progress': progress}


def load_run(run):
    """Episodes of one training run (all its parts, each cut where a later part took over) with the global env step at
    which each ended, its settings, and, for an interrupted run, the consistency data: the episodes the interrupted part
    went on to run beyond the point where the next part resumed, beside the next part's over the same steps.
    An interrupted part (<run>.part<k>) that is incomplete (see load_part) trained nothing the later parts did not
    redo from the same checkpoint, so it is left out of the curves and listed in the result's `incomplete`; the folder
    that finished (<run>) must be whole, and the first part used must start at step 0."""
    parts, incomplete = [], []
    folders = segments(run)
    for folder in folders:
        try:
            parts.append(load_part(folder))
        except IncompletePart as e:
            if folder == run:
                sys.exit('%s: finished run but incomplete (%s)' % (folder, e))
            incomplete.append('%s (%s)' % (os.path.basename(folder), e))
    if parts[0]['start'] != 0:
        sys.exit('%s: the first usable part starts at step %d, not 0 (left out: %s)'
                 % (run, parts[0]['start'], '; '.join(incomplete) or 'nothing'))
    kept, consistency, seconds = [], [], 0.0
    for i, part in enumerate(parts):
        limit = min([q['start'] for q in parts[i + 1:]], default=None)   # a later part restarts from this step
        ep, prog = part['episodes'], part['progress']
        if limit is not None:
            beyond = ep[ep['step'] > limit]
            ep = ep[ep['step'] <= limit]
            prog = prog[prog['time/total_timesteps'] <= limit]
            if len(beyond):
                last = int(beyond['step'].max())
                again = pd.concat([q['episodes'] for q in parts[i + 1:]])
                again = again[(again['step'] > limit) & (again['step'] <= last)]
                consistency.append({'from_step': limit, 'to_step': last, 'interrupted': beyond, 'resumed': again})
        kept.append(ep)
        if len(prog):
            seconds += float(prog['time/time_elapsed'].iloc[-1])
    last = parts[-1]['progress'].iloc[-1]
    steps = int(last['time/total_timesteps'])
    return {'episodes': pd.concat(kept, ignore_index=True), 'rollout': parts[-1]['rollout'], 'steps': steps,
            'seconds': seconds, 'starts': [q['start'] for q in parts], 'consistency': consistency, 'incomplete': incomplete,
            'steps_per_s_note': 'continued run: seconds are summed over the parts' if len(parts) > 1 else ''}


def load_eval(path):
    """One evaluation file's summary, None when there is no such file. A file that is not a complete evaluation (see
    ppo_compare_run.check_eval_csv) stops the report: a partial file must not be averaged in."""
    if not os.path.isfile(path):
        return None
    problems = check_eval_csv(path)
    if problems:
        sys.exit('Evaluation file is not complete:\n  ' + '\n  '.join(problems))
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
    a_out = a.out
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
    eval_lengths = {int(x) for c in ('det_episodes', 'sam_episodes') if c in per_seed for x in per_seed[c].dropna()}
    for s in SIMS:
        e = load_eval(os.path.join(a.runs, 'eval_%s_random.csv' % s))
        if e is None:
            missing.append('%s: no random-action evaluation' % s)
            continue
        eval_lengths.add(e['episodes'])
        lines.append('| %s | %.1f | %.0f | %.2f | %.3f | %.2f |' % (
            LABEL[s], e['return'], e['success_pct'], e['scratches'], e['mean_force_N'], e['peak_force_N']))
    if len(eval_lengths) > 1:  # every policy is judged on the same held-out seeds, or the table compares different things
        sys.exit('Evaluation files differ in length (episodes: %s)' % ', '.join(str(x) for x in sorted(eval_lengths)))
    # a continued run: the span the interrupted part had already run, as the interrupted and as the continued part saw it
    consistency = []
    for (sim, seed), r in runs.items():
        for c in r['consistency']:
            first, again = c['interrupted'], c['resumed']
            row = {'sim': sim, 'seed': seed, 'from_step': c['from_step'], 'to_step': c['to_step']}
            for name, d in (('interrupted', first), ('continued', again)):
                row.update({name + '_episodes': len(d), name + '_return': d['r'].mean(), name + '_return_sd': d['r'].std(ddof=1),
                            name + '_success_pct': 100 * d['task_success'].mean()})
            row['return_diff'] = row['continued_return'] - row['interrupted_return']
            row['return_diff_se'] = float(np.sqrt(row['interrupted_return_sd'] ** 2 / len(first) + row['continued_return_sd'] ** 2 / len(again)))
            consistency.append(row)
    if consistency:
        consistency = pd.DataFrame(consistency)
        consistency.to_csv(os.path.join(a_out, 'consistency.csv'), index=False, float_format='%.4f')
        lines += ['', '## Continued runs: the same steps seen twice', '',
                  'Each interrupted part kept training for a while after its last checkpoint; the continued part then covered '
                  'those steps again from the checkpoint. Training episodes, sampled actions, return per episode; '
                  'difference = continued - interrupted, with its standard error (Welch). Descriptive: different env streams.', '',
                  '| sim | seed | steps | episodes (interrupted / continued) | return, interrupted | return, continued | '
                  'difference ± SE | success %, interrupted | success %, continued |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
        for _, c in consistency.iterrows():
            lines.append('| %s | %d | %s to %s | %d / %d | %.1f | %.1f | %+.1f ± %.1f | %.1f | %.1f |' % (
                c['sim'], c['seed'], '{:,}'.format(int(c['from_step'])), '{:,}'.format(int(c['to_step'])),
                c['interrupted_episodes'], c['continued_episodes'], c['interrupted_return'], c['continued_return'],
                c['return_diff'], c['return_diff_se'], c['interrupted_success_pct'], c['continued_success_pct']))
    resumed = {(sim, seed): r['starts'][1:] for (sim, seed), r in runs.items() if len(r['starts']) > 1}
    if resumed:
        lines += ['', 'Resumed from a checkpoint at step: ' + '; '.join(
            '%s seed %d: %s' % (sim, seed, ', '.join('{:,}'.format(x) for x in v)) for (sim, seed), v in sorted(resumed.items())) + '.']
    skipped = ['%s-s%d: %s' % (sim, seed, x) for (sim, seed), r in sorted(runs.items()) for x in r['incomplete']]
    if skipped:  # attempts cut off before they had a policy update; kept on disk, nothing in the curves comes from them
        lines += ['', 'Incomplete attempts, left out of the curves (their folders are kept): ' + '; '.join(skipped) + '.']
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
    axes[1].text(0.30, paper_success + 1, 'paper, v0.1 code, best of 3 seeds: %.0f %%' % paper_success,   # right of the rising curve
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
    note = 'Lines: mean over seeds of the training episodes (sampled actions). Open markers at the right: each seed\'s final policy on held-out seeds (mean action).'
    for sim in SIMS:  # where an interrupted run went on from a checkpoint
        for x in sorted({x for (s_, _), v in resumed.items() if s_ == sim for x in v}):
            for ax in axes:
                ax.axvline(x / 1e6, color=COLOR[sim], linestyle=':', linewidth=0.7, alpha=0.6)
    if resumed:
        note += '\nThin vertical lines: a run resumed from a checkpoint at that step.'
    for ax in axes:
        ax.set_xlim(0, end * 1.08)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Patch(facecolor='0.4', alpha=0.2, linewidth=0))  # the band behind each line
    labels.append('shaded: lowest to highest seed')
    fig.legend(handles, labels, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout()
    fig.text(0.5, -0.04, note, ha='center', va='top', fontsize=6.5, color='0.25')   # below the axes: nothing is hidden by it
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(a.out, 'figure.' + ext))


if __name__ == '__main__':
    main()
