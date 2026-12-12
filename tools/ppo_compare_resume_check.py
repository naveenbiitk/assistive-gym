"""Card #73: did a continuation restore what the checkpoint held? Written next to the trial or run it checks.

    python tools/ppo_compare_resume_check.py INTERRUPTED_RUN CONTINUED_RUN --out <new>.txt

INTERRUPTED_RUN: the run folder (or its kept <run>.part<k>) the checkpoint came from, with its progress.csv and starts/.
CONTINUED_RUN: the folder of the continued part (resume.json, progress.csv, starts/). The checkpoint is read again here,
independently of the trainer, and compared with what resume.json says the trainer restored. Then, over the rows both
logs have: the learning rate and update count must equal (the schedule is a function of the step counter), and the
training statistics are listed side by side (they differ: a new rollout, new scenes). Finally no start state of the
continued part may occur in the interrupted part. Exits 1 on any failed check. Venv ~/venvs/assistive-mj.
"""
import argparse
import csv
import glob
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
from stable_baselines3 import PPO


def starts(run):
    out = {}
    for path in sorted(glob.glob(os.path.join(run, 'starts', '*.csv'))):
        with open(path) as f:
            out[os.path.basename(path)] = [r[2] for r in csv.reader(l for l in f if not l.startswith('#'))
                                           if r and r[0] != 'episode']
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('interrupted')
    p.add_argument('continued')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    lines, ok = [], True

    def check(name, good, detail=''):
        nonlocal ok
        ok &= bool(good)
        lines.append('%s  %s%s' % ('ok  ' if good else 'FAIL', name, ('  ' + detail) if detail else ''))

    info = json.load(open(os.path.join(a.continued, 'resume.json')))
    zip_path, stats_path = info['checkpoint'], info['vecnormalize_file']
    model = PPO.load(zip_path, device='cpu')
    stats = pickle.load(open(stats_path, 'rb'))
    lines.append('checkpoint %s' % zip_path)
    lines.append('  as saved: num_timesteps %d, n_updates (epochs) %d, n_steps %d, n_epochs %d' % (
        model.num_timesteps, model._n_updates, model.n_steps, model.n_epochs))
    updates = model._n_updates // model.n_epochs
    check('update count restored', info['updates_done'] == updates, '%d updates' % updates)
    check('step counter = updates x rollout', info['steps'] == updates * info['rollout_steps'],
          '%d = %d x %d (the checkpoint\'s own counter, %d, includes one rollout nobody trained on)' % (
              info['steps'], updates, info['rollout_steps'], info['saved_num_timesteps']))
    adam = sorted({float(v['step']) for v in model.policy.optimizer.state_dict()['state'].values()})
    check('Adam step count restored', info['adam_step_counts'] == adam and adam == [updates * model.n_epochs * -(-info['rollout_steps'] // model.batch_size)],
          '%s' % adam)
    check('optimiser learning rate restored', info['optimizer_lr_last_update'] == [g['lr'] for g in model.policy.optimizer.param_groups],
          '%s' % info['optimizer_lr_last_update'])
    check('obs statistics restored', info['obs_rms_count'] == float(stats.obs_rms.count) and
          np.allclose(info['obs_rms_mean_first4'], stats.obs_rms.mean[:4]), 'count %.1f' % stats.obs_rms.count)
    check('return statistics restored', info['ret_rms_count'] == float(stats.ret_rms.count) and info['ret_rms_var'] == float(stats.ret_rms.var),
          'count %.1f, var %.2f' % (stats.ret_rms.count, stats.ret_rms.var))
    cfg = json.loads(json.dumps(__import__('yaml').safe_load(open(os.path.join(a.continued, 'config.yaml')))))
    n_updates_total = cfg['total_timesteps'] / info['rollout_steps']
    expect = cfg['algo_kwargs']['learning_rate'] * (1 - updates / n_updates_total)
    check('schedule position: the next update uses lr0 x (1 - j/N)', abs(info['lr_of_next_update'] - expect) < 1e-12,
          'j = %d, N = %.0f: %.6g' % (updates, n_updates_total, info['lr_of_next_update']))

    old = pd.read_csv(os.path.join(a.interrupted, 'progress.csv')).set_index('time/total_timesteps')
    new = pd.read_csv(os.path.join(a.continued, 'progress.csv')).set_index('time/total_timesteps')
    both = [t for t in new.index if t in old.index and not np.isnan(new.loc[t].get('train/learning_rate', np.nan))]
    check('rows to compare', len(both) > 0, 'steps %s' % both)
    for t in both:
        check('step %d: learning rate and update count equal the interrupted log\'s' % t,
              np.isclose(new.loc[t, 'train/learning_rate'], old.loc[t, 'train/learning_rate'], rtol=1e-9, atol=0) and
              new.loc[t, 'train/n_updates'] == old.loc[t, 'train/n_updates'],
              'lr %.6g / %.6g, n_updates %d / %d' % (new.loc[t, 'train/learning_rate'], old.loc[t, 'train/learning_rate'],
                                                  new.loc[t, 'train/n_updates'], old.loc[t, 'train/n_updates']))
    cols = ['train/std', 'train/value_loss', 'train/explained_variance', 'train/approx_kl', 'train/clip_fraction',
            'rollout/ep_rew_mean']
    lines.append('side by side (interrupted | continued), same step counter; expected to differ a little:')
    for t in both:
        for c in cols:
            if c in old and c in new:
                lines.append('  step %d  %-26s %12.5g | %-12.5g' % (t, c, old.loc[t, c], new.loc[t, c]))
    mine, theirs = starts(a.continued), starts(a.interrupted)
    seen = {s for v in theirs.values() for s in v}
    mine_all = [s for v in mine.values() for s in v]
    check('start states of the continued part are new', mine_all and not seen & set(mine_all) and len(set(mine_all)) == len(mine_all),
          '%d continued episodes, %d interrupted; shared %d' % (len(mine_all), len(seen), len(seen & set(mine_all))))
    lines.append('RESULT: %s' % ('all checks passed' if ok else 'FAIL'))
    with open(a.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
