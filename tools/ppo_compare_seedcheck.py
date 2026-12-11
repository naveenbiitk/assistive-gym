"""Card #73: check from the runs' own records that no two episodes started in the same state.

    python tools/ppo_compare_seedcheck.py --out <new>.txt RUN_DIR... [--eval EVAL.csv ...]

RUN_DIR is a training run of ``assistive_mujoco/train_sb3.py`` with ``log_episode_starts: true``: ``starts/<rank>.csv``
holds one row per stepped episode with a hash of its start observation. The check, per simulator (``env_id``):

* every worker's first training episode (the start of the first rollout) is distinct across all runs and workers;
* every training episode's start is distinct across all runs, workers and episodes;
* no evaluation start (``tools/ppo_compare_run.py eval``, column start_sha256) is a training start. The same evaluation
  seeds are used for every policy, so evaluation starts repeat between files and are counted once.

Exits 1 on any repeat.
"""
import argparse
import csv
import glob
import os
import sys

import yaml


def read_starts(path):
    header, rows = [], []
    with open(path) as f:
        for line in f:
            if line.startswith('#'):
                header.append(line[1:].strip())
            elif not line.startswith('episode,'):
                episode, seed, sha, _ = line.rstrip('\n').split(',', 3)
                rows.append((int(episode), seed, sha))
    return header, rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('runs', nargs='+')
    p.add_argument('--eval', nargs='*', default=[], help='eval CSVs, each followed by its env id as FILE=ENV_ID')
    p.add_argument('--out', required=True)
    args = p.parse_args(argv)
    lines, ok = [], True
    by_env = {}
    for run in args.runs:
        with open(os.path.join(run, 'config.yaml')) as f:
            cfg = yaml.safe_load(f)
        files = sorted(glob.glob(os.path.join(run, 'starts', '*.csv')))
        if len(files) != int(cfg['n_envs']):
            lines.append('FAIL %s: %d start files for %d workers' % (run, len(files), cfg['n_envs']))
            ok = False
        for path in files:
            rank = int(os.path.splitext(os.path.basename(path))[0])
            header, rows = read_starts(path)
            by_env.setdefault(cfg['env_id'], []).append((run, cfg['seed'], rank, header, rows))
    for env_id, workers in by_env.items():
        lines.append('== %s' % env_id)
        for text in sorted({h for w in workers for h in w[3]}):
            lines.append('   imported: %s' % text)
        first = [w[4][0][2] for w in workers if w[4]]
        everything = [sha for w in workers for _, _, sha in w[4]]
        seeds = [w[4][0][1] for w in workers if w[4]]
        lines.append('   runs x workers: %d; seeds given at the first reset: %s' % (len(workers), ' '.join(seeds)))
        lines.append('   first episodes: %d, distinct starts: %d' % (len(first), len(set(first))))
        lines.append('   all training episodes: %d, distinct starts: %d' % (len(everything), len(set(everything))))
        if len(first) != len(workers) or len(set(first)) != len(first) or len(set(everything)) != len(everything):
            ok = False
        evals = set()
        for item in args.eval:
            path, item_env = item.rsplit('=', 1)
            if item_env == env_id:
                with open(path) as f:
                    evals.update(r['start_sha256'] for r in csv.DictReader(f))
        if evals:
            shared = evals & set(everything)
            lines.append('   evaluation starts (distinct): %d, also seen in training: %d' % (len(evals), len(shared)))
            if shared:
                ok = False
    lines.append('RESULT: %s' % ('no repeated start' if ok else 'FAIL'))
    with open(args.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
