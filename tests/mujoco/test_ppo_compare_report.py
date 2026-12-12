"""Card #73: the report reads a continued run as one run (parts stitched at the resume step) and checks the repeated span."""
import json
import os
import sys

import pandas as pd
import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'tools'))
import ppo_compare_report  # noqa: E402

N_ENVS, N_STEPS, EP_LEN = 2, 10, 5   # rollout 20 steps; each worker finishes an episode every 5 of its steps = 10 global steps


def _make_part(folder, start, n_episodes, reward, success, seconds_per_step):
    os.makedirs(os.path.join(folder, 'monitor'))
    cfg = {'n_envs': N_ENVS, 'env_id': 'x', 'seed': 0, 'algo_kwargs': {'n_steps': N_STEPS}}
    with open(os.path.join(folder, 'config.yaml'), 'w') as f:
        yaml.safe_dump(cfg, f)
    for rank in range(N_ENVS):
        with open(os.path.join(folder, 'monitor', '%d.monitor.csv' % rank), 'w') as f:
            f.write('#{"t_start": 0}\nr,l,t,task_success\n')
            for _ in range(n_episodes):
                f.write('%s,%d,0.0,%d\n' % (reward, EP_LEN, success))
    steps = n_episodes * EP_LEN * N_ENVS
    rows = ['time/total_timesteps,time/time_elapsed'] + ['%d,%.1f' % (start + t, t * seconds_per_step)
                                                        for t in range(N_ENVS * N_STEPS, steps + 1, N_ENVS * N_STEPS)]
    with open(os.path.join(folder, 'progress.csv'), 'w') as f:
        f.write('\n'.join(rows) + '\n')
    open(os.path.join(folder, 'model.zip'), 'w').close()


@pytest.fixture
def runs(tmp_path):
    d = tmp_path / 'runs'
    d.mkdir()
    # part 0 ran to step 300 and was interrupted; the continued part resumed at 100 and ran to 300
    _make_part(str(d / 'upstream-s0.part0'), 0, 30, 1.0, 0, 0.1)
    _make_part(str(d / 'upstream-s0'), 100, 20, 2.0, 1, 0.1)
    open(d / 'upstream-s0.part0.log', 'w').close()   # the driver keeps the interrupted part's log beside its folder
    with open(d / 'upstream-s0' / 'resume.json', 'w') as f:
        json.dump({'steps': 100}, f)
    with open(tmp_path / 'paper.csv', 'w') as f:
        f.write('task,robot,human,avg_reward_100_trials,task_success_pct_100_trials\nItch scratching,Jaco,static,50.0,90\n')
    return d


def test_parts_are_stitched_and_the_repeated_span_is_compared(runs, tmp_path):
    run = ppo_compare_report.load_run(str(runs / 'upstream-s0'))
    ep = run['episodes']
    assert run['steps'] == 300 and run['starts'] == [0, 100]
    assert len(ep) == 2 * 10 + 2 * 20                                   # part 0 up to step 100, the whole continued part
    assert ep[ep['step'] <= 100]['r'].eq(1.0).all() and ep[ep['step'] > 100]['r'].eq(2.0).all()
    assert run['seconds'] == pytest.approx(10.0 + 20.0)                  # 100 steps of part 0, then 200 of the continued part
    (c,) = run['consistency']
    assert (c['from_step'], c['to_step']) == (100, 300)
    assert len(c['interrupted']) == len(c['resumed']) == 40 and c['interrupted']['r'].eq(1.0).all()


def test_report_writes_the_consistency_table(runs, tmp_path):
    out = str(tmp_path / 'report')
    ppo_compare_report.main(['--runs', str(runs), '--paper-csv', str(tmp_path / 'paper.csv'), '--out', out])
    table = open(os.path.join(out, 'table.md')).read()
    assert 'the same steps seen twice' in table and '100 to 300' in table and 'Resumed from a checkpoint at step: upstream seed 0: 100' in table
    c = pd.read_csv(os.path.join(out, 'consistency.csv')).iloc[0]
    assert c['return_diff'] == 1.0 and c['interrupted_episodes'] == 40 and c['continued_success_pct'] == 100
    per_seed = pd.read_csv(os.path.join(out, 'per_seed.csv')).iloc[0]
    assert per_seed['steps'] == 300 and per_seed['steps_per_s'] == pytest.approx(10.0) and per_seed['train_episodes'] == 60
    assert os.path.isfile(os.path.join(out, 'figure.png'))
