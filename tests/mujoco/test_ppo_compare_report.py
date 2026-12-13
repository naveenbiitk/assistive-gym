"""Card #73: the report reads a continued run as one run (parts stitched at the resume step) and checks the repeated span."""
import json
import os
import shutil
import sys

import pandas as pd
import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'tools'))
import ppo_compare_report  # noqa: E402
import ppo_compare_run  # noqa: E402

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


# ---------------------------------------------------------------- card #73 review round 1: cut-off attempts and files
def _good_eval(path, n=3, first=100000):
    with open(path, 'w') as f:
        f.write(','.join(ppo_compare_run.EVAL_COLUMNS) + '\n')
        for i in range(n):
            f.write('%d,1.0,200,0.5,2.0,0,1,%s\n' % (first + i, 'a' * 64))


def test_eval_file_check(tmp_path):
    p = str(tmp_path / 'e.csv')
    _good_eval(p, n=3)
    assert ppo_compare_run.check_eval_csv(p) == [] and ppo_compare_run.check_eval_csv(p, episodes=3) == []
    assert 'expected 4' in ppo_compare_run.check_eval_csv(p, episodes=4)[0]
    for text, why in (('', 'header'), (','.join(ppo_compare_run.EVAL_COLUMNS) + '\n', 'no episodes')):
        with open(p, 'w') as f:
            f.write(text)
        assert why in ppo_compare_run.check_eval_csv(p)[0]
    _good_eval(p, n=3)
    with open(p, 'a') as f:
        f.write('100003,1.0,2')                                      # a row cut short, as by a power loss
    assert 'row 4' in ppo_compare_run.check_eval_csv(p)[0]
    _good_eval(p, n=3, first=99999)                                  # not the held-out seeds
    assert 'seed 99999' in ppo_compare_run.check_eval_csv(p)[0]
    assert 'unreadable' in ppo_compare_run.check_eval_csv(str(tmp_path / 'missing.csv'))[0]


def test_check_eval_command_exit_status(tmp_path, capsys):
    good, bad = str(tmp_path / 'good.csv'), str(tmp_path / 'bad.csv')
    _good_eval(good, n=2)
    _good_eval(bad, n=1)
    with pytest.raises(SystemExit) as e:
        ppo_compare_run.main(['check-eval', good, '--episodes', '2'])
    assert e.value.code == 0
    with pytest.raises(SystemExit) as e:
        ppo_compare_run.main(['check-eval', good, bad, '--episodes', '2'])
    assert e.value.code == 1 and 'bad.csv: 1 episodes, expected 2' in capsys.readouterr().out


def test_report_refuses_a_partial_evaluation(runs, tmp_path):
    _good_eval(str(runs / 'eval_upstream_s0_deterministic.csv'), n=2)
    with open(runs / 'eval_upstream_s0_deterministic.csv', 'a') as f:
        f.write('100002,1.0,20')
    with pytest.raises(SystemExit, match='not complete'):
        ppo_compare_report.main(['--runs', str(runs), '--paper-csv', str(tmp_path / 'paper.csv'), '--out', str(tmp_path / 'report')])


def test_report_refuses_evaluations_of_different_lengths(runs, tmp_path):
    _good_eval(str(runs / 'eval_upstream_s0_deterministic.csv'), n=2)
    _good_eval(str(runs / 'eval_upstream_s0_sampled.csv'), n=3)
    with pytest.raises(SystemExit, match='differ in length'):
        ppo_compare_report.main(['--runs', str(runs), '--paper-csv', str(tmp_path / 'paper.csv'), '--out', str(tmp_path / 'report')])


def _cut_off_part(runs, name, remove):
    """A restart that was cut off early: a copy of a whole part with `remove` (relative paths) missing."""
    folder = str(runs / name)
    _make_part(folder, 100, 20, 9.0, 1, 0.1)
    os.remove(os.path.join(folder, 'model.zip'))
    for rel in remove:
        path = os.path.join(folder, rel)
        if os.path.isdir(path):
            for x in os.listdir(path):
                os.remove(os.path.join(path, x))
            os.rmdir(path)
        else:
            os.remove(path)
    return folder


@pytest.mark.parametrize('remove, reason', [
    (['config.yaml'], 'no config.yaml'),
    (['progress.csv'], 'no progress.csv'),
    (['monitor/1.monitor.csv'], '1 of 2 worker logs'),
    (['monitor'], '0 of 2 worker logs'),
])
def test_a_cut_off_part_is_listed_and_left_out(runs, tmp_path, remove, reason):
    _cut_off_part(runs, 'upstream-s0.part1', remove)
    run = ppo_compare_report.load_run(str(runs / 'upstream-s0'))
    assert run['incomplete'] == ['upstream-s0.part1 (%s)' % reason]
    assert run['steps'] == 300 and run['starts'] == [0, 100] and len(run['episodes']) == 60   # as without it
    out = str(tmp_path / 'report')
    ppo_compare_report.main(['--runs', str(runs), '--paper-csv', str(tmp_path / 'paper.csv'), '--out', out])
    table = open(os.path.join(out, 'table.md')).read()
    assert 'Incomplete attempts, left out of the curves' in table and 'upstream-s0: upstream-s0.part1 (%s)' % reason in table


def test_a_part_with_no_finished_update_is_left_out(runs):
    folder = _cut_off_part(runs, 'upstream-s0.part1', [])
    with open(os.path.join(folder, 'progress.csv'), 'w') as f:
        f.write('time/total_timesteps,time/time_elapsed\n')          # the header only
    assert ppo_compare_report.load_run(str(runs / 'upstream-s0'))['incomplete'] == ['upstream-s0.part1 (no policy update finished)']


def test_a_complete_run_lists_no_incomplete_attempt(runs, tmp_path):
    assert ppo_compare_report.load_run(str(runs / 'upstream-s0'))['incomplete'] == []
    out = str(tmp_path / 'report')
    ppo_compare_report.main(['--runs', str(runs), '--paper-csv', str(tmp_path / 'paper.csv'), '--out', out])
    assert 'Incomplete attempts' not in open(os.path.join(out, 'table.md')).read()


def test_the_finished_folder_must_be_whole(runs):
    os.remove(runs / 'upstream-s0' / 'progress.csv')
    with pytest.raises(SystemExit, match='finished run but incomplete'):
        ppo_compare_report.load_run(str(runs / 'upstream-s0'))


def test_first_usable_part_must_start_at_zero(runs):
    shutil.rmtree(runs / 'upstream-s0.part0')                       # leaves only the part that resumed at step 100
    with pytest.raises(SystemExit, match='starts at step 100, not 0'):
        ppo_compare_report.load_run(str(runs / 'upstream-s0'))
