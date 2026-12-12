"""Card #73: continuing an interrupted PPO run from a checkpoint (policy, Adam state, normalisation statistics,
step counter, learning-rate schedule, new worker seeds), and the checkpoints that make it possible."""
import csv
import json
import os
import pickle
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('stable_baselines3')

from stable_baselines3 import PPO  # noqa: E402

from assistive_mujoco import train_sb3  # noqa: E402
from conftest import ENV_ID  # noqa: E402

N_STEPS = 32
LR = 3e-4
CFG = {'env_id': ENV_ID, 'env_module': 'assistive_mujoco', 'algo': 'ppo', 'total_timesteps': 5 * N_STEPS, 'n_envs': 1,
       'device': 'cpu', 'policy_kwargs': {'net_arch': [16]},
       'algo_kwargs': {'n_steps': N_STEPS, 'batch_size': 16, 'n_epochs': 2, 'learning_rate': LR},
       'lr_schedule': 'linear', 'normalize': {'obs': True, 'reward': True}, 'time_limit_is_terminal': True,
       'log_episode_starts': True, 'checkpoint_every_steps': 2 * N_STEPS}


def _progress(run):
    return pd.read_csv(os.path.join(run, 'progress.csv')).set_index('time/total_timesteps')


@pytest.fixture(scope='module')
def first_run(tmp_path_factory):
    """An uninterrupted 5-update run (checkpoints after updates 2 and 4) and a copy of its first checkpoint."""
    out = str(tmp_path_factory.mktemp('card73') / 'run')
    train_sb3.train(CFG, 0, out)
    return out


def test_worker_seeds_of_parts_are_distinct():
    seeds = {(s, p, r): train_sb3.worker_seed(s, r, p) for s in (0, 1, 2) for p in (0, 1, 2, 3) for r in (0, 1)}
    assert len(set(seeds.values())) == len(seeds)
    assert train_sb3.worker_seed(1, 1) == 1001 and train_sb3.worker_seed(1, 1, part=1) == 1101
    assert max(seeds.values()) < train_sb3.EVAL_SEED_OFFSET
    with pytest.raises(ValueError):
        train_sb3.worker_seed(1, 100, part=1)
    with pytest.raises(ValueError):
        train_sb3.worker_seed(1, 0, part=10)


def test_checkpoints_are_written_after_the_update_and_atomically(first_run):
    names = sorted(os.listdir(os.path.join(first_run, 'checkpoints')))
    assert names == ['ppo_128_steps.zip', 'ppo_64_steps.zip', 'ppo_vecnormalize_128_steps.pkl',
                     'ppo_vecnormalize_64_steps.pkl']
    # at step 64 two updates (2 rollouts, 2 epochs each) have been done: the checkpoint is after the second update
    model = PPO.load(os.path.join(first_run, 'checkpoints', 'ppo_64_steps.zip'), device='cpu')
    assert model.num_timesteps == 64 and model._n_updates == 4


def test_latest_checkpoint_skips_damaged_ones(first_run, tmp_path):
    run = str(tmp_path / 'copy')
    shutil.copytree(first_run, run)
    ckpt = os.path.join(run, 'checkpoints')
    assert train_sb3.latest_checkpoint([run]) == os.path.join(ckpt, 'ppo_128_steps.zip')
    os.remove(os.path.join(ckpt, 'ppo_vecnormalize_128_steps.pkl'))   # statistics missing
    assert train_sb3.latest_checkpoint([run]) == os.path.join(ckpt, 'ppo_64_steps.zip')
    with open(os.path.join(ckpt, 'ppo_64_steps.zip'), 'r+b') as f:    # cut short, as by a power loss
        f.truncate(200)
    assert train_sb3.latest_checkpoint([run]) is None
    assert train_sb3.latest_checkpoint([run, first_run]) == os.path.join(first_run, 'checkpoints', 'ppo_128_steps.zip')
    assert train_sb3.latest_checkpoint([str(tmp_path / 'nothing')]) is None


def test_resume_restores_state_and_matches_an_uninterrupted_run(first_run, tmp_path):
    checkpoint = os.path.join(first_run, 'checkpoints', 'ppo_64_steps.zip')
    out = str(tmp_path / 'part1')
    train_sb3.train(CFG, 0, out, resume_from=checkpoint, part=1)
    info = json.load(open(os.path.join(out, 'resume.json')))
    saved = PPO.load(checkpoint, device='cpu')
    stats = pickle.load(open(os.path.join(first_run, 'checkpoints', 'ppo_vecnormalize_64_steps.pkl'), 'rb'))
    assert info['saved_num_timesteps'] == 64 and info['steps'] == 64 and info['updates_done'] == 2
    assert info['adam_step_counts'] == sorted({float(v['step']) for v in saved.policy.optimizer.state_dict()['state'].values()})
    assert info['obs_rms_count'] == stats.obs_rms.count and info['ret_rms_count'] == stats.ret_rms.count
    assert info['obs_rms_mean_first4'] == pytest.approx(list(stats.obs_rms.mean[:4]))
    # update j (0-based) of N uses lr * (1 - j / N): the next update is the third of 5
    assert info['lr_of_next_update'] == pytest.approx(LR * (1 - 2 / 5))
    assert info['worker_seeds'] == [100] and info['torch_seed'] == 10000
    # the run ends at the config's total, with the update count of an uninterrupted run
    mine, ref = _progress(out), _progress(first_run)
    assert mine.index.max() == 160 and mine['train/n_updates'].iloc[-1] == ref['train/n_updates'].iloc[-1] == 8  # logged before the last update
    assert PPO.load(os.path.join(out, 'model.zip'), device='cpu')._n_updates == 10   # 5 updates of 2 epochs, as without the interruption
    both = mine.index.intersection(ref.index)
    both = [t for t in both if t >= 128]   # the first row of a part has no train/ values (no update done in this process)
    assert both
    np.testing.assert_allclose(mine.loc[both, 'train/learning_rate'], ref.loc[both, 'train/learning_rate'])
    np.testing.assert_array_equal(mine.loc[both, 'train/n_updates'], ref.loc[both, 'train/n_updates'])
    # new scenes: the first stepped episode started from the part's own seed, not the run's
    rows = [r for r in csv.reader(l for l in open(os.path.join(out, 'starts', '0.csv')) if not l.startswith('#'))]
    assert rows[1][1] == '100'
    first = [r for r in csv.reader(l for l in open(os.path.join(first_run, 'starts', '0.csv')) if not l.startswith('#'))]
    assert not {r[2] for r in rows[1:]} & {r[2] for r in first[1:]}
    cfg = json.loads(json.dumps(__import__('yaml').safe_load(open(os.path.join(out, 'config.yaml')))))
    assert cfg['part'] == 1 and cfg['resumed_from_checkpoint'] == checkpoint


def test_resume_sets_the_counter_back_when_the_checkpoint_has_an_untrained_rollout(first_run, tmp_path):
    """Checkpoints of the earlier trainer were written in the last step of a rollout, before its update."""
    src = os.path.join(first_run, 'checkpoints')
    model = PPO.load(os.path.join(src, 'ppo_64_steps.zip'), device='cpu')
    model.num_timesteps = 96
    old = tmp_path / 'old'
    os.makedirs(old / 'checkpoints')
    model.save(str(old / 'checkpoints' / 'ppo_96_steps.zip'))
    shutil.copy(os.path.join(src, 'ppo_vecnormalize_64_steps.pkl'), old / 'checkpoints' / 'ppo_vecnormalize_96_steps.pkl')
    out = str(tmp_path / 'part1')
    train_sb3.train(CFG, 1, out, resume_from=str(old / 'checkpoints' / 'ppo_96_steps.zip'), part=1)
    info = json.load(open(os.path.join(out, 'resume.json')))
    assert info['saved_num_timesteps'] == 96 and info['steps'] == 64 and info['updates_done'] == 2
    assert info['worker_seeds'] == [1100]
    assert _progress(out).index.max() == 160


def test_stop_after_updates_and_refusals(first_run, tmp_path):
    checkpoint = os.path.join(first_run, 'checkpoints', 'ppo_64_steps.zip')
    out = str(tmp_path / 'trial')
    train_sb3.train(CFG, 0, out, resume_from=checkpoint, part=1, stop_after_updates=2)
    # rows at 96 and 128; the second carries the first update's numbers (logging comes before an update)
    assert list(_progress(out).index) == [96, 128] and _progress(out)['train/n_updates'].iloc[-1] == 6
    assert PPO.load(os.path.join(out, 'model.zip'), device='cpu')._n_updates == 8   # two updates after the checkpoint's 4
    with pytest.raises(SystemExit):   # a part number without a checkpoint
        train_sb3.train(CFG, 0, str(tmp_path / 'a'), part=1)
    with pytest.raises(SystemExit):   # the old model.zip continuation does not carry statistics or the schedule
        train_sb3.train(CFG, 0, str(tmp_path / 'b'), resume_from=checkpoint)
    with pytest.raises(SystemExit):   # already at the end
        train_sb3.train(dict(CFG, total_timesteps=64), 0, str(tmp_path / 'c'), resume_from=checkpoint, part=1)
