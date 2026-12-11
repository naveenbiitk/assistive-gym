"""Card #74: tools/env_sweep.py, which loads, resets and steps every registered env."""
import csv
import os
import sys

import gymnasium as gym
import numpy as np
import pytest

from conftest import ENV_ID, REPO

import assistive_mujoco

sys.path.insert(0, os.path.join(REPO, 'tools'))
import env_sweep  # noqa: E402


class _Toy(gym.Env):
    """A Box env that can leave its space, forget its seed, or keep state from the episode before."""

    def __init__(self, outside=False, unseeded=False, carries_over=False):
        self.observation_space = gym.spaces.Box(-1, 1, (1,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (1,), np.float32)
        self.outside, self.unseeded, self.carries_over = outside, unseeded, carries_over
        self.resets = self.steps_ever = 0

    def reset(self, *, seed=None, options=None):
        self.resets += 1
        return np.array([0.1 * self.resets if self.unseeded else 0.0], np.float32), {}

    def step(self, action):
        self.steps_ever += 1
        value = 2.0 if self.outside else 0.001 * self.steps_ever if self.carries_over else 0.5
        return np.array([value], np.float32), 0.0, False, False, {}


TOYS = {'Card74Fine-v0': {}, 'Card74Outside-v0': {'outside': True}, 'Card74Unseeded-v0': {'unseeded': True},
        'Card74CarriesOver-v0': {'carries_over': True}}


def test_sweep_lists_every_registered_env():
    assert env_sweep.registered_ids('assistive_mujoco') == sorted(assistive_mujoco.ENV_IDS)
    reference = env_sweep.registered_ids('assistive_gym')
    assert 'ScratchItchJaco-v1' in reference and not set(reference) & set(assistive_mujoco.ENV_IDS)


def test_sweep_counts_api_space_seed_and_rollout_apart(tmp_path):
    rows = []
    for env_id, kwargs in TOYS.items():
        gym.register(env_id, entry_point=_Toy, kwargs=kwargs)
        rows.append(env_sweep.check_one(env_id, 5, 0))
    got = {r['env_id']: (r['api_ok'], r['obs_in_space'], r['seed_repeatable'], r['rollout_repeatable']) for r in rows}
    assert got == {'Card74Fine-v0': (True, True, True, True), 'Card74Outside-v0': (True, False, True, True),
                   'Card74Unseeded-v0': (True, True, False, False), 'Card74CarriesOver-v0': (True, True, True, False)}
    assert env_sweep.write_report(str(tmp_path), rows, 'toy', 5, 0) == {
        'API': 4, 'space': 3, 'seed': 3, 'rollout': 2, 'all': 1}
    with open(tmp_path / 'env_sweep.csv') as f:
        assert [r['rollout_repeatable'] for r in csv.DictReader(f)] == ['True', 'True', 'False', 'False']
    assert '4 pass the API check' in (tmp_path / 'env_sweep.md').read_text()


@pytest.mark.parametrize('env_id', [ENV_ID, 'assistive_mujoco/FeedingJacoHuman-v0',
                                    'assistive_mujoco/HumanTesting-v0'])
def test_sweep_passes_an_env(env_id):
    r = env_sweep.check_one(env_id, 5, 0)
    assert env_sweep.counts([r])['all'] == 1 and r['steps_done'] == 5 and r['error'] == '', r


@pytest.mark.slow
@pytest.mark.parametrize('env_id', assistive_mujoco.ENV_IDS)
def test_sweep_passes_every_env(env_id):
    r = env_sweep.check_one(env_id, 10, 0)
    assert env_sweep.counts([r])['all'] == 1, r
