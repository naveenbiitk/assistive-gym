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


class _OneBuffer(gym.Env):
    """Writes every observation into one array and returns that array (card #60's aliasing case)."""

    def __init__(self, reset_counts=False):
        self.observation_space = gym.spaces.Box(-10, 10, (1,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (1,), np.float32)
        self.buf = np.zeros(1, np.float32)
        self.reset_counts, self.resets, self.steps = reset_counts, 0, 0

    def reset(self, *, seed=None, options=None):
        self.resets += 1
        self.steps = 0
        self.buf[:] = self.resets if self.reset_counts else 1.0
        return self.buf, {}

    def step(self, action):
        self.steps += 1
        self.buf[:] = 0.1 * self.steps
        return self.buf, 0.0, False, False, {}


class _RepeatReset(_Toy):
    """The second reset raises, or returns another shape."""

    def __init__(self, raises):
        super().__init__()
        self.raises = raises

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed)
        if self.resets > 1 and self.raises:
            raise RuntimeError('repeat reset fails')
        return (np.zeros(2, np.float32) if self.resets > 1 else obs), info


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


@pytest.mark.parametrize('env_id, entry, kwargs, seed_ok, rollout_ok, error', [
    ('Card74SameBuffer-v0', _OneBuffer, {}, True, True, ''),                   # reuse alone is not a fault
    ('Card74BufferCounts-v0', _OneBuffer, {'reset_counts': True}, False, False, ''),
    ('Card74OtherShape-v0', _RepeatReset, {'raises': False}, False, False, ''),
    ('Card74RepeatRaises-v0', _RepeatReset, {'raises': True}, False, False, 'repeat reset fails'),
])
def test_sweep_is_not_fooled(env_id, entry, kwargs, seed_ok, rollout_ok, error):
    gym.register(env_id, entry_point=entry, kwargs=kwargs)
    r = env_sweep.check_one(env_id, 3, 0)
    assert (r['api_ok'], r['seed_repeatable'], r['rollout_repeatable']) == (True, seed_ok, rollout_ok), r
    assert (error in r['error']) if error else r['error'] == '', r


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


@pytest.mark.parametrize('steps', ['0', '-3', 'x'])
def test_sweep_rejects_fewer_than_one_step(steps, monkeypatch, tmp_path, capsys):
    """Card #74 review: --steps 0 stepped nothing and still reported a pass."""
    monkeypatch.setattr(sys, 'argv', ['env_sweep.py', '--out', str(tmp_path), '--steps', steps])
    with pytest.raises(SystemExit) as e:
        env_sweep.main()
    assert e.value.code == 2
    assert '--steps' in capsys.readouterr().err
    assert not (tmp_path / 'env_sweep.csv').exists()
