"""The MuJoCo env's worker seeds at the first reset after SB3 has seeded the vec env.

Codex review of card #67, finding 2: SB3 calls ``VecEnv.seed(model.seed)`` when it builds or
loads a model, which queues ``seed + rank`` for the next reset and so overrode ``make_env``'s
factory reset (runs with seeds 1 and 2 trained on scenes 1-4 and 2-5). The trainer fix is
``train_sb3.build_model`` / ``seed_workers`` (card #60, fork ``25d2641``). The check in
``test_seeding_and_actions.py`` looks at the factory only; these tests look at the reset that
``learn()`` itself performs, with the MuJoCo env.
"""
import os

import gymnasium as gym
import numpy as np
import pytest

pytest.importorskip('stable_baselines3')

from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

from assistive_mujoco import train_sb3  # noqa: E402
from conftest import ENV_ID  # noqa: E402

N_STEPS = 8
TINY = {'env_id': ENV_ID, 'env_module': 'assistive_mujoco', 'algo': 'ppo', 'device': 'cpu', 'policy': 'MlpPolicy',
        'policy_kwargs': {'net_arch': [16]}, 'algo_kwargs': {'n_steps': N_STEPS, 'batch_size': N_STEPS, 'n_epochs': 1}}


class SeedRecorder(gym.Wrapper):
    """Records the seed of every reset that reaches it. It wraps the env returned by
    ``make_env``'s factory, so the factory's own reset is not recorded: the first recorded
    seed is the one of ``learn()``'s first reset."""

    def __init__(self, env):
        super().__init__(env)
        self.seeds = []

    def reset(self, *, seed=None, options=None):
        self.seeds.append(seed)
        return self.env.reset(seed=seed, options=options)


class FirstObs(BaseCallback):
    """Keeps the observations of the first rollout's start (those of learn()'s first reset)."""
    obs = None

    def _on_rollout_start(self):
        if self.obs is None:
            self.obs = np.array(self.model._last_obs, copy=True)

    def _on_step(self):
        return True


def _reset_obs(seed):
    train_sb3.register_envs('assistive_mujoco')
    env = gym.make(ENV_ID)
    obs, _ = env.reset(seed=seed)
    env.close()
    return obs


def _train_recording_seeds(monkeypatch, tmp_path, seed, n_envs=2):
    """Runs ``train_sb3.train`` itself for one rollout, with each worker's env wrapped in a
    SeedRecorder. The workers run in this process (DummyVecEnv instead of the forkserver
    SubprocVecEnv) so the recorders can be read; the subprocess path is the next test."""
    from stable_baselines3.common import vec_env
    recorders = []
    make_env = train_sb3.make_env

    def recording_make_env(*args, **kwargs):
        factory = make_env(*args, **kwargs)

        def _init():
            env = SeedRecorder(factory())
            recorders.append(env)
            return env
        return _init

    monkeypatch.setattr(train_sb3, 'make_env', recording_make_env)
    monkeypatch.setattr(vec_env, 'SubprocVecEnv', lambda fns, start_method=None: vec_env.DummyVecEnv(fns))
    cfg = dict(TINY, n_envs=n_envs, total_timesteps=N_STEPS * n_envs)
    train_sb3.train(cfg, seed, str(tmp_path / ('run_seed%d' % seed)))
    assert os.path.exists(tmp_path / ('run_seed%d' % seed) / 'model.zip')
    return [r.seeds[0] for r in recorders]


def test_train_first_reset_uses_disjoint_worker_seeds(monkeypatch, tmp_path):
    """Run seeds 1 and 2 (Codex's case): learn()'s first reset gets seed * 1000 + rank, so the
    two runs share no scene. On the trainer before the fix (dd1316a) run seed 1 got [1, 2]."""
    first = {s: _train_recording_seeds(monkeypatch, tmp_path, s) for s in (1, 2)}
    assert first[1] == [1000, 1001]
    assert first[2] == [2000, 2001]
    assert not set(first[1]) & set(first[2])


def test_first_rollout_scenes_subproc():
    """The trainer's multi-worker path (make_env in forkserver SubprocVecEnv workers, then
    build_model): the observations of learn()'s first reset equal a fresh MuJoCo reset with
    each worker's seed, and not the scene of SB3's seed + rank."""
    from stable_baselines3.common.vec_env import SubprocVecEnv
    n, seed = 2, 1
    venv = SubprocVecEnv([train_sb3.make_env(ENV_ID, rank=i, seed=seed, env_module='assistive_mujoco') for i in range(n)],
                         start_method='forkserver')
    cb = FirstObs()
    try:
        train_sb3.build_model(TINY, seed, venv).learn(N_STEPS * n, callback=cb)
    finally:
        venv.close()
    for i in range(n):
        np.testing.assert_array_equal(cb.obs[i], _reset_obs(train_sb3.worker_seed(seed, i)))
    assert not np.array_equal(cb.obs[1], _reset_obs(seed + 1))
