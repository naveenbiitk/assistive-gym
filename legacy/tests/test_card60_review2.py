"""Card #60, second Codex review: regression tests.

Run from the repo root: python -m pytest -q legacy/tests/test_card60_review2.py
(or PYTHONPATH=$PWD:$PWD/legacy python legacy/tests/test_card60_review2.py).
"""
import importlib.util, os, tempfile

import numpy as np
import gymnasium as gym
from stable_baselines3.common.callbacks import BaseCallback
import assistive_gym  # noqa: F401
from assistive_gym import train_sb3

ENV_ID = 'ScratchItchJaco-v1'
TINY = {'env_id': ENV_ID, 'algo': 'ppo', 'device': 'cpu', 'policy': 'MlpPolicy',
        'policy_kwargs': {'net_arch': [16]}, 'algo_kwargs': {'n_steps': 8, 'batch_size': 8, 'n_epochs': 1}}


class SeedRecorder(gym.Wrapper):
    """Records the seed of every reset that reaches the env (outside make_env, so the factory reset is not seen)."""

    def __init__(self, env):
        super().__init__(env)
        self.seeds = []

    def reset(self, *, seed=None, options=None):
        self.seeds.append(seed)
        return self.env.reset(seed=seed, options=options)


class FirstObs(BaseCallback):
    """Keeps model._last_obs at the start of the first rollout (the obs of the first reset)."""
    obs = None

    def _on_rollout_start(self):
        if self.obs is None:
            self.obs = np.array(self.model._last_obs, copy=True)

    def _on_step(self):
        return True


def _recorded_venv(seed, n):
    from stable_baselines3.common.vec_env import DummyVecEnv
    return DummyVecEnv([lambda i=i: SeedRecorder(train_sb3.make_env(ENV_ID, rank=i, seed=seed)()) for i in range(n)])


def _reset_obs(seed):
    env = gym.make(ENV_ID)
    obs, _ = env.reset(seed=seed)
    env.close()
    return obs


def test_sb3_overrides_factory_seeds_without_seed_workers():
    """Guards the premise: SB3 queues model.seed + idx at model creation, so make_env's reset alone is not enough."""
    from stable_baselines3 import PPO
    venv = _recorded_venv(2, 3)
    PPO('MlpPolicy', venv, seed=2, device='cpu', n_steps=8, batch_size=8, n_epochs=1).learn(24)
    assert [e.seeds[0] for e in venv.envs] == [2, 3, 4]
    venv.close()


def test_first_rollout_uses_worker_seeds_new_and_resumed():
    n = 3
    venv = _recorded_venv(2, n)
    model = train_sb3.build_model(TINY, 2, venv)
    model.learn(8 * n)
    assert [e.seeds[0] for e in venv.envs] == [train_sb3.worker_seed(2, i) for i in range(n)] == [2000, 2001, 2002]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'model.zip')
        model.save(path)
        venv.close()
        # Resume with another run seed: load() would queue the checkpoint's seed (2, 3, 4); we expect 6000+rank.
        # (6, not 5: resetting the scene of seed 5002 takes 14 s against 1 s, and it is reset twice, card #140)
        venv2 = _recorded_venv(6, n)
        model2 = train_sb3.build_model(TINY, 6, venv2, resume_from=path)
        model2.learn(8 * n, reset_num_timesteps=False)
        assert [e.seeds[0] for e in venv2.envs] == [6000, 6001, 6002]
        assert model2.num_timesteps == 2 * 8 * n
        venv2.close()


def test_first_rollout_scenes_subproc():
    """train()'s own path (make_env in SubprocVecEnv workers): first-rollout obs equal a fresh reset with the worker seed."""
    from stable_baselines3.common.vec_env import SubprocVecEnv
    n, seed = 2, 1
    venv = SubprocVecEnv([train_sb3.make_env(ENV_ID, rank=i, seed=seed) for i in range(n)], start_method='forkserver')
    cb = FirstObs()
    train_sb3.build_model(TINY, seed, venv).learn(8 * n, callback=cb)
    venv.close()
    for i in range(n):
        assert np.allclose(cb.obs[i], _reset_obs(train_sb3.worker_seed(seed, i))), i
    # and not the scenes of SB3's default seed + idx (1, 2)
    assert not np.allclose(cb.obs[1], _reset_obs(seed + 1))


def test_existing_empty_run_dir_refused():
    with tempfile.TemporaryDirectory() as d:
        try:
            train_sb3.train(dict(TINY, total_timesteps=8), 0, d)
        except SystemExit as e:
            assert 'already exists' in str(e)
        else:
            raise AssertionError('train accepted an existing empty run folder')
        assert os.listdir(d) == []


def test_cli_default_seeds():
    calls = []
    orig = train_sb3.evaluate, train_sb3.train
    train_sb3.evaluate = lambda cfg, model, n, seed, csv=None: calls.append(('eval', seed))
    train_sb3.train = lambda cfg, seed, out, resume_from=None: calls.append(('train', seed))
    try:
        with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False) as f:
            f.write('env_id: %s\nalgo: ppo\n' % ENV_ID)
        train_sb3.main(['--config', f.name, '--evaluate', '--model', 'x.zip'])
        train_sb3.main(['--config', f.name, '--evaluate', '--model', 'x.zip', '--seed', '100050'])
        train_sb3.main(['--config', f.name, '--out', '/nonexistent/x'])
        train_sb3.main(['--config', f.name, '--out', '/nonexistent/x', '--seed', '7'])
    finally:
        train_sb3.evaluate, train_sb3.train = orig
        os.unlink(f.name)
    assert calls == [('eval', train_sb3.EVAL_SEED_OFFSET), ('eval', 100050), ('train', 0), ('train', 7)]


# --- env_sweep: API result separate from the seed check -------------------------------------------------------------

def _sweep():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools', 'env_sweep.py')
    spec = importlib.util.spec_from_file_location('env_sweep', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _ToyEnv(gym.Env):
    """Box env whose observation shape or second reset can be made to misbehave."""
    shrink_on_repeat = False
    fail_on_repeat = False

    def __init__(self):
        self.observation_space = gym.spaces.Box(-1, 1, (3,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (1,), np.float32)
        self.n_resets = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.n_resets += 1
        if self.n_resets > 1 and self.fail_on_repeat:
            raise RuntimeError('repeat reset fails')
        n = 1 if (self.n_resets > 1 and self.shrink_on_repeat) else 3
        return np.zeros(n, np.float32), {}

    def step(self, action):
        return np.zeros(3, np.float32), 0.0, False, False, {}


class _RepeatFails(_ToyEnv):
    fail_on_repeat = True


class _Shrinks(_ToyEnv):
    shrink_on_repeat = True


def test_sweep_api_kept_when_repeat_reset_fails():
    gym.register('Card60RepeatFails-v0', entry_point=_RepeatFails)
    r = _sweep().check_one('Card60RepeatFails-v0', 3, 0)
    assert r['api_ok'] is True and r['seed_repeatable'] is False and r['obs_in_space'] is True, r
    assert 'at seed' in r['error'], r


def test_sweep_seed_check_needs_equal_shapes():
    gym.register('Card60Shrinks-v0', entry_point=_Shrinks)
    r = _sweep().check_one('Card60Shrinks-v0', 3, 0)
    # zeros(1) broadcasts against zeros(3) and np.allclose says True; the check must say False
    assert np.allclose(np.zeros(3), np.zeros(1))
    assert r['api_ok'] is True and r['seed_repeatable'] is False and r['error'] == '', r


def test_sweep_good_env_passes():
    gym.register('Card60Good-v0', entry_point=_ToyEnv)
    r = _sweep().check_one('Card60Good-v0', 3, 0)
    assert r['api_ok'] is True and r['seed_repeatable'] is True and r['obs_in_space'] is True and r['error'] == '', r


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('PASS', name, flush=True)
