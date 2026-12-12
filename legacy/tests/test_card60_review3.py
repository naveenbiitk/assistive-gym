"""Card #60, Codex re-review (run 3), finding 1: the sweep's same-seed check must not pass by aliasing.

An env may return one observation buffer from every reset (and step), changing its values in place. The sweep
must compare the second reset with a copy of the first observation, not with a reference to the same buffer.

    python -m pytest -q legacy/tests/test_card60_review3.py
"""
import importlib.util, os

import numpy as np
import gymnasium as gym


def _sweep():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools', 'env_sweep.py')
    spec = importlib.util.spec_from_file_location('env_sweep_r3', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _SharedBuffer(gym.Env):
    """Box env that writes every observation into one array and returns that array.

    Reset k returns [k] (so the same seed gives [1.] and then [2.]); with step_writes, each step writes -0.5 into it.
    """
    step_writes = False

    def __init__(self):
        self.observation_space = gym.spaces.Box(-10, 10, (1,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (1,), np.float32)
        self.buf = np.zeros(1, np.float32)
        self.n_resets = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.n_resets += 1
        self.buf[:] = self.n_resets
        return self.buf, {}

    def step(self, action):
        if self.step_writes:
            self.buf[:] = -0.5
        return self.buf, 0.0, False, False, {}


class _SharedBufferSameReset(_SharedBuffer):
    """Same buffer reuse, but every reset gives [1.] and every step overwrites the buffer: must still pass."""
    step_writes = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.buf[:] = 1.0
        return self.buf, {}


def test_sweep_seed_check_not_fooled_by_shared_buffer():
    gym.register('Card60SharedBuffer-v0', entry_point=_SharedBuffer)
    env = gym.make('Card60SharedBuffer-v0')  # premise: the two resets really give [1.] then [2.] in one buffer
    a, _ = env.reset(seed=0)
    first = a.copy()
    b, _ = env.reset(seed=0)
    assert a is b and first[0] == 1.0 and b[0] == 2.0
    env.close()
    r = _sweep().check_one('Card60SharedBuffer-v0', 3, 0)
    assert r['api_ok'] is True and r['seed_repeatable'] is False and r['error'] == '', r


def test_sweep_shared_buffer_with_equal_resets_passes():
    gym.register('Card60SharedBufferSame-v0', entry_point=_SharedBufferSameReset)
    r = _sweep().check_one('Card60SharedBufferSame-v0', 3, 0)
    assert r['api_ok'] is True and r['seed_repeatable'] is True and r['obs_in_space'] is True and r['error'] == '', r


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('PASS', name, flush=True)
