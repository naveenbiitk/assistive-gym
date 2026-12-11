"""Card #60 regression tests. Run: python -m pytest -q legacy/tests/test_card60.py
(or PYTHONPATH=$PWD:$PWD/legacy python legacy/tests/test_card60.py)."""
import numpy as np
import pybullet as p
import gymnasium as gym
import assistive_gym  # noqa: F401
from assistive_gym import train_sb3


def test_timestep_gravity_applied_after_reset():
    env = gym.make('ScratchItchJaco-v1').unwrapped
    for _ in range(2):  # twice: the second reset reconnects again
        env.reset(seed=0)
        prm = p.getPhysicsEngineParameters(physicsClientId=env.id)
        assert abs(prm['fixedTimeStep'] - env.time_step) < 1e-9, prm
        assert np.allclose(prm['gravityAccelerationZ'], env.gravity), prm
    env.close()


def test_close_disconnects():
    env = gym.make('ScratchItchJaco-v1').unwrapped
    env.reset(seed=0)
    cid = env.id
    assert p.isConnected(cid)
    env.close()
    assert not p.isConnected(cid)
    env.close()  # idempotent


def test_worker_seeds_disjoint():
    ranges = [{train_sb3.worker_seed(s, r) for r in range(4)} for s in (0, 1, 2)]
    assert not (ranges[0] & ranges[1]) and not (ranges[1] & ranges[2]) and not (ranges[0] & ranges[2])
    assert max(max(r) for r in ranges) < train_sb3.EVAL_SEED_OFFSET


def test_human_testing_typed_obs():
    env = gym.make('HumanTesting-v1')
    obs, _ = env.reset(seed=0)
    assert isinstance(obs, np.ndarray) and obs.dtype == np.float32 and env.observation_space.contains(obs)
    obs, *_ = env.step(env.action_space.sample())
    assert isinstance(obs, np.ndarray) and env.observation_space.contains(obs)
    env.close()


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(); print('PASS', n)
