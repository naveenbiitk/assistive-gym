"""Shared fixtures of the MuJoCo port tests (card #67). Run from the repo root: ``pytest -q tests/mujoco``."""
import os
import sys

import numpy as np
import pytest

# Import the package from this checkout even when another copy is installed (card #60 lesson)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

mujoco = pytest.importorskip('mujoco')

from assistive_mujoco.envs.scratch_itch_envs import ScratchItchJacoEnv  # noqa: E402

ENV_ID = 'assistive_mujoco/ScratchItchJaco-v0'


@pytest.fixture
def env():
    e = ScratchItchJacoEnv()
    yield e
    e.close()


@pytest.fixture(scope='module')
def shared_env():
    e = ScratchItchJacoEnv()
    yield e
    e.close()


def rollout(env, seed, actions):
    obs, _ = env.reset(seed=seed)
    out = [obs]
    rewards = []
    for a in actions:
        obs, r, term, trunc, info = env.step(a)
        out.append(obs)
        rewards.append(r)
    return np.array(out), np.array(rewards)
