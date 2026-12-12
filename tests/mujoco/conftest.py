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

from assistive_mujoco.envs.agents import robot as robot_module  # noqa: E402
from assistive_mujoco.envs.scratch_itch_envs import ScratchItchJacoEnv  # noqa: E402

ENV_ID = 'assistive_mujoco/ScratchItchJaco-v0'

# upstream fb799c3 env.py: AssistiveEnv(time_step=0.02, frame_skip=5, gravity=-9.81) (card #85)
EXPECTED_DT = 0.02
EXPECTED_SUBSTEPS = 5
EXPECTED_GRAVITY = np.array([0.0, 0.0, -9.81])

# Joint-limit criterion for the robot (card #67 review, finding 4; planner's decision on the card):
# the joint targets the env commands stay within the joint limits exactly; the measured joint
# angles stay within JOINT_LIMIT_TOL of them, because MuJoCo's joint limits are soft constraints (a
# joint pushed against its limit by the servo can pass it slightly before the constraint stops it).
# Upstream does not clamp the robot's joints. The human's live joints are clamped after every
# substep only with a tremor, as upstream does (card #85 runs 4-5; test_upstream_physics.py).
JOINT_LIMIT_TOL = 0.02  # rad


def _assert_settings(env):
    opt = env.sim.model.opt
    assert opt.timestep == EXPECTED_DT
    np.testing.assert_array_equal(opt.gravity, EXPECTED_GRAVITY)
    assert opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    assert env.sim.n_substeps == EXPECTED_SUBSTEPS
    assert abs(env.control_dt - 0.1) < 1e-12  # the reference's 0.02 s x 5 frames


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


@pytest.fixture
def first_base_pose(monkeypatch):
    """For one test that replaces the robot's base after reset(), or holds for any base pose: the base
    search stops at the first pose that reaches the goals instead of taking the best of 50, which is
    most of a PR2, Baxter or Sawyer reset's time (card #140)."""
    monkeypatch.setattr(robot_module, 'TOC_ATTEMPTS', 1)


def rollout(env, seed, actions):
    obs, _ = env.reset(seed=seed)
    out = [obs]
    rewards = []
    for a in actions:
        obs, r, term, trunc, info = env.step(a)
        out.append(obs)
        rewards.append(r)
    return np.array(out), np.array(rewards)
