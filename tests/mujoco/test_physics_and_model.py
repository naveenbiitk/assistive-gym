"""Physics settings, model compilation, spaces and the Gymnasium checker."""
import configparser
import os

import numpy as np
import pytest
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import mujoco
import assistive_mujoco  # noqa: F401
from assistive_mujoco.envs.assets import build
from assistive_mujoco.core.sim import PhysicsSettingsError
from assistive_mujoco.envs.scratch_itch_envs import ScratchItchJacoEnv

from conftest import ENV_ID, REPO

# upstream fb799c3 env.py: AssistiveEnv(time_step=0.02, frame_skip=5, gravity=-9.81) (card #85)
EXPECTED_DT = 0.02
EXPECTED_SUBSTEPS = 5
EXPECTED_GRAVITY = np.array([0.0, 0.0, -9.81])


def _assert_settings(env):
    opt = env.sim.model.opt
    assert opt.timestep == EXPECTED_DT
    np.testing.assert_array_equal(opt.gravity, EXPECTED_GRAVITY)
    assert opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    assert env.sim.n_substeps == EXPECTED_SUBSTEPS
    assert abs(env.control_dt - 0.1) < 1e-12  # the reference's 0.02 s x 5 frames


def test_physics_settings_after_reset_and_100_steps(env):
    for seed in (0, 1, 2):  # both genders appear among these seeds
        env.reset(seed=seed)
        _assert_settings(env)
        t0 = env.sim.data.time
        for _ in range(100):
            env.step(env.action_space.sample())
        _assert_settings(env)
        # the clock moved 100 control steps of 0.1 s
        assert abs(env.sim.data.time - t0 - 100 * 0.1) < 1e-9


def test_changed_settings_are_caught_and_restored(env):
    env.reset(seed=0)
    env.sim.model.opt.gravity[:] = 0.0  # what card #60 found the PyBullet reference doing silently
    with pytest.raises(PhysicsSettingsError):
        env.step(env.action_space.sample())
    env.sim.model.opt.timestep = 0.005
    env.reset(seed=0)
    _assert_settings(env)


@pytest.mark.parametrize('gender', ['male', 'female'])
def test_model_compiles(gender):
    model = ScratchItchJacoEnv.build_model(gender)
    # the arm (7) and the human's right arm (upstream right_arm_joints, 10) move; the rest of the
    # human and the gripper are static
    assert model.nq == 17 and model.nv == 17 and model.nu == 17
    assert model.nmocap == 1
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert np.all(np.isfinite(data.xpos))


def test_generated_assets_are_up_to_date():
    """The committed MJCF and meshes are exactly what assets/build.py writes."""
    assert build.check() == 0


def test_config_weights_match_reference():
    ref = configparser.ConfigParser()
    ref.read(os.path.join(REPO, 'assistive_gym', 'config.ini'))
    new = configparser.ConfigParser()
    new.read(os.path.join(REPO, 'assistive_mujoco', 'config.ini'))
    for section in ('scratch_itch', 'human_preferences', 'human_male', 'human_female'):
        for key, value in new[section].items():
            assert float(ref[section][key]) == float(value), (section, key)


def test_spaces_shapes_dtypes(env):
    assert env.action_space.shape == (7,) and env.action_space.dtype == np.float32
    np.testing.assert_array_equal(env.action_space.low, -1)
    np.testing.assert_array_equal(env.action_space.high, 1)
    assert env.observation_space.shape == (30,) and env.observation_space.dtype == np.float32
    obs, info = env.reset(seed=0)
    assert obs.shape == (30,) and obs.dtype == np.float32 and env.observation_space.contains(obs)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert obs.shape == (30,) and obs.dtype == np.float32 and env.observation_space.contains(obs)
    assert isinstance(reward, float) and terminated is False and truncated is False
    for key in ('total_force_on_human', 'task_success', 'action_robot_len', 'obs_robot_len'):
        assert key in info


def test_episode_truncates_at_200(env):
    env.reset(seed=3)
    for i in range(1, 201):
        _, _, terminated, truncated, _ = env.step(np.zeros(7, dtype=np.float32))
        assert terminated is False
        assert truncated == (i == 200)


def test_registered_and_check_env():
    env = gym.make(ENV_ID)
    assert env.spec.max_episode_steps == 200
    check_env(env.unwrapped, skip_render_check=True)
    env.close()
