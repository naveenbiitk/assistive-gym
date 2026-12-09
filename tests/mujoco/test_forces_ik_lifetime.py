"""Contact forces at reset, the initial-pose IK, close() and a long random run."""
import numpy as np
import pytest

from assistive_mujoco.core.ik import quat_distance
from assistive_mujoco.core.transforms import quat_from_euler

FORCE_LIMIT = 1000.0  # N, the card #44 threshold


def test_100_seeds_10_random_steps_no_nan_no_large_force(shared_env):
    env = shared_env
    worst = []
    for seed in range(100):
        obs, _ = env.reset(seed=seed)
        assert np.all(np.isfinite(obs))
        env.action_space.seed(seed)
        peak = 0.0
        for _ in range(10):
            obs, reward, _, _, info = env.step(env.action_space.sample())
            assert np.all(np.isfinite(obs)) and np.isfinite(reward)
            assert np.all(np.isfinite(env.sim.data.qpos)) and np.all(np.isfinite(env.sim.data.qvel))
            peak = max(peak, info['total_force_on_human'])
        worst.append(peak)
    worst = np.array(worst)
    assert worst.max() < FORCE_LIMIT, 'seeds over %g N: %s' % (FORCE_LIMIT, np.flatnonzero(worst >= FORCE_LIMIT))


def test_initial_pose_ik_reaches_target_and_keeps_clearance(shared_env):
    """Seeds 0-19. Some targets ((-0.6, 0, 0.8) +- 5 cm) are out of the Jaco's reach with the
    required orientation: the PyBullet reference fails on seed 11 of these too (same target,
    the draws before the IK are the same; card #67 log). Every reset, reached or not, keeps
    5 cm from the person and does not touch the wheelchair."""
    env = shared_env
    target_quat = quat_from_euler(env.robot.toc_ee_orient_rpy['scratch_itch'])
    reached = []
    for seed in range(20):
        env.reset(seed=seed)
        # target box of the reference: (-0.6, 0, 0.8) +- 5 cm
        assert np.all(np.abs(env.target_ee_pos - [-0.6, 0, 0.8]) <= 0.05)
        geoms = env.robot_geoms + env.tool_geoms
        assert env.sim.min_distance(geoms, env.human_geoms, 1.0) >= 0.05, seed
        assert env.sim.min_distance(geoms, env.furniture_geoms, 1.0) > 0.0, seed
        assert env.total_force_on_human == 0.0 and env.tool_force == 0.0, seed
        if env.ik_success:
            pos, quat = env.sim.site_pose(env.ee_site)
            assert np.linalg.norm(pos - env.target_ee_pos) < env.ik_success_threshold
            assert quat_distance(target_quat, quat) < env.ik_success_threshold
            reached.append(seed)
    assert len(reached) >= 18, reached   # the reference reaches 19 of these 20


def test_close_releases_the_model(env):
    env.reset(seed=0)
    sims = list(env._sims.values())
    assert sims
    env.close()
    assert env.sim is None and env._sims == {}
    for sim in sims:
        assert sim.closed and sim.model is None and sim.data is None
    with pytest.raises(RuntimeError):
        env.reset(seed=0)
    env.close()  # idempotent


def test_1000_random_steps(env):
    env.reset(seed=11)
    env.action_space.seed(11)
    episodes = 0
    for _ in range(1000):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.all(np.isfinite(obs)) and np.isfinite(reward)
        if terminated or truncated:
            env.reset()
            episodes += 1
    assert episodes == 5
