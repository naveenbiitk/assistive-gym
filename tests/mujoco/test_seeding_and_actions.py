"""Seeding, action meaning, action clipping and joint limits."""
import numpy as np

from assistive_gym import train_sb3
from assistive_mujoco.tasks.scratch_itch import ScratchItchJacoEnv

from conftest import ENV_ID, rollout


def _actions(seed, n=25):
    return np.random.default_rng(1000 + seed).uniform(-1, 1, size=(n, 7)).astype(np.float32)


def test_same_seed_same_trajectory():
    a, b = ScratchItchJacoEnv(), ScratchItchJacoEnv()  # two envs: no state shared through the env object
    acts = _actions(0)
    obs_a, rew_a = rollout(a, 7, acts)
    obs_b, rew_b = rollout(b, 7, acts)
    np.testing.assert_array_equal(obs_a, obs_b)
    np.testing.assert_array_equal(rew_a, rew_b)
    # and the same env replays itself after other episodes
    rollout(a, 8, acts)
    obs_c, rew_c = rollout(a, 7, acts)
    np.testing.assert_array_equal(obs_a, obs_c)
    np.testing.assert_array_equal(rew_a, rew_c)
    a.close()
    b.close()


def test_different_seeds_differ(shared_env):
    starts = [shared_env.reset(seed=s)[0] for s in range(5)]
    for i in range(5):
        for j in range(i + 1, 5):
            assert not np.array_equal(starts[i], starts[j]), (i, j)


def test_vec_env_worker_seeds_disjoint():
    # the trainer's seeds: run seed s, worker r -> s * 1000 + r; evaluation >= 100000
    runs = [{train_sb3.worker_seed(s, r) for r in range(4)} for s in range(3)]
    for i in range(3):
        for j in range(i + 1, 3):
            assert not (runs[i] & runs[j])
    assert max(max(r) for r in runs) < train_sb3.EVAL_SEED_OFFSET
    # the workers of one run start from different scenes
    starts = []
    for rank in range(4):
        env = train_sb3.make_env(ENV_ID, rank=rank, seed=0, env_module='assistive_mujoco')()
        starts.append(env.unwrapped._get_obs())
        env.close()
    for i in range(4):
        for j in range(i + 1, 4):
            assert not np.array_equal(starts[i], starts[j]), (i, j)


def test_actions_are_clipped(env):
    big = np.array([10, -10, 3, -3, 1.5, -2, 50], dtype=np.float32)
    env.reset(seed=4)
    q0 = env.robot_joint_angles()
    targets_big = env.take_step(big)
    env.reset(seed=4)
    targets_unit = env.take_step(np.clip(big, -1, 1))
    np.testing.assert_array_equal(targets_big, targets_unit)
    # meaning: target = q + 5 * 0.05 * clipped action, unless a joint limit is in the way
    expected = np.clip(q0 + 0.25 * np.clip(big, -1, 1), env.robot_lower, env.robot_upper)
    np.testing.assert_allclose(targets_unit, expected, atol=1e-12)


def test_joint_targets_stop_at_limits(env):
    env.reset(seed=5)
    q = env.robot_joint_angles()
    # push joint 6 (limit 1.134 rad) downwards from just above its lower limit
    env.sim.data.qpos[env.robot_qadr[5]] = env.robot_lower[5] + 0.1
    a = np.zeros(7)
    a[5] = -1.0
    targets = env.take_step(a)
    assert targets[5] == env.robot_lower[5]
    np.testing.assert_allclose(np.delete(targets, 5), np.delete(q, 5))


def test_joint_limits_hold_under_random_actions(env):
    tol = 0.02  # rad; MuJoCo's soft limit constraints allow a small violation
    for seed in range(3):
        env.reset(seed=seed)
        env.action_space.seed(seed)
        for _ in range(200):
            env.step(env.action_space.sample())
            q = env.robot_joint_angles()
            assert np.all(q >= env.robot_lower - tol) and np.all(q <= env.robot_upper + tol), q
