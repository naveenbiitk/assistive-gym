"""Card #44 regression tests (Codex review, finding 1).

Run: python -m pytest -q legacy/tests/test_card44.py
(or PYTHONPATH=$PWD:$PWD/legacy python legacy/tests/test_card44.py).
"""
import warnings
import numpy as np
import gymnasium as gym
import assistive_gym  # noqa: F401
from assistive_gym.envs.env import AssistiveEnv, InitPoseError
from assistive_gym.envs.scratch_itch import ScratchItchEnv
from assistive_gym.envs.bed_bathing import BedBathingEnv
from assistive_gym.envs.feeding import FeedingEnv
from assistive_gym.envs.drinking import DrinkingEnv
from assistive_gym.envs.dressing import DressingEnv
from assistive_gym.envs.arm_manipulation import ArmManipulationEnv


def _scratch_jaco(seed=0):
    env = gym.make('ScratchItchJaco-v1').unwrapped
    env.reset(seed=seed)
    return env


def _min_human_distance(env, body, cutoff=1.0):
    d = body.get_closest_points(env.human, distance=cutoff)[-1]
    return min(d) if d else cutoff


def test_margin_scoped_to_card_tasks():
    for cls in (ScratchItchEnv, BedBathingEnv, FeedingEnv):
        assert cls.human_init_clearance == 0.05 and cls.init_pose_max_samples == 20, cls
    # Drinking: 5 cm margin, but the upstream keep-last rule (its human's legs are
    # never seated, so no pose can pass; see drinking.py)
    assert DrinkingEnv.human_init_clearance == 0.05 and DrinkingEnv.init_pose_max_samples is None
    # Out of the card's scope: upstream contact-only check, last sample kept
    for cls in (AssistiveEnv, DressingEnv, ArmManipulationEnv):
        assert cls.human_init_clearance == 0.0 and cls.init_pose_max_samples is None, cls


def test_ik_all_candidates_rejected_no_typeerror():
    # Every IK candidate reaches the target exactly (ik is stubbed to return the
    # current joint angles) and every one fails the clearance check (10 m from
    # the human). Before the fix best_ik_angles stayed None -> TypeError.
    env = _scratch_jaco()
    r = env.robot
    angles = r.get_joint_angles(r.left_arm_joint_indices)
    target_pos, target_orient = r.get_pos_orient(r.left_end_effector)
    r.ik = lambda *a, **k: angles
    ok, out = r.ik_random_restarts(right=False, target_pos=np.array(target_pos), target_orient=np.array(target_orient),
                                   max_ik_random_restarts=3, collision_objects=[env.human], human=env.human, human_clearance=10.0)
    assert ok is False and out is not None and np.allclose(out, angles)
    assert np.allclose(r.get_joint_angles(r.left_arm_joint_indices), angles)
    env.close()


def test_strict_task_raises_after_max_samples():
    # A clearance no pose can meet (10 m): a task in scope must raise, not keep the pose.
    env = _scratch_jaco()
    env.human_init_clearance = 10.0
    env.init_pose_max_samples = 4
    env.robot.ik_random_restarts = lambda *a, **k: (False, None)  # leave the pose as is, fast
    try:
        env.init_robot_pose(np.zeros(3), np.array([0, 0, 0, 1.0]), [], [], arm='left', tools=[env.tool],
                            collision_objects=[env.human, env.furniture])
        raise AssertionError('no InitPoseError')
    except InitPoseError:
        pass
    assert env.init_robot_pose_samples == 4 and env.init_robot_pose_clear is False
    env.close()


def test_upstream_rules_keep_last_pose_and_flag_it():
    # Base-class rules (init_pose_max_samples None): after max_iterations rejected
    # samples the last pose is kept as upstream does, but the env records it and warns.
    env = _scratch_jaco()
    env.human_init_clearance = 10.0
    env.init_pose_max_samples = None
    r = env.robot
    q0 = np.array(r.get_joint_angles(r.left_arm_joint_indices))
    poses = [q0 + 0.01 * (i + 1) for i in range(3)]  # a distinct arm pose per sample
    calls = []

    def stub(*a, **k):
        q = poses[len(calls)]
        calls.append(q)
        r.set_joint_angles(r.left_arm_joint_indices, q)
        return False, q
    r.ik_random_restarts = stub
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        env.init_robot_pose(np.zeros(3), np.array([0, 0, 0, 1.0]), [], [], arm='left', tools=[env.tool],
                            collision_objects=[env.human, env.furniture], max_iterations=3)
    assert env.init_robot_pose_samples == 3 and env.init_robot_pose_clear is False
    assert np.allclose(r.get_joint_angles(r.left_arm_joint_indices), poses[-1], atol=1e-6)
    assert any(issubclass(x.category, RuntimeWarning) and 'keeping the last one' in str(x.message) for x in w)
    env.close()


def test_reset_pose_keeps_clearance():
    # Real resets: the pose left by init_robot_pose passed the check, and the
    # robot and tool are measured at least 5 cm from the human after reset.
    for env_id in ('ScratchItchJaco-v1', 'ScratchItchPanda-v1'):
        env = gym.make(env_id).unwrapped
        for seed in (0, 1):
            env.reset(seed=seed)
            assert env.init_robot_pose_clear is True and 1 <= env.init_robot_pose_samples <= 20
            assert _min_human_distance(env, env.robot) >= 0.05 - 1e-6, (env_id, seed)
            assert _min_human_distance(env, env.tool) >= 0.05 - 1e-6, (env_id, seed)
        env.close()


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(); print('PASS', n)
