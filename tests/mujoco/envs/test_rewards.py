"""Each reward term against a value computed by hand or independently of the env's code path."""
import numpy as np
import pytest
import mujoco

from assistive_mujoco.core.ik import SiteIK
from assistive_mujoco.core.transforms import rotate


def test_preferences_hand_computed(shared_env):
    env = shared_env
    # weights (config.ini): velocity 0.25, force away from target 0.01, high target force 0.05
    # 0.25 * -2 + 0.01 * -(30 - 12) + 0.05 * -12 = -0.5 - 0.18 - 0.6
    assert env.human_preferences(end_effector_velocity=2.0, total_force_on_human=30.0,
                                 tool_force_at_target=12.0) == pytest.approx(-1.28)
    # below 10 N at the target there is no high-force penalty: 0.25 * -2 + 0.01 * -(30 - 5)
    assert env.human_preferences(end_effector_velocity=2.0, total_force_on_human=30.0,
                                 tool_force_at_target=5.0) == pytest.approx(-0.75)
    assert env.human_preferences() == 0.0


def test_scratch_reward_rules(shared_env):
    env = shared_env
    env.reset(seed=0)
    assert env.task_success == 0
    p = np.array([0.02, 0.0, 0.0])
    assert env.scratch_reward(p, 5.0) == 5.0          # moved 2 cm from the last scratch point (origin), 5 N
    assert env.task_success == 1
    assert env.scratch_reward(p, 5.0) == 0.0          # did not move
    assert env.scratch_reward(p + [0.005, 0, 0], 5.0) == 0.0   # moved 5 mm < 1 cm
    assert env.scratch_reward(p + [0.02, 0, 0], 12.0) == 0.0   # 12 N >= 10 N
    assert env.scratch_reward(None, 0.0) == 0.0       # no contact at the target
    assert env.scratch_reward(p + [0.02, 0, 0], 9.9) == 5.0
    assert env.task_success == 2


def test_step_reward_terms(env):
    env.reset(seed=2)
    action = np.array([0.3, -0.4, 0, 0, 0, 0, 0], dtype=np.float32)  # |a| = 0.5
    obs, reward, _, _, info = env.step(action)
    terms = info['reward_terms']
    assert terms['action'] == pytest.approx(-0.01 * 0.5, rel=1e-6)
    # tool tip from the tool body pose and the URDF offset (0.075, 0, 0), not from the tip site
    pos, quat = env.sim.data.xpos[env.tool_body], env.sim.data.xquat[env.tool_body]
    tip = pos + rotate(quat, [0.075, 0, 0])
    assert terms['distance'] == pytest.approx(-np.linalg.norm(env.target_pos - tip), abs=1e-9)
    # end-effector speed from the site Jacobian and qvel
    m, d = env.sim.model, env.sim.data
    jacp = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jacp, None, env.ee_site)
    speed = np.linalg.norm(jacp @ d.qvel)
    f_h, f_t = info['total_force_on_human'], env.tool_force_at_target
    expected_pref = 0.25 * -speed + 0.01 * -(f_h - f_t) + (0.0 if f_t < 10 else 0.05 * -f_t)
    assert terms['preferences'] == pytest.approx(expected_pref, abs=1e-9)
    assert reward == pytest.approx(sum(terms.values()), abs=1e-12)
    # observation pieces that the reward also uses
    assert np.allclose(obs[7:10], obs[0:3] - obs[10:13], atol=1e-6)


def test_contact_at_target_scores_a_scratch(env):
    """Put the tool tip 1 mm into the skin at the target: the contact must count as at the target."""
    env.reset(seed=6)
    m, d = env.sim.model, env.sim.data
    limb_pos = d.xpos[env.limb]
    axis = rotate(d.xquat[env.limb], [0, 0, 1])
    radial = env.target_pos - limb_pos
    radial -= axis * np.dot(radial, axis)
    normal = radial / np.linalg.norm(radial)
    goal = env.target_pos + normal * (0.01 - 0.001)  # tip sphere radius 1 cm, 1 mm penetration
    ik = SiteIK(m, d, env.tool_tip_site, env.robot_joint_ids)
    found = False
    rng = np.random.default_rng(0)
    for _ in range(200):
        q0 = ik.sample_lower + (ik.sample_upper - ik.sample_lower) * rng.random(7)
        q, err, _ = ik.solve(goal, None, q0, max_iters=200, tol=1e-6)
        if err < 1e-4:
            d.qvel[:] = 0
            d.ctrl[env.robot_actuators] = q
            env.sim.forward()
            f_h, f_tool, f_t, contact = env.get_total_force()
            # only the tip may touch the human (no other robot part in contact)
            if f_t > 0 and f_h == pytest.approx(f_t):
                found = True
                break
    assert found, 'no IK solution with only the tool tip touching the target'
    assert np.linalg.norm(contact - env.target_pos) < 0.025
    assert f_tool >= f_t > 0
    env.prev_target_contact_pos = np.zeros(3)
    expected = 5.0 if f_t < 10 else 0.0
    assert env.scratch_reward(contact, f_t) == expected
