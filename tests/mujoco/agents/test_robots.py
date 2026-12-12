"""The PR2, Baxter, Sawyer, Panda and Stretch in ScratchItch (card #68), in the style of the Jaco tests.

One env per robot for the module (resets of the base-search robots take 1-3 s). The FK parity tests
need pybullet (marker ``parity``). tools/robot_checks.py writes the longer runs (20 reset seeds, 5
rollout seeds per robot)."""
import os

import numpy as np
import pytest
import gymnasium as gym

import mujoco
import assistive_mujoco
from assistive_mujoco.core.sim import SimulationUnstable
from assistive_mujoco.core.transforms import multiply_transforms, quat_from_euler, rotate, xyzw_to_wxyz
from assistive_mujoco.envs.agents import furniture
from assistive_mujoco.envs.agents import robot as robot_mod
from assistive_mujoco.envs import scratch_itch_envs as sie

from conftest import JOINT_LIMIT_TOL, REPO, _assert_settings

FORCE_LIMIT = 1000.0   # N, the card #44 threshold
NEW_ROBOTS = ('PR2', 'Baxter', 'Sawyer', 'Panda', 'Stretch')
ENVS = {'PR2': sie.ScratchItchPR2Env, 'Baxter': sie.ScratchItchBaxterEnv, 'Sawyer': sie.ScratchItchSawyerEnv,
        'Panda': sie.ScratchItchPandaEnv, 'Stretch': sie.ScratchItchStretchEnv}
# actions, driven joints (servos), observed robot joints; upstream's action and observation sizes
SIZES = {'PR2': (7, 7, 7), 'Baxter': (7, 7, 7), 'Sawyer': (7, 7, 7), 'Panda': (7, 7, 7), 'Stretch': (5, 8, 3)}
PLACEMENT = {'PR2': 'toc', 'Baxter': 'toc', 'Sawyer': 'toc', 'Panda': 'wheelchair', 'Stretch': 'mobile'}
# the right arm of the two-armed robots (card #68 review, finding 1): ScratchItch scenes that are not registered
RIGHT_ENVS = {name: type('ScratchItch%sRightArmEnv' % name, (ENVS[name],), {'robot_kwargs': {'arm': 'right'}})
              for name in ('PR2', 'Baxter')}


@pytest.fixture(scope='module', params=NEW_ROBOTS)
def robot_env(request):
    e = ENVS[request.param]()
    yield request.param, e
    e.close()


def _yaw(quat_wxyz):
    w, x, y, z = quat_wxyz
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def test_all_six_registered():
    for name in ('Jaco',) + NEW_ROBOTS:
        assert gym.spec('assistive_mujoco/ScratchItch%s-v0' % name).max_episode_steps == 200


def test_physics_settings_gravcomp_and_model(robot_env):
    name, env = robot_env
    env.reset(seed=0)
    _assert_settings(env)
    m = env.sim.model
    n_act, n_servo, _ = SIZES[name]
    free = 7 if name == 'Stretch' else 0
    # driven robot joints, the human's right arm (10) and the Stretch's free base; nothing else moves
    assert m.nu == n_servo + 10 and m.nq == n_servo + 10 + free and m.nv == n_servo + 10 + (6 if free else 0)
    robot_bodies = [b for b in range(m.nbody) if m.body(b).name.startswith(env.robot.prefix)]
    gravcomp = m.body_gravcomp[robot_bodies]
    # upstream zeroes the gravity of every robot but the Stretch (card #78 decision)
    np.testing.assert_array_equal(gravcomp, 0.0 if name == 'Stretch' else 1.0)
    tool_bodies = [m.geom_bodyid[g] for g in env.tool_geoms]
    np.testing.assert_array_equal(m.body_gravcomp[tool_bodies], 1.0)
    for _ in range(20):
        env.step(env.action_space.sample())
    _assert_settings(env)


def test_spaces_shapes_dtypes(robot_env):
    name, env = robot_env
    n_act, _, n_obs_joints = SIZES[name]
    assert env.action_space.shape == (n_act,) and env.action_space.dtype == np.float32
    assert env.observation_space.shape == (23 + n_obs_joints,)
    obs, info = env.reset(seed=1)
    assert obs.dtype == np.float32 and env.observation_space.contains(obs)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs) and isinstance(reward, float)
    assert info['action_robot_len'] == n_act and info['obs_robot_len'] == 23 + n_obs_joints


def test_same_seed_same_trajectory_different_seeds_differ(robot_env):
    name, env = robot_env
    actions = np.random.default_rng(0).uniform(-1, 1, size=(5, env.action_space.shape[0])).astype(np.float32)

    def run(seed):
        out = [env.reset(seed=seed)[0]]
        for a in actions:
            out.append(env.step(a)[0])
        return np.array(out)
    a, b, c = run(3), run(3), run(4)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a[0], c[0])


def test_joint_limits_hold_under_random_actions(robot_env):
    name, env = robot_env
    env.reset(seed=2)
    env.action_space.seed(2)
    lo, hi = env.robot_lower, env.robot_upper
    for _ in range(100):
        targets = env.take_step(env.action_space.sample())
        assert np.all(targets >= lo) and np.all(targets <= hi)
        q = env.robot_joint_angles()
        assert np.all(q >= lo - JOINT_LIMIT_TOL) and np.all(q <= hi + JOINT_LIMIT_TOL), q
    # every servo got its action's target (the Stretch's arm: one target on 4 telescoping joints)
    np.testing.assert_array_equal(env.sim.data.ctrl[env.robot_actuators], np.repeat(targets, env.robot.duplication))


def test_step_reward_terms(robot_env):
    name, env = robot_env
    env.reset(seed=2)
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    action[:2] = [0.3, -0.4]   # |a| = 0.5
    obs, reward, _, _, info = env.step(action)
    terms = info['reward_terms']
    assert terms['action'] == pytest.approx(-0.01 * 0.5, rel=1e-6)
    pos, quat = env.sim.data.xpos[env.tool_body], env.sim.data.xquat[env.tool_body]
    tip = pos + rotate(quat, [0.075, 0, 0])
    assert terms['distance'] == pytest.approx(-np.linalg.norm(env.target_pos - tip), abs=1e-9)
    assert reward == pytest.approx(sum(terms.values()), abs=1e-12)


def test_200_random_steps_no_nan_force_bound_base(robot_env):
    """Two seeds of a full episode: finite, below the force bound, truncated at 200; a fixed base
    stays where reset put it; the Stretch stays upright on the floor. The force on the person is
    bounded both at control-step ends (``info``) and after every physics substep
    (``Simulator.on_substep``), where it can be higher (card #68 review, finding 3)."""
    name, env = robot_env
    for seed in (0, 1):
        obs, info = env.reset(seed=seed)
        env.action_space.seed(seed)
        b0, q0 = (x.copy() for x in env.robot_base_frame())
        end_peak = 0.0
        sub = []
        env.sim.on_substep = lambda: sub.append(env.get_total_force()[0])
        try:
            for i in range(1, 201):
                obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
                assert np.all(np.isfinite(obs)) and np.isfinite(reward) and np.all(np.isfinite(env.sim.data.qvel))
                assert terminated is False and truncated == (i == 200)
                end_peak = max(end_peak, info['total_force_on_human'])
                bp, bq = env.robot_base_frame()
                if name == 'Stretch':
                    R = np.zeros(9)
                    mujoco.mju_quat2Mat(R, bq)
                    assert R[8] > np.cos(np.deg2rad(10)) and abs(bp[2] - b0[2]) < 0.02, (i, bp, R[8])
                else:
                    np.testing.assert_array_equal(bp, b0)
        finally:
            env.sim.on_substep = None
        assert len(sub) == 200 * env.n_substeps and np.all(np.isfinite(sub))
        assert end_peak < FORCE_LIMIT, (seed, end_peak)
        assert max(sub) < FORCE_LIMIT, (seed, max(sub))


def test_placement(robot_env):
    """Wheelchair mount (Panda), TOC base search (PR2, Baxter, Sawyer) or random mobile base
    (Stretch), with upstream's ranges; the mount post and bar exist only for a mounted robot."""
    name, env = robot_env
    r = env.robot
    task = env.task
    offset = np.array(r.toc_base_pos_offset[task])
    assert r.placement == PLACEMENT[name]
    for seed in range(3):
        obs, info = env.reset(seed=seed)
        # the model of this reset's simulator (read after the reset: the test can run alone; card #68
        # review, finding 4)
        m = env.sim.model
        mount = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in furniture.WHEELCHAIR_MOUNT_GEOMS]
        assert all(g >= 0 for g in mount) == r.wheelchair_mounted and (r.wheelchair_mounted or all(g < 0 for g in mount))
        bp, bq = env.robot_base_frame()
        yaw = _yaw(bq)
        if r.placement == 'wheelchair':
            np.testing.assert_allclose(bp, np.array(furniture.WHEELCHAIR_POS) + offset, atol=1e-9)
            assert yaw == pytest.approx(-np.pi / 2, abs=1e-9)
            assert info['ik_success']   # the Panda's IK reached 20 of 20 targets (card #68 resets.csv)
        elif r.placement == 'toc':
            rel = bp - (robot_mod.TOC_BASE_ORIGIN + offset)
            assert -0.5 <= rel[0] <= 0 and -0.5 <= rel[1] <= 0.5 and abs(rel[2]) < 1e-9, rel
            assert abs(np.degrees(yaw)) <= 30 + 1e-9
            # the end-effector goal is always among the reached ones (upstream's TOC rule)
            assert 1 <= info['toc_goals_reached'] <= 4
            assert np.linalg.norm(env.sim.data.site_xpos[env.ee_site] - env.target_ee_pos) < robot_mod.TOC_IK_THRESHOLD
        else:
            rel = bp - offset
            assert np.all(np.abs(rel[:2]) <= 0.1) and abs(rel[2]) < 1e-9, rel
            dyaw = (yaw - np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
            assert abs(np.degrees(dyaw)) <= 30 + 1e-9
            assert 0.65 <= env.sim.data.qpos[env.lift_qadr] <= 0.85
            assert info['ik_success'] is None   # no IK at a mobile reset (card #68 review, finding 2)
        assert info['human_clearance'] >= 0.0


def test_stretch_action_mapping_and_hold():
    """The Stretch's 5 actions drive 8 joints (the 8-vs-5 bug): wheels, lift, the 4 telescoping
    arm joints with one target, wrist yaw; the observation leaves out the wheels. With zero actions
    the base and the lift hold (card #68: the base's frictionless contact uses condim 1)."""
    env = sie.ScratchItchStretchEnv()
    try:
        r = env.robot
        assert len(r.arm_joints) == 5 and len(r.servo_joints) == 8
        np.testing.assert_array_equal(r.duplication, [1, 1, 1, 4, 1])
        assert r.obs_joints == [j for j in r.arm_joints if j not in r.wheel_joints] and len(r.obs_joints) == 3
        for seed in (0, 1, 5):
            env.reset(seed=seed)
            b0 = env.robot_base_frame()[0].copy()
            lift0 = env.sim.data.qpos[env.lift_qadr]
            for _ in range(50):
                env.step(np.zeros(5, dtype=np.float32))
            assert np.linalg.norm(env.robot_base_frame()[0][:2] - b0[:2]) < 0.02
            assert abs(env.sim.data.qpos[env.lift_qadr] - lift0) < 0.01
        # the wheels drive the base
        env.reset(seed=0)
        b0 = env.robot_base_frame()[0].copy()
        for _ in range(20):
            env.step(np.array([1, 1, 0, 0, 0], dtype=np.float32))
        assert np.linalg.norm(env.robot_base_frame()[0][:2] - b0[:2]) > 0.1
    finally:
        env.close()


def test_stretch_reach():
    """The Stretch's reset runs no IK (upstream draws a random base and lift), so its reach is checked
    apart (card #68 review, finding 2): position IK of the end effector over the lift, the arm extension
    and the wrist yaw from where reset put the base reaches the start goal (-0.6, 0, 0.8) +- 5 cm on
    seeds 0-2, and with the base's planar pose free too, also the person's shoulder, elbow and wrist,
    within the TOC threshold of the other robots (3 cm). The check leaves the env's state alone.
    tools/robot_checks.py --only stretch_reach archives seeds 0-19."""
    env = sie.ScratchItchStretchEnv()
    try:
        for seed in range(3):
            env.reset(seed=seed)
            d = env.sim.data
            qpos = d.qpos.copy()
            goals = [env.target_ee_pos] + [d.xpos[b].copy() for b in (env.shoulder_id, env.elbow_id, env.wrist_id)]
            assert env.mobile_reach(goals[0], base_free=False) < robot_mod.TOC_IK_THRESHOLD, seed
            for g in goals:
                assert env.mobile_reach(g, base_free=True) < robot_mod.TOC_IK_THRESHOLD, (seed, g)
            np.testing.assert_array_equal(d.qpos, qpos)
    finally:
        env.close()


# ------------------------------------------------------------------ the right arm (PR2, Baxter)
def test_right_arm_robot_fields():
    """``arm='right'`` swaps in upstream's right-arm joints, gripper, tool and end-effector links; the
    default stays the left arm ScratchItch uses; the one-armed robots have no right_arm."""
    from assistive_mujoco.envs.agents.baxter import Baxter, LEFT_ARM as BAXTER_LEFT, RIGHT_ARM as BAXTER_RIGHT
    from assistive_mujoco.envs.agents.pr2 import PR2, LEFT_ARM as PR2_LEFT, RIGHT_ARM as PR2_RIGHT
    for cls, left, right in ((PR2, PR2_LEFT, PR2_RIGHT), (Baxter, BAXTER_LEFT, BAXTER_RIGHT)):
        lr, rr = cls(), cls(arm='right')
        assert lr.arm_joints == left and rr.arm_joints == right
        assert lr.tool_mount_site == 'tool_mount' and rr.tool_mount_site == 'right_tool_mount'
        assert lr.end_effector_site == 'end_effector' and rr.end_effector_site == 'right_end_effector'
        assert all(j.startswith(('r_', 'right_')) for j in rr.gripper_joints + rr.gripper_bodies + [rr.tool_body])
        assert all(j.startswith(('l_', 'left_')) for j in lr.gripper_joints + lr.gripper_bodies + [lr.tool_body])
        # upstream's reset pose covers both arms, so the frozen left arm keeps upstream's pose
        assert set(left) <= set(rr.reset_pose) and set(right) <= set(rr.reset_pose)
    for cls, left, right in ((PR2, PR2_LEFT, PR2_RIGHT), (Baxter, BAXTER_LEFT, BAXTER_RIGHT)):
        both = cls(arm='both')                      # ArmManipulation (card #71): right first
        assert both.arm_joints == right + left and len(both.hands) == 2
    with pytest.raises(ValueError):
        PR2(arm='middle')
    for name in ('Sawyer', 'Panda', 'Stretch'):
        assert ENVS[name].robot_class().right_arm is None
        assert len(ENVS[name].robot_class(arm='both').hands) == 1


@pytest.mark.parametrize('name', sorted(RIGHT_ENVS))
def test_right_arm_in_the_scene(name):
    """The right arm in a ScratchItch scene: servos on its 7 joints, the left arm frozen at upstream's
    reset pose, the tool on the right gripper; the TOC search places it (all 4 goals on seeds 0-1);
    50 random steps stay finite, inside the joint limits and below the force bound."""
    env = RIGHT_ENVS[name]()
    try:
        r = env.robot
        for seed in (0, 1):
            obs, info = env.reset(seed=seed)
            m, d = env.sim.model, env.sim.data
            assert m.nu == 7 + 10 and obs.shape == (30,)
            act_joints = [m.joint(m.actuator_trnid[a, 0]).name for a in env.robot_actuators]
            assert act_joints == [r.n(j) for j in r.arm_joints] and all(j.startswith(('robot/r_', 'robot/right_')) for j in act_joints)
            # the left arm has no joints in the model (welded at the frozen pose)
            assert all(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, r.n(j)) < 0 for j in ENVS[name].robot_class().arm_joints)
            parent = m.body_parentid[env.tool_body]
            assert m.body(parent).name == r.n(r.tool_body)
            assert m.site(env.ee_site).name == r.n('right_end_effector')
            assert info['toc_goals_reached'] == 4 and info['ik_success'] and info['human_clearance'] >= 0.0
            assert np.linalg.norm(d.site_xpos[env.ee_site] - env.target_ee_pos) < robot_mod.TOC_IK_THRESHOLD
            env.action_space.seed(seed)
            for _ in range(50):
                obs, reward, _, _, step_info = env.step(env.action_space.sample())
                assert np.all(np.isfinite(obs)) and step_info['total_force_on_human'] < FORCE_LIMIT
                q = env.robot_joint_angles()
                assert np.all(q >= env.robot_lower - JOINT_LIMIT_TOL) and np.all(q <= env.robot_upper + JOINT_LIMIT_TOL)
    finally:
        env.close()


def test_stretch_base_contact_is_frictionless_condim1():
    """The cause of the card #68 Stretch blow-up: the frictionless base geoms keep condim 1 and
    priority 1 (zero friction in a pyramidal cone fed energy into the wheels)."""
    env = sie.ScratchItchStretchEnv()
    try:
        env.reset(seed=0)
        m = env.sim.model
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, env.robot.n('base_link'))
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and (m.geom_contype[g] or m.geom_conaffinity[g])]
        assert geoms and all(m.geom_condim[g] == 1 and m.geom_priority[g] == 1 for g in geoms)
        assert all(m.geom_priority[g] == 1 for g in env.wheel_geoms)
    finally:
        env.close()


def test_sawyer_reset_pose_is_free_of_self_penetration():
    """The TOC search drops start poses inside the robot (card #68: without the rule the Sawyer's wrist
    started inside its pedestal on 10 of 20 seeds, and MuJoCo pushed it out at up to 5.3 rad/s or went
    unstable)."""
    env = sie.ScratchItchSawyerEnv()
    try:
        for seed in range(5):
            env.reset(seed=seed)
            m, d = env.sim.model, env.sim.data
            robot = set(env.robot_geoms)
            mujoco.mj_collision(m, d)
            assert not any(c.dist < 0 and c.geom1 in robot and c.geom2 in robot for c in d.contact[:d.ncon]), seed
            for _ in range(5):
                env.step(np.zeros(7, dtype=np.float32))
            assert np.abs(d.qvel[env.robot_dofadr]).max() < 2.0
    finally:
        env.close()


# ------------------------------------------------------------------ FK parity with PyBullet
REF_ASSETS = os.path.join(REPO, 'legacy', 'assistive_gym', 'envs', 'assets')


def _rot_angle(q_a, q_b):
    dq = np.zeros(4)
    mujoco.mju_mulQuat(dq, np.array([q_a[0], -q_a[1], -q_a[2], -q_a[3]]), np.asarray(q_b, dtype=np.float64))
    return 2 * np.arctan2(np.linalg.norm(dq[1:]), abs(dq[0]))


@pytest.mark.parity
@pytest.mark.parametrize('name,arm', [(n, 'left') for n in NEW_ROBOTS] + [(n, 'right') for n in sorted(RIGHT_ENVS)])
def test_forward_kinematics_matches_pybullet_in_the_scene(first_base_pose, name, arm):
    """Every link frame, the base frame and the tool pose at 20 random settings of the driven
    joints, in the ScratchItch scene, MuJoCo vs PyBullet (the URDF upstream loads): 1 mm, 1e-3 rad.
    Also the right arm of the PR2 and the Baxter (card #68 review, finding 1), with the tool on it."""
    p = pytest.importorskip('pybullet')
    from assistive_mujoco.envs.assets.build import ROBOT_RIGHT_ARMS, ROBOT_URDFS
    from assistive_mujoco.core.scene import attach_asset
    env = (ENVS if arm == 'left' else RIGHT_ENVS)[name]()
    cid = p.connect(p.DIRECT)
    try:
        env.reset(seed=0)
        m, d, r = env.sim.model, env.sim.data, env.robot
        urdf, tool_link, _ = ROBOT_URDFS[r.asset.split('/')[0]]
        if arm == 'right':
            tool_link = ROBOT_RIGHT_ARMS[r.asset.split('/')[0]][0]
        flags = p.URDF_USE_INERTIA_FROM_FILE if name == 'PR2' else 0
        body = p.loadURDF(os.path.join(REF_ASSETS, urdf), useFixedBase=True, flags=flags, physicsClientId=cid)
        joints, links = {}, {}
        for j in range(p.getNumJoints(body, physicsClientId=cid)):
            info = p.getJointInfo(body, j, physicsClientId=cid)
            joints[info[1].decode()] = (j, info[2])
            links[info[12].decode()] = j
        spec = mujoco.MjSpec()
        attach_asset(spec, r.asset, r.prefix)
        frozen = {k[len(r.prefix):]: v for k, v in r.frozen_pose(spec.compile(), env.task).items()}
        jids = {jn: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, r.n(jn)) for jn in r.servo_joints}
        rng = np.random.default_rng(68)
        root = env.robot_base_id
        dyn = p.getDynamicsInfo(body, -1, physicsClientId=cid)
        for _ in range(20):
            for jn, jid in jids.items():
                lo, hi = m.jnt_range[jid] if m.jnt_limited[jid] else (-np.pi, np.pi)
                d.qpos[m.jnt_qposadr[jid]] = rng.uniform(lo, hi)
            mujoco.mj_kinematics(m, d)
            xyzw = [d.xquat[root][1], d.xquat[root][2], d.xquat[root][3], d.xquat[root][0]]
            com = p.multiplyTransforms(d.xpos[root].tolist(), xyzw, dyn[3], dyn[4])
            p.resetBasePositionAndOrientation(body, com[0], com[1], physicsClientId=cid)
            for jn, (j, jtype) in joints.items():
                if jtype != p.JOINT_FIXED:
                    v = d.qpos[m.jnt_qposadr[jids[jn]]] if jn in jids else frozen[jn]
                    p.resetJointState(body, j, v, physicsClientId=cid)
            for lname, j in links.items():
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, r.n(lname))
                ls = p.getLinkState(body, j, computeForwardKinematics=True, physicsClientId=cid)
                assert np.linalg.norm(np.array(ls[4]) - d.xpos[bid]) < 1e-3, lname
                assert _rot_angle(xyzw_to_wxyz(ls[5]), d.xquat[bid]) < 1e-3, lname
            bp, bq = p.getBasePositionAndOrientation(body, physicsClientId=cid)
            ep, eq = env.robot_base_frame()
            assert np.linalg.norm(np.array(bp) - ep) < 1e-3 and _rot_angle(xyzw_to_wxyz(bq), eq) < 1e-3
            tl = p.getLinkState(body, links[tool_link], computeForwardKinematics=True, physicsClientId=cid)
            tp, tq = multiply_transforms(np.array(tl[0]), xyzw_to_wxyz(tl[1]), r.tool_pos_offset[env.task],
                                         quat_from_euler(r.tool_orient_offset[env.task]))
            assert np.linalg.norm(tp - d.xpos[env.tool_body]) < 1e-3
            assert _rot_angle(tq, d.xquat[env.tool_body]) < 1e-3
    finally:
        p.disconnect(cid)
        env.close()


def test_jaco_keeps_its_pre_reorganisation_positional_constructor():
    """Card #118 review: Jaco("jaco", "jaco/jaco.xml") worked before the move under Robot and must still work.
    The old order is name, asset, prefix, base_body, ... (finger_joints, now gripper_joints, is the eighth)."""
    from assistive_mujoco.envs.agents.jaco import Jaco
    j = Jaco('jaco', 'jaco/jaco.xml')
    assert (j.name, j.asset, j.arm) == ('jaco', 'jaco/jaco.xml', 'left')
    assert Jaco('jaco', 'jaco/jaco.xml', 'r/', 'root2').prefix == 'r/'
    assert Jaco('jaco', 'jaco/jaco.xml', 'r/', 'root2').base_body == 'root2'
    fingers = ['f1', 'f2']
    assert Jaco('a', 'b', 'c/', 'd', 'e', 'f', ['j'], fingers).gripper_joints == fingers
    assert Jaco(finger_joints=fingers).gripper_joints == fingers          # the old keyword
    assert Jaco(name='x').name == 'x' and Jaco().name == 'jaco'
    with pytest.raises(TypeError):
        Jaco('jaco', name='again')
    with pytest.raises(TypeError):
        Jaco(*range(27))


def test_jaco_positional_patterns_use_the_pre_reorganisation_order():
    """Card #118 review round 3: ``case Jaco('jaco', 'jaco/jaco.xml')`` matched at ``25cab20``; the moved
    dataclass took ``__match_args__`` from its new field order, whose second slot is ``arm``."""
    from assistive_mujoco.envs.agents.jaco import Jaco
    assert Jaco.__match_args__[:3] == ('name', 'asset', 'prefix') and len(Jaco.__match_args__) == 26
    assert Jaco.__match_args__[7] == 'finger_joints'           # as at 25cab20; the property reads ``gripper_joints``
    match Jaco():
        case Jaco('jaco', 'jaco/jaco.xml', 'robot/', 'root', 'j2s7s300_end_effector', 'end_effector'):
            matched = True
        case _:
            matched = False
    assert matched
    fingers = ['f1', 'f2']
    match Jaco('a', 'b', 'c/', 'd', 'e', 'f', ['j'], fingers, ['g']):
        case Jaco('a', 'b', 'c/', 'd', 'e', 'f', ['j'], ['f1', 'f2'], ['g']):
            matched = True
        case _:
            matched = False
    assert matched
    match Jaco(name='other'):
        case Jaco('jaco', 'jaco/jaco.xml'):
            matched = True
        case _:
            matched = False
    assert not matched
    match Jaco():
        case Jaco(finger_joints=['j2s7s300_joint_finger_1', 'j2s7s300_joint_finger_2', 'j2s7s300_joint_finger_3']):
            matched = True
        case _:
            matched = False
    assert matched


def test_jaco_still_reads_and_writes_its_old_finger_joints_name():
    """Card #118 review round 3: the audit of every public name of ``Jaco()`` (``jaco_attr_check.py``) found
    ``finger_joints`` missing: ``25cab20`` had it as a field, the moved class calls it ``gripper_joints``."""
    from assistive_mujoco.envs.agents.jaco import Jaco
    j = Jaco()
    assert j.finger_joints == j.gripper_joints == ['j2s7s300_joint_finger_%d' % i for i in range(1, 4)]
    j.finger_joints = ['x']
    assert j.gripper_joints == ['x'] and j.finger_joints == ['x']
    assert Jaco(finger_joints=['y']).finger_joints == ['y']                # the old keyword
    assert Jaco('a', 'b', 'c/', 'd', 'e', 'f', ['j'], ['z']).finger_joints == ['z']   # the old eighth slot


def test_a_jaco_that_names_its_own_finger_joints_freezes_those_fingers():
    """Card #118 review round 4: a ``Jaco`` subclass that declares a ``finger_joints`` field (the Jaco's field
    before the move, now a property of ``gripper_joints``) decides which fingers the scene freezes. At ``25cab20``
    ``finger_joints: tuple = ()`` left all three fingers live; after the move the scene read ``gripper_joints`` and
    froze all three. Checked against the compiled model: a finger is live when its joint is in it. Each env class
    has a name of its own: the compiled-model cache is keyed by module and qualified class name."""
    import dataclasses
    from assistive_mujoco.envs.agents.jaco import Jaco

    def live_fingers(env_class):
        env = env_class()
        try:
            env.reset(seed=0)
            m = env.sim.model
            return [i for i in (1, 2, 3)
                    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'robot/j2s7s300_joint_finger_%d' % i) >= 0]
        finally:
            env.close()

    @dataclasses.dataclass
    class JacoNoFingers(Jaco):
        finger_joints: tuple = ()

    @dataclasses.dataclass
    class JacoFactoryFingers(Jaco):
        finger_joints: list = dataclasses.field(default_factory=list)

    @dataclasses.dataclass
    class JacoOneFinger(Jaco):
        finger_joints: tuple = ('j2s7s300_joint_finger_1',)

    def env_class(name, **attrs):
        return type(name, (sie.ScratchItchJacoEnv,), attrs)

    # these two fail without the change (the subclass's own field is read); the rest pass on 20b70bb too and pin the
    # cases that already worked: the default Jaco, and a field with ``default_factory``, which leaves the property of
    # the base class in place, so that the subclass writes ``gripper_joints`` through it
    assert live_fingers(env_class('ScratchItchJacoDefaultFingersEnv')) == []            # all three frozen, as always
    assert live_fingers(env_class('ScratchItchJacoNoFingersEnv', robot_class=JacoNoFingers)) == [1, 2, 3]
    assert live_fingers(env_class('ScratchItchJacoFactoryFingersEnv', robot_class=JacoFactoryFingers)) == [1, 2, 3]
    assert live_fingers(env_class('ScratchItchJacoOneFingerEnv', robot_class=JacoOneFinger)) == [2, 3]
    # the old keyword of the constructor, and the new name, name the same fingers
    one = ['j2s7s300_joint_finger_1']
    assert live_fingers(env_class('ScratchItchJacoOldKeywordEnv', robot_kwargs={'finger_joints': one})) == [2, 3]
    assert live_fingers(env_class('ScratchItchJacoNewKeywordEnv', robot_kwargs={'gripper_joints': one})) == [2, 3]


# Card #118 review round 4 (Codex, finding 2): ``env.robot_base_id = 0`` after a seeded Jaco reset put the observation
# in the world frame at ``25cab20`` and left it in the robot's frame after the move, because the env's name held
# a copy of the id that ``Robot.base_pose`` reads. Four names are read by a public method of the env that exists on
# both sides (found by ``env_method_probe.py``): ``robot_base_id`` and ``base_frame_site`` by ``robot_base_frame``,
# ``ee_site`` and ``base_free_qadr`` by ``mobile_reach``. Each reads and writes the robot's field, so assigning
# through either name reaches both. The numbers in the comments are those of ``25cab20``: the hub record's
# ``round4-repro-25cab20.txt`` (base id) and ``round4-stretch-reach-25cab20.txt`` (the three ``mobile_reach`` tests).
# One test per name, so that each fails on its own without the change.

def test_assigning_env_robot_base_id_reaches_the_robots_base_frame():
    env = sie.ScratchItchJacoEnv()
    try:
        zero = np.zeros(env.action_space.shape)
        env.reset(seed=0)
        obs_ref = env.step(zero)[0]
        assert env.robot_base_id == env.robot.base_id > 0

        env.reset(seed=0)                    # Codex's case: the id of the world body
        env.robot_base_id = 0
        assert env.robot.base_id == 0
        pos, quat = env.robot_base_frame()
        np.testing.assert_array_equal(pos, np.zeros(3))
        np.testing.assert_array_equal(quat, [1.0, 0.0, 0.0, 0.0])
        assert np.abs(env.step(zero)[0] - obs_ref).max() > 0.1     # 25cab20: 0.7071

        env.reset(seed=0)                    # the other direction: through the robot
        env.robot.base_id = 0
        assert env.robot_base_id == 0
        np.testing.assert_array_equal(env.robot_base_frame()[0], np.zeros(3))
    finally:
        env.close()


def test_assigning_env_base_frame_site_reaches_the_robots_base_frame():
    env = sie.ScratchItchSawyerEnv()         # the base-frame site is 0.1 m behind and 0.07 m above the base body's origin
    try:
        env.reset(seed=0)
        assert env.base_frame_site is not None and env.base_frame_site == env.robot.base_site
        body_pos, _ = env.sim.body_pose(env.robot_base_id)
        assert np.linalg.norm(env.robot_base_frame()[0] - body_pos) > 0.05    # the site's frame, not the body's
        env.base_frame_site = None           # the frame is the base body's then, as at 25cab20
        assert env.robot.base_site is None
        for got, want in zip(env.robot_base_frame(), env.sim.body_pose(env.robot_base_id)):
            np.testing.assert_array_equal(got, want)
    finally:
        env.close()


def _stretch_reach_setup():
    env = sie.ScratchItchStretchEnv()
    try:
        env.reset(seed=0)                    # mobile_reach reads the end effector's site and the base's free joint
        goal = env.sim.data.site_xpos[env.ee_site] + np.array([0.0, 0.0, 0.04])
        reach = env.mobile_reach(goal, seed=0)
        assert reach < 1e-6                  # 25cab20: 3.1e-8
    except BaseException:
        env.close()
        raise
    return env, goal, reach


def test_assigning_env_ee_site_reaches_the_robots_mobile_reach():
    env, goal, reach = _stretch_reach_setup()
    try:
        site = env.ee_site
        assert site == env.robot.ee_site
        env.ee_site = 0                      # a site that is not the end effector's; 25cab20: error 0.787
        assert env.robot.ee_site == 0
        assert env.mobile_reach(goal, seed=0) > 0.01
        env.robot.ee_site = site             # and back, through the robot
        assert env.ee_site == site and env.mobile_reach(goal, seed=0) == reach
    finally:
        env.close()


def test_assigning_env_base_free_qadr_reaches_the_robots_mobile_reach():
    env, goal, reach = _stretch_reach_setup()
    try:
        qadr = env.base_free_qadr
        assert qadr == env.robot.base_free_qadr
        env.base_free_qadr = 0               # 25cab20: 4.0e-6
        assert env.robot.base_free_qadr == 0
        assert abs(env.mobile_reach(goal, seed=0) - reach) > 1e-7
        env.robot.base_free_qadr = qadr
        assert env.mobile_reach(goal, seed=0) == reach
    finally:
        env.close()


def test_assigning_env_reach_starts_reaches_the_robots_mobile_reach():
    env, goal, reach = _stretch_reach_setup()
    try:
        assert env.REACH_STARTS == env.robot.REACH_STARTS == 5
        env.REACH_STARTS = 0                 # no start at all: the best error stays infinite (25cab20: inf)
        assert env.robot.REACH_STARTS == 0
        assert env.mobile_reach(goal, seed=0) == np.inf
        del env.REACH_STARTS                 # back to the class's 5 (the name is deletable, as an instance attribute was)
        assert env.REACH_STARTS == 5 and env.mobile_reach(goal, seed=0) == reach
    finally:
        env.close()


def test_a_class_level_reach_starts_on_an_env_subclass_decides_mobile_reach():
    """Card #118 review round 5 (Codex, finding 1): at ``25cab20`` ``REACH_STARTS`` was a class attribute of the env and
    ``mobile_reach`` read it through ``self``, so an env subclass could override it at class level. Round 4 made the
    env's name a view of the robot's (:class:`_RobotField`), and a class-level override replaces that view on the
    subclass; ``mobile_reach`` delegated to the robot, which read its own 5. The env now hands its own value over.
    Numbers of ``25cab20`` (``round5-repro-25cab20.txt``, seed 0, goal 4 cm above the end effector): 0 starts inf,
    1 start 4.0e-6 m, the default 5 starts 3.1e-8 m."""
    env, goal, reach = _stretch_reach_setup()
    env.close()                              # the default env's 5-start error, for comparison
    assert reach < 1e-6

    def reach_of(name, starts):
        sub = type(name, (sie.ScratchItchStretchEnv,), {'REACH_STARTS': starts})
        e = sub()
        try:
            e.reset(seed=0)
            g = e.sim.data.site_xpos[e.ee_site] + np.array([0.0, 0.0, 0.04])
            return e, e.mobile_reach(g, seed=0), g
        except BaseException:
            e.close()
            raise

    env, one, _ = reach_of('ScratchItchStretchOneStartEnv', 1)
    env.close()
    assert abs(one - reach) > 1e-7           # 25cab20: 4.0e-6 against 3.1e-8 (on 20b70bb and b929a90: equal)

    env, error, goal = reach_of('ScratchItchStretchNoStartsEnv', 0)
    try:
        assert env.REACH_STARTS == 0 and error == np.inf                 # 25cab20: inf; the robot's own 5 gave 3.1e-8
        assert env.robot.REACH_STARTS == 5                               # the override is the env's, as before
        assert abs(env.robot.mobile_reach(goal, seed=0) - reach) < 1e-9  # the robot called directly keeps its default
        assert env.robot.mobile_reach(goal, seed=0, starts=0) == np.inf  # and takes the number as a keyword
        assert abs(env.mobile_reach(goal, seed=0, starts=5) - reach) < 1e-9   # an explicit number wins over the env's name
        env.REACH_STARTS = 1                                             # an instance assignment on top of the class's
        assert abs(env.mobile_reach(goal, seed=0) - one) < 1e-12         # the 1-start error, not the 5-start one
    finally:
        env.close()
    # read on the class, as at 25cab20 (a class attribute of 5): the robot class's default, or the subclass's own value
    assert sie.ScratchItchStretchEnv.REACH_STARTS == 5
    assert type(env).REACH_STARTS == 0


def _reach_error(env_class, goal_above=0.04):
    """best ``mobile_reach`` error (m) of a new ``env_class`` instance: seed 0, goal ``goal_above`` m above the end effector"""
    env = env_class()
    try:
        env.reset(seed=0)
        goal = env.sim.data.site_xpos[env.ee_site] + np.array([0.0, 0.0, goal_above])
        return env.mobile_reach(goal, seed=0)
    finally:
        env.close()


def test_a_robot_override_of_mobile_reach_without_starts_keeps_working():
    """Card #118 review round 6 (Codex, finding 1): round 5's ``env.mobile_reach`` always passed ``starts=`` to the robot, so a
    ``Stretch`` subclass whose ``mobile_reach`` has the signature of the method before round 5 (no ``starts``) raised
    ``TypeError`` even with the default number of starts. The env now lends a class-level ``REACH_STARTS`` to the robot for the
    call and gives it back, so the override is called as before, and the number of starts is the env's, with or without a
    class-level override. Numbers of ``25cab20``, where the method was the env's (``round6-repro-25cab20.txt``, seed 0, goal 4 cm
    above the end effector): 5 starts 3.1e-8 m, 1 start 4.0e-6 m, 0 starts inf."""
    from assistive_mujoco.envs.agents.stretch import Stretch

    seen = []

    class OldSignatureStretch(Stretch):
        def mobile_reach(self, goal_pos, base_free=True, max_iters=200, damping=1e-2, max_step=0.1, seed=0):
            seen.append(self.REACH_STARTS)           # what the robot reads while the call runs
            return super().mobile_reach(goal_pos, base_free, max_iters, damping, max_step, seed)

    class RaisingStretch(Stretch):
        def mobile_reach(self, goal_pos, *args, **kwargs):
            seen.append(self.REACH_STARTS)
            raise RuntimeError('boom')

    def env_class(name, robot_class, **attrs):
        return type(name, (sie.ScratchItchStretchEnv,), dict(attrs, robot_class=robot_class))

    plain = {0: np.inf,                                      # no start at all: the best error stays infinite (25cab20: inf)
             1: _reach_error(type('ScratchItchStretchPlain1Env', (sie.ScratchItchStretchEnv,), {'REACH_STARTS': 1})),
             5: _reach_error(sie.ScratchItchStretchEnv)}
    assert 1e-7 < plain[1] < 1e-5 and plain[5] < 1e-6

    for starts in (5, 1, 0):                          # the robot's own 5 (no class-level override), then two class-level overrides
        attrs = {} if starts == 5 else {'REACH_STARTS': starts}
        del seen[:]
        cls = env_class('ScratchItchOldSignature%dEnv' % starts, OldSignatureStretch, **attrs)
        env = cls()
        try:
            env.reset(seed=0)
            goal = env.sim.data.site_xpos[env.ee_site] + np.array([0.0, 0.0, 0.04])
            assert env.mobile_reach(goal, seed=0) == plain[starts]       # the same number as the plain env gives
            assert seen == [starts]                                      # the override ran, and read the env's number
            assert env.robot.REACH_STARTS == 5 and 'REACH_STARTS' not in vars(env.robot)   # the robot is as it was
            env.REACH_STARTS = 1                                         # an instance assignment decides the next call too
            assert env.mobile_reach(goal, seed=0) == plain[1]
            if starts == 5:                                              # no class-level name: the view writes the robot's field, kept
                assert env.robot.REACH_STARTS == 1 and vars(env.robot)['REACH_STARTS'] == 1
            else:                                                        # a class-level name replaced the view: the env's own, lent
                assert env.robot.REACH_STARTS == 5 and 'REACH_STARTS' not in vars(env.robot)
        finally:
            env.close()

    # a robot that has a value of its own (an instance attribute, 0 included: it is a value, not "unset") gets it back after the lend
    for own in (0, 3):
        del seen[:]
        env = env_class('ScratchItchOwnValue%dEnv' % own, OldSignatureStretch, REACH_STARTS=1)()
        try:
            env.reset(seed=0)
            env.robot.REACH_STARTS = own                 # set on the robot, not through the env's name (a class-level 1 replaced the view)
            goal = env.sim.data.site_xpos[env.ee_site] + np.array([0.0, 0.0, 0.04])
            assert env.mobile_reach(goal, seed=0) == plain[1] and seen == [1]    # the env's class-level 1 decided the call
            assert vars(env.robot)['REACH_STARTS'] == own and env.robot.REACH_STARTS == own
        finally:
            env.close()

    # an override that raises: the robot is given back all the same (a class-level 0 against the robot's 5)
    del seen[:]
    env = env_class('ScratchItchRaisingEnv', RaisingStretch, REACH_STARTS=0)()
    try:
        env.reset(seed=0)
        with pytest.raises(RuntimeError, match='boom'):
            env.mobile_reach(np.zeros(3))
        assert seen == [0]
        assert env.robot.REACH_STARTS == 5 and 'REACH_STARTS' not in vars(env.robot)
    finally:
        env.close()


def test_jaco_observes_every_arm_joint_whatever_wheel_joints_says():
    """Card #118 review round 2: the moved Jaco inherited Robot.obs_joints, which drops ``wheel_joints``, so a
    ScratchItchJaco with ``robot_kwargs = {'wheel_joints': ['j2s7s300_joint_1']}`` observed 29 values where
    ``25cab20`` gave 30. The Jaco has no wheels: the field exists for the old positional constructor and
    changes nothing, in the properties (``obs_joints`` and the control properties the old ``Jaco`` overrode) and in the env."""
    from assistive_mujoco.envs.agents.jaco import Jaco
    from assistive_mujoco.envs.agents.stretch import Stretch
    joint_1, joint_7 = 'j2s7s300_joint_1', 'j2s7s300_joint_7'
    plain_robot = Jaco()
    assert Jaco(wheel_joints=[joint_1]).obs_joints == plain_robot.arm_joints
    for wheel_joints in ([joint_1], [joint_1, joint_7]):
        wheeled_robot = Jaco(wheel_joints=wheel_joints)
        assert wheeled_robot.obs_joints == plain_robot.arm_joints
        for prop in ('servo_joints', 'servo_force_limit', 'action_scale', 'duplication', 'servo_rate'):
            np.testing.assert_array_equal(getattr(wheeled_robot, prop), getattr(plain_robot, prop))
    # a robot that does have wheels still does not observe them
    stretch = Stretch()
    assert stretch.wheel_joints and not set(stretch.wheel_joints) & set(stretch.obs_joints)

    plain = sie.ScratchItchJacoEnv()
    wheeled = type('ScratchItchJacoWheelJointEnv', (sie.ScratchItchJacoEnv,),
                   {'robot_kwargs': {'wheel_joints': [joint_1]}})()
    try:
        obs_plain, _ = plain.reset(seed=0)
        obs_wheeled, _ = wheeled.reset(seed=0)
        assert plain.observation_space.shape == wheeled.observation_space.shape == (30,)
        assert obs_plain.shape == obs_wheeled.shape == (30,)
        np.testing.assert_array_equal(obs_plain, obs_wheeled)
        action = np.full(plain.action_space.shape, 0.3)
        for _ in range(3):
            step_plain, step_wheeled = plain.step(action), wheeled.step(action)
            np.testing.assert_array_equal(step_plain[0], step_wheeled[0])
            assert step_plain[1] == step_wheeled[1]
    finally:
        plain.close()
        wheeled.close()


def test_jaco_sends_one_target_per_action_whatever_action_duplication_says():
    """Card #118 review round 5 (Codex, finding 2): the old ``Jaco`` kept ``action_duplication = None`` as a class
    attribute that nothing read, and its ``duplication`` was one target per action. The moved ``Jaco`` inherited
    ``Robot.duplication``, so ``env.robot.action_duplication = [2, 0, 1, 1, 1, 1, 1]`` changed the servo targets of
    a step and ``[2, 1, 1, 1, 1, 1, 1]`` raised ValueError, where ``25cab20`` changed and raised nothing
    (``round5-repro-25cab20.txt``). The Stretch's duplication is its own and stays.

    The targets are compared as well as the observation: the servos saturate (1 N m), so a different target on the
    same side of the joint gives the same motion."""
    from assistive_mujoco.envs.agents.jaco import Jaco
    from assistive_mujoco.envs.agents.stretch import Stretch
    values = ([2, 0, 1, 1, 1, 1, 1], [2, 1, 1, 1, 1, 1, 1], [1, 1, 1, 4, 1])
    robot = Jaco()
    for value in values:
        robot.action_duplication = value
        np.testing.assert_array_equal(robot.duplication, np.ones(7, dtype=int))
    np.testing.assert_array_equal(Stretch().duplication, [1, 1, 1, 4, 1])

    def run(value, action):
        env = sie.ScratchItchJacoEnv()
        try:
            env.reset(seed=0)
            if value is not None:
                env.robot.action_duplication = value
            obs, reward, _, _, _ = env.step(action)
            return env.sim.data.ctrl[env.robot_actuators].copy(), obs, reward
        finally:
            env.close()

    for action in (np.zeros(7), np.ones(7)):
        ctrl, obs, reward = run(None, action)
        for value in values:
            got = run(value, action)         # [2, 1, ...] and [1, 1, 1, 4, 1] raised ValueError before the fix
            np.testing.assert_array_equal(got[0], ctrl)
            np.testing.assert_array_equal(got[1], obs)
            assert got[2] == reward


def test_a_jaco_whose_action_duplication_is_assigned_keeps_the_gain_rules_of_the_task():
    """Reviewer pass over card #118 round 5: Feeding, Drinking and Dressing (cards #70, #72, not in ``25cab20``) choose a
    gain rule by whether the robot duplicates its actions, as the Stretch does and upstream's ``take_step`` handles by
    passing the robot's own gains. The Jaco does not, whatever ``action_duplication`` holds: reading the raw field
    there would have treated a Jaco with the field assigned as a Stretch."""
    from assistive_mujoco.envs import dressing_envs, drinking_envs, feeding_envs
    for cls in (feeding_envs.FeedingJacoEnv, drinking_envs.DrinkingJacoEnv, dressing_envs.DressingJacoEnv):
        env = cls()
        try:
            rate, force = env.robot_servo_settings()
            assert not env.robot.duplicates_actions
            env.robot.action_duplication = [1] * 7
            assert not env.robot.duplicates_actions
            np.testing.assert_array_equal(env.robot_servo_settings()[0], rate)
            np.testing.assert_array_equal(env.robot_servo_settings()[1], force)
        finally:
            env.close()
    # the Drinking task's gain 0.005 / 0.02 s, times its 20 sub-steps, is the rule the Jaco takes; the Stretch keeps its own gains
    jaco, stretch = drinking_envs.DrinkingJacoEnv(), drinking_envs.DrinkingStretchEnv()
    try:
        np.testing.assert_allclose(jaco.robot_servo_settings()[0], jaco.MOTOR_GAIN / 0.02 * jaco.BULLET_SUBSTEPS)
        assert stretch.robot.duplicates_actions
        np.testing.assert_array_equal(stretch.robot_servo_settings()[0], stretch.robot.servo_rate * stretch.BULLET_SUBSTEPS)
    finally:
        jaco.close()
        stretch.close()


def test_a_jaco_subclass_with_its_own_post_init_calls_the_base_one_or_fails_at_reset():
    """Card #118 review round 6 (Codex, finding 2), documented in ``docs/mujoco-structure.md``. This pins a known, documented difference
    from ``25cab20``: the old ``Jaco`` had no base ``__post_init__``, so a ``@dataclass`` subclass could set ``action_multiplier`` in its own
    and reset. ``Robot.__post_init__`` builds ``hands``, which ``bind()`` reads (card #71): a subclass that does not call it fails at the
    reset (not restored, see ``DECISIONS.md``; if ``hands`` is ever built lazily this half of the test has to change with the doc). The form
    that calls it first works, and gives the same first observation, next observation and reward as the constructor keyword
    ``robot_kwargs={'action_multiplier': 2.0}``, which in turn equals ``25cab20``'s (``round6-repro-*.txt``)."""
    from dataclasses import dataclass
    from assistive_mujoco.envs.agents.jaco import Jaco

    @dataclass
    class WithoutSuper(Jaco):
        def __post_init__(self):
            self.action_multiplier = 2.0

    @dataclass
    class WithSuper(Jaco):
        def __post_init__(self):
            super().__post_init__()
            self.action_multiplier = 2.0

    def run(env_class):
        env = env_class()
        try:
            first, _ = env.reset(seed=0)
            second, reward, *_ = env.step(np.full(env.action_space.shape, 0.5))
            assert env.robot.action_multiplier == 2.0 and len(env.robot.hands) == 1
            return first, second, reward
        finally:
            env.close()

    with_super = run(type('ScratchItchJacoWithSuperEnv', (sie.ScratchItchJacoEnv,), {'robot_class': WithSuper}))
    keyword = run(type('ScratchItchJacoMultiplierKeywordEnv', (sie.ScratchItchJacoEnv,), {'robot_kwargs': {'action_multiplier': 2.0}}))
    assert np.isfinite(with_super[1]).all() and np.isfinite(with_super[2])
    for got, expected in zip(with_super, keyword):
        np.testing.assert_array_equal(got, expected)

    env = type('ScratchItchJacoWithoutSuperEnv', (sie.ScratchItchJacoEnv,), {'robot_class': WithoutSuper})()
    try:
        with pytest.raises(AttributeError, match='hands'):
            env.reset(seed=0)
    finally:
        env.close()
