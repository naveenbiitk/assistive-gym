"""The PR2, Baxter, Sawyer, Panda and Stretch in ScratchItch (card #68), in the style of the Jaco tests.

One env per robot for the module (resets of the base-search robots take 1-3 s). The FK parity tests
need pybullet (marker ``parity``). tools/card68_checks.py writes the longer runs (20 reset seeds, 5
rollout seeds per robot)."""
import os

import numpy as np
import pytest
import gymnasium as gym

import mujoco
import assistive_mujoco
from assistive_mujoco.core.sim import SimulationUnstable
from assistive_mujoco.core.transforms import multiply_transforms, quat_from_euler, rotate, xyzw_to_wxyz
from assistive_mujoco.tasks import scratch_itch as si

from conftest import REPO
from test_physics_and_model import _assert_settings
from test_seeding_and_actions import JOINT_LIMIT_TOL

FORCE_LIMIT = 1000.0   # N, the card #44 threshold
NEW_ROBOTS = ('PR2', 'Baxter', 'Sawyer', 'Panda', 'Stretch')
ENVS = {'PR2': si.ScratchItchPR2Env, 'Baxter': si.ScratchItchBaxterEnv, 'Sawyer': si.ScratchItchSawyerEnv,
        'Panda': si.ScratchItchPandaEnv, 'Stretch': si.ScratchItchStretchEnv}
# actions, driven joints (servos), observed robot joints; upstream's action and observation sizes
SIZES = {'PR2': (7, 7, 7), 'Baxter': (7, 7, 7), 'Sawyer': (7, 7, 7), 'Panda': (7, 7, 7), 'Stretch': (5, 8, 3)}
PLACEMENT = {'PR2': 'toc', 'Baxter': 'toc', 'Sawyer': 'toc', 'Panda': 'wheelchair', 'Stretch': 'mobile'}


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
    stays where reset put it; the Stretch stays upright on the floor."""
    name, env = robot_env
    for seed in (0, 1):
        obs, info = env.reset(seed=seed)
        env.action_space.seed(seed)
        b0, q0 = (x.copy() for x in env.robot_base_frame())
        peak = 0.0
        for i in range(1, 201):
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            assert np.all(np.isfinite(obs)) and np.isfinite(reward) and np.all(np.isfinite(env.sim.data.qvel))
            assert terminated is False and truncated == (i == 200)
            peak = max(peak, info['total_force_on_human'])
            bp, bq = env.robot_base_frame()
            if name == 'Stretch':
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, bq)
                assert R[8] > np.cos(np.deg2rad(10)) and abs(bp[2] - b0[2]) < 0.02, (i, bp, R[8])
            else:
                np.testing.assert_array_equal(bp, b0)
        assert peak < FORCE_LIMIT, (seed, peak)


def test_placement(robot_env):
    """Wheelchair mount (Panda), TOC base search (PR2, Baxter, Sawyer) or random mobile base
    (Stretch), with upstream's ranges; the mount post and bar exist only for a mounted robot."""
    name, env = robot_env
    r = env.robot
    task = env.task
    offset = np.array(r.toc_base_pos_offset[task])
    m = env.sim.model
    mount = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in si.WHEELCHAIR_MOUNT_GEOMS]
    assert r.placement == PLACEMENT[name]
    assert all(g >= 0 for g in mount) == r.wheelchair_mounted and (r.wheelchair_mounted or all(g < 0 for g in mount))
    for seed in range(3):
        obs, info = env.reset(seed=seed)
        bp, bq = env.robot_base_frame()
        yaw = _yaw(bq)
        if r.placement == 'wheelchair':
            np.testing.assert_allclose(bp, np.array(si.WHEELCHAIR_POS) + offset, atol=1e-9)
            assert yaw == pytest.approx(-np.pi / 2, abs=1e-9)
            assert info['ik_success']   # the Panda's IK reached 20 of 20 targets (card #68 resets.csv)
        elif r.placement == 'toc':
            rel = bp - (si.TOC_BASE_ORIGIN + offset)
            assert -0.5 <= rel[0] <= 0 and -0.5 <= rel[1] <= 0.5 and abs(rel[2]) < 1e-9, rel
            assert abs(np.degrees(yaw)) <= 30 + 1e-9
            # the end-effector goal is always among the reached ones (upstream's TOC rule)
            assert 1 <= info['toc_goals_reached'] <= 4
            assert np.linalg.norm(env.sim.data.site_xpos[env.ee_site] - env.target_ee_pos) < si.TOC_IK_THRESHOLD
        else:
            rel = bp - offset
            assert np.all(np.abs(rel[:2]) <= 0.1) and abs(rel[2]) < 1e-9, rel
            dyaw = (yaw - np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
            assert abs(np.degrees(dyaw)) <= 30 + 1e-9
            assert 0.65 <= env.sim.data.qpos[env.lift_qadr] <= 0.85
        assert info['human_clearance'] >= 0.0


def test_stretch_action_mapping_and_hold():
    """The Stretch's 5 actions drive 8 joints (the 8-vs-5 bug): wheels, lift, the 4 telescoping
    arm joints with one target, wrist yaw; the observation leaves out the wheels. With zero actions
    the base and the lift hold (card #68: the base's frictionless contact uses condim 1)."""
    env = si.ScratchItchStretchEnv()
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


def test_stretch_base_contact_is_frictionless_condim1():
    """The cause of the card #68 Stretch blow-up: the frictionless base geoms keep condim 1 and
    priority 1 (zero friction in a pyramidal cone fed energy into the wheels)."""
    env = si.ScratchItchStretchEnv()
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
    env = si.ScratchItchSawyerEnv()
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
REF_ASSETS = os.path.join(REPO, 'assistive_gym', 'envs', 'assets')


def _rot_angle(q_a, q_b):
    dq = np.zeros(4)
    mujoco.mju_mulQuat(dq, np.array([q_a[0], -q_a[1], -q_a[2], -q_a[3]]), np.asarray(q_b, dtype=np.float64))
    return 2 * np.arctan2(np.linalg.norm(dq[1:]), abs(dq[0]))


@pytest.mark.parity
@pytest.mark.parametrize('name', NEW_ROBOTS)
def test_forward_kinematics_matches_pybullet_in_the_scene(name):
    """Every link frame, the base frame and the tool pose at 20 random settings of the driven
    joints, in the ScratchItch scene, MuJoCo vs PyBullet (the URDF upstream loads): 1 mm, 1e-3 rad."""
    p = pytest.importorskip('pybullet')
    from assistive_mujoco.assets.build import ROBOT_URDFS
    from assistive_mujoco.core.scene import attach_asset
    env = ENVS[name]()
    cid = p.connect(p.DIRECT)
    try:
        env.reset(seed=0)
        m, d, r = env.sim.model, env.sim.data, env.robot
        urdf, tool_link, _ = ROBOT_URDFS[r.asset.split('/')[0]]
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
