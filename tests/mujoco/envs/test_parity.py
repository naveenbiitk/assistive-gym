"""Parity with the PyBullet reference. Skipped when pybullet is not installed."""
import importlib.util
import os

import numpy as np
import pytest
import mujoco

from assistive_mujoco.core.scene import asset_path
from assistive_mujoco.core.transforms import quat_from_euler, xyzw_to_wxyz
from assistive_mujoco.envs.human_creation import SeatedPoser
from assistive_mujoco.envs.human_params import RIGHT_ARM_JOINTS, human_params
from assistive_mujoco.envs.scratch_itch_envs import ScratchItchJacoEnv

from conftest import REPO

p = pytest.importorskip('pybullet')
pytestmark = pytest.mark.parity

REF_ASSETS = os.path.join(REPO, 'legacy', 'assistive_gym', 'envs', 'assets')
TOL_POS = 1e-3     # m, the card's tolerance
TOL_ROT = 1e-3     # rad


def _rot_angle(q_a, q_b):
    """Angle between two orientations given as MuJoCo quaternions."""
    dq = np.zeros(4)
    mujoco.mju_mulQuat(dq, np.array([q_a[0], -q_a[1], -q_a[2], -q_a[3]]), np.asarray(q_b, dtype=np.float64))
    return 2 * np.arctan2(np.linalg.norm(dq[1:]), abs(dq[0]))


@pytest.fixture
def bullet():
    cid = p.connect(p.DIRECT)
    yield cid
    p.disconnect(cid)


def test_euler_convention_matches_pybullet(bullet):
    rng = np.random.default_rng(0)
    for _ in range(20):
        rpy = rng.uniform(-np.pi, np.pi, 3)
        ref = xyzw_to_wxyz(p.getQuaternionFromEuler(rpy, physicsClientId=bullet))
        assert _rot_angle(ref, quat_from_euler(rpy)) < 1e-9


def test_jaco_forward_kinematics_matches_pybullet(bullet):
    """Every link frame of the Jaco at 20 random joint settings, MuJoCo vs PyBullet (DAE meshes, original URDF)."""
    body = p.loadURDF(os.path.join(REF_ASSETS, 'jaco', 'j2s7s300_gym.urdf'), useFixedBase=True, physicsClientId=bullet)
    model = mujoco.MjModel.from_xml_path(asset_path('jaco', 'jaco.xml'))
    data = mujoco.MjData(model)
    joints = []
    for j in range(p.getNumJoints(body, physicsClientId=bullet)):
        info = p.getJointInfo(body, j, physicsClientId=bullet)
        link_name = info[12].decode()
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, link_name)
        assert bid >= 0, link_name
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, info[1].decode())
        joints.append((j, info[2], info[8], info[9], bid, jid))
    movable = [jt for jt in joints if jt[1] == p.JOINT_REVOLUTE]
    assert len(movable) == 10  # 7 arm + 3 finger joints
    rng = np.random.default_rng(67)
    worst_pos, worst_rot = 0.0, 0.0
    for _ in range(20):
        for j, _, lo, hi, _, jid in movable:
            q = rng.uniform(lo, hi)
            p.resetJointState(body, j, q, physicsClientId=bullet)
            data.qpos[model.jnt_qposadr[jid]] = q
        mujoco.mj_kinematics(model, data)
        for j, _, _, _, bid, _ in joints:
            st = p.getLinkState(body, j, computeForwardKinematics=True, physicsClientId=bullet)
            worst_pos = max(worst_pos, np.linalg.norm(np.array(st[4]) - data.xpos[bid]))
            worst_rot = max(worst_rot, _rot_angle(xyzw_to_wxyz(st[5]), data.xquat[bid]))
    assert worst_pos < TOL_POS, worst_pos
    assert worst_rot < TOL_ROT, worst_rot


def _reference_human(cid, gender, angles):
    """The fork's PyBullet capsule human (same shapes and frames as upstream's; the fork only drops
    the joint limits stock pybullet cannot take) with the given joint angles by name."""
    path = os.path.join(REPO, 'legacy', 'assistive_gym', 'envs', 'human_creation.py')
    spec = importlib.util.spec_from_file_location('ref_human_creation', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    hc = mod.HumanCreation(cid, np_random=np.random.default_rng(0))
    body = hc.create_human(static=True, limit_scale=1.0, gender=gender)
    # Human.init: seated in the wheelchair; ScratchItchEnv.reset: seated joint angles, all others 0
    p.resetBasePositionAndOrientation(body, [0, 0.03, 0.89 if gender == 'male' else 0.86], [0, 0, 0, 1],
                                      physicsClientId=cid)
    params = human_params(gender)
    index = {j.name: j.pybullet_index for b in params.bodies for j in b.joints}
    by_index = {index[name]: value for name, value in angles.items()}
    for j in range(p.getNumJoints(body, physicsClientId=cid)):
        p.resetJointState(body, j, by_index.get(j, 0.0), 0, physicsClientId=cid)
    return body


@pytest.mark.parametrize('gender,limit_scale', [('male', 1.0), ('female', 1.0), ('male', 0.55), ('female', 0.8)])
def test_seated_human_link_frames_match_pybullet(bullet, gender, limit_scale):
    """The port's seated human after reset (frozen bodies re-posed, right arm joints set) has the
    link frames of the PyBullet human at upstream's clipped seated angles."""
    env = ScratchItchJacoEnv()
    draws = dict(gender=gender, impairment='limits' if limit_scale < 1 else 'none', limit_scale=limit_scale,
                 strength=1.0, tremors=np.zeros(10))
    env.reset(seed=0, options={'human_draws': draws})
    model, data = env.sim.model, env.sim.data
    angles = SeatedPoser(gender, model, RIGHT_ARM_JOINTS).seated_angles(limit_scale)
    ref = _reference_human(bullet, gender, angles)
    mujoco.mj_kinematics(model, data)
    for b in human_params(gender).bodies:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'human/' + b.name)
        if b.pybullet_link == -1:
            pos, orn = p.getBasePositionAndOrientation(ref, physicsClientId=bullet)
        else:
            st = p.getLinkState(ref, b.pybullet_link, computeForwardKinematics=True, physicsClientId=bullet)
            pos, orn = st[4], st[5]
        assert np.linalg.norm(np.array(pos) - data.xpos[bid]) < TOL_POS, b.name
        assert _rot_angle(xyzw_to_wxyz(orn), data.xquat[bid]) < TOL_ROT, b.name
    env.close()


def test_scene_poses_match_reference_constants():
    """Robot base and wheelchair placement used by ScratchItchEnv.reset in the reference."""
    model = ScratchItchJacoEnv.compiled_model('male')
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'robot/root')
    np.testing.assert_allclose(data.xpos[base], [-0.35, -0.3, 0.36], atol=1e-12)
    assert _rot_angle(data.xquat[base], quat_from_euler([0, 0, -np.pi / 2])) < 1e-9
    chair = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'furniture/wheelchair')
    np.testing.assert_allclose(data.xpos[chair], [0, 0, 0.06], atol=1e-12)
