"""The capsule human in a scene: attach it, keep some joints live, freeze the rest.

Reference link names (``Human.right_shoulder`` = link 5 and so on) map to body names
through :data:`assistive_mujoco.human.params.LINK_ALIASES`; the body frame equals the
reference link frame.

Upstream (``agents/human.py`` ``Human.setup_joints`` with ``use_static_joints=True``, card #85)
makes a non-controllable human like this, and the port follows it:

* every joint outside ``controllable_joint_indices`` is static (upstream: mass 0 on the
  link, which Bullet cannot move). Here those joints are removed and their bodies welded
  at the seated pose; the bodies keep their real masses.
* the controllable joints (the right arm in ScratchItch) stay live with their real masses,
  held by weak position servos (:func:`add_human` adds them; the task sets gains and force
  limits from the impairment).
* the whole human has zero gravity (upstream ``human.set_gravity(0, 0, 0)``, a per-body
  gravity of Zackory's bullet3): here ``gravcomp = 1`` on every human body.
* self-collision follows ``human_creation.py``: only arms and legs collide with the other
  body parts (:func:`upstream_self_collision`).
* the seated pose is ``setup_joints``'s: each joint at its task value (0 if none), clipped
  to its limits, which ``limit_scale`` shrinks (:class:`SeatedPoser`).
"""
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import mujoco

from ..core.scene import asset_path, attach_asset, freeze_joints
from .params import LINK_ALIASES, SITTING_POSE, human_params

PREFIX = 'human/'
GENDERS = ('male', 'female')


def asset_for(gender: str) -> str:
    if gender not in GENDERS:
        raise ValueError("gender must be 'male' or 'female', got %r" % (gender,))
    return 'human/human_%s.xml' % gender


def body_name(link: str) -> str:
    """Body name in the scene for a reference link name, e.g. 'right_shoulder' -> 'human/right_upperarm'."""
    return PREFIX + LINK_ALIASES[link]


def servo_name(joint: str) -> str:
    return PREFIX + 'servo_' + joint


def upstream_self_collision(link_a: int, link_b: int, num_links: int = 42) -> bool:
    """Whether upstream's human (``human_creation.create_human``) lets links a and b collide:
    all pairs off, then right arm 3-9 with the base and links 10+, left arm 13-19 with
    links -1..9 and 20+, right leg 28-34 with -1..23 and 35+, left leg 35+ with -1..23 and 28-34."""
    rules = [(range(3, 10), [-1] + list(range(10, num_links))),
             (range(13, 20), list(range(-1, 10)) + list(range(20, num_links))),
             (range(28, 35), list(range(-1, 24)) + list(range(35, num_links))),
             (range(35, num_links), list(range(-1, 24)) + list(range(28, 35)))]
    for i_set, j_set in rules:
        if (link_a in i_set and link_b in j_set) or (link_b in i_set and link_a in j_set):
            return True
    return False


def add_frozen_human(spec: mujoco.MjSpec, gender: str, pose: Optional[Dict[str, float]] = None):
    """Attach the human and freeze every joint at ``pose`` (radians; joints not named are 0).
    Card #67's fully static human; ScratchItch now uses :func:`add_human`."""
    add_human(spec, gender, live_joints=(), pose=pose)


def add_human(spec: mujoco.MjSpec, gender: str, live_joints: Sequence[str], pose: Optional[Dict[str, float]] = None,
              servo_force: float = 1.0):
    """Attach the human; keep ``live_joints`` (names without prefix) as hinge joints with a
    position servo each, freeze all other joints at ``pose`` (unclipped; the task re-poses
    the frozen bodies per reset with :class:`SeatedPoser`), turn on gravity compensation on
    every human body and add the reference's self-collision exclusions for the live bodies."""
    pose = SITTING_POSE if pose is None else pose
    params = human_params(gender)
    attach_asset(spec, asset_for(gender), PREFIX)
    live = set(live_joints)
    unknown = live - set(params.joint_names())
    if unknown:
        raise KeyError('not joints of the human: %s' % sorted(unknown))
    freeze_joints(spec, {PREFIX + k: v for k, v in pose.items()},
                  [PREFIX + j for j in params.joint_names() if j not in live])
    for b in params.bodies:
        spec.body(PREFIX + b.name).gravcomp = 1.0
    # self-collision: MuJoCo never collides two bodies welded to the world, so only pairs with a
    # live body matter; exclude those the reference does not collide
    live_bodies = [b for b in params.bodies if any(j.name in live for j in b.joints)]
    for a in live_bodies:
        for b in params.bodies:
            if b.name == a.name:
                continue
            if not upstream_self_collision(a.pybullet_link, b.pybullet_link):
                spec.add_exclude(bodyname1=PREFIX + a.name, bodyname2=PREFIX + b.name)
    for name in live_joints:
        joint = spec.joint(PREFIX + name)
        act = spec.add_actuator(name=servo_name(name), target=PREFIX + name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=1.0, kv=1.0)  # gains are set per reset by the task
        act.forcerange = [-servo_force, servo_force]
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE  # upstream's tremor targets are not clipped


class SeatedPoser:
    """Upstream ``Human.init`` + ``setup_joints`` pose for one gender, written into a task model.

    Upstream: every joint starts at 0; ``Agent.init`` and ``setup_joints`` clip each joint to
    its limits (``set_joint_angles(use_limits=True)``); the task's ``joints_positions`` are
    set, also clipped. So joint j ends at ``clip(pose.get(j, 0), lo_j * s, hi_j * s)`` with
    ``s = limit_scale`` for the joints ``human_creation`` scales (arms, neck, head), and the
    unscaled limits for the others (waist, legs). With ``s < 0.70`` the elbows cannot bend
    to 90 degrees, and the left shoulder's x joint always sits at ``-5 s`` degrees (its range
    is ``[-198, -5] s``).

    The task model has the live joints only. This class poses a jointed copy of the human
    (the generated asset) and copies the frozen bodies' parent-relative poses into the task
    model (``body_pos``/``body_quat``), scales the live joints' ranges and returns the live
    joint angles."""

    def __init__(self, gender: str, model: mujoco.MjModel, live_joints: Sequence[str],
                 pose: Optional[Dict[str, float]] = None):
        self.params = human_params(gender)
        self.pose = dict(SITTING_POSE if pose is None else pose)
        self.live_joints = list(live_joints)
        self.ref = mujoco.MjModel.from_xml_path(asset_path(asset_for(gender)))
        self.ref_data = mujoco.MjData(self.ref)
        self.ref_range = self.ref.jnt_range.copy()
        defs = {j.name: j for b in self.params.bodies for j in b.joints}
        self.ref_joint_scaled = np.array([defs[self.ref.joint(i).name].scaled_by_limit_scale
                                          for i in range(self.ref.njnt)])
        self.ref_joint_value = np.array([self.pose.get(self.ref.joint(i).name, 0.0) for i in range(self.ref.njnt)])
        # task-model ids
        self.model = model
        self.live_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, PREFIX + j) for j in live_joints])
        self.live_ref_ids = np.array([mujoco.mj_name2id(self.ref, mujoco.mjtObj.mjOBJ_JOINT, j) for j in live_joints])
        self.live_range = model.jnt_range[self.live_ids].copy()
        self.live_scaled = self.ref_joint_scaled[self.live_ref_ids]
        self.frozen = []   # (task body id, ref body id, ref parent id) for every welded body below the chest
        for b in self.params.bodies:
            if b.parent is None:
                continue
            tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PREFIX + b.name)
            if model.body_jntnum[tid] == 0:
                rid = mujoco.mj_name2id(self.ref, mujoco.mjtObj.mjOBJ_BODY, b.name)
                self.frozen.append((tid, rid, self.ref.body_parentid[rid]))

    def close(self):
        self.model = None
        self.ref = None
        self.ref_data = None

    def joint_ranges(self, limit_scale: float) -> np.ndarray:
        """Ranges of all joints of the jointed human (in its joint order) for this limit_scale."""
        scale = np.where(self.ref_joint_scaled, limit_scale, 1.0)
        return self.ref_range * scale[:, None]

    def seated_angles(self, limit_scale: float) -> Dict[str, float]:
        rng = self.joint_ranges(limit_scale)
        q = np.clip(self.ref_joint_value, rng[:, 0], rng[:, 1])
        return {self.ref.joint(i).name: float(q[i]) for i in range(self.ref.njnt)}

    def apply(self, limit_scale: float) -> np.ndarray:
        """Write the seated pose for ``limit_scale`` into the task model; return the live joint
        angles (in ``live_joints`` order). The caller writes them to ``qpos``."""
        rng = self.joint_ranges(limit_scale)
        q = np.clip(self.ref_joint_value, rng[:, 0], rng[:, 1])
        d = self.ref_data
        d.qpos[self.ref.jnt_qposadr] = q
        mujoco.mj_kinematics(self.ref, d)
        inv = np.zeros(4)
        rel = np.zeros(3)
        relq = np.zeros(4)
        for tid, rid, pid in self.frozen:
            mujoco.mju_negQuat(inv, d.xquat[pid])
            mujoco.mju_rotVecQuat(rel, d.xpos[rid] - d.xpos[pid], inv)
            mujoco.mju_mulQuat(relq, inv, d.xquat[rid])
            self.model.body_pos[tid] = rel
            self.model.body_quat[tid] = relq
        scale = np.where(self.live_scaled, limit_scale, 1.0)
        self.model.jnt_range[self.live_ids] = self.live_range * scale[:, None]
        return q[self.live_ref_ids].copy()
