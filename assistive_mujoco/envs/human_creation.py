"""Build the capsule human, put it into a scene and pose it (upstream ``envs/human_creation.py``).

The body is built as an MjSpec from the numbers in :mod:`assistive_mujoco.envs.human_params`.
The spec has all 41 hinge joints of the reference (the reference's link 24 is a
fixed joint and has no counterpart here), at the zero pose. A task that wants a
static human freezes a pose with :func:`assistive_mujoco.core.scene.freeze_joints`,
which is what the PyBullet reference does with mass-0 links.

Masses: each body gets ``mass_fraction * mass`` of the reference (card #85: the real
masses, held against gravity by ``gravcomp`` in the task, never mass 0). Centre of mass
and inertia are those of the body's collision shapes as uniform solids (MuJoCo computes
them from the geoms; :func:`set_inertia_from_geometry`), scaled to that mass. The
reference instead puts the centre of mass at the link frame and uses the inertia of the
shapes' bounding box about that point (Bullet's ``btCompoundShape`` approximation), which
is not a physical body; both are listed in docs/mujoco-migration.md.

* Sizes: :class:`BodySize` (upstream ``create_human``'s ``mass``, ``radius_scale``,
  ``height_scale``) and :func:`human_spec`, which builds the jointed human in code. The default
  size is the committed asset ``assets/human/human_<gender>.xml`` (a test checks they are the
  same model).
* Scene: :func:`add_human` attaches the body and keeps some joints live. Reference link names
  (``Human.right_shoulder`` = link 5 and so on) map to body names through
  :data:`assistive_mujoco.envs.human_params.LINK_ALIASES`; the body frame equals the reference
  link frame.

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
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import mujoco

from ..core.scene import ASSET_DIR, asset_path, attach_asset, freeze_joints
from ..core.transforms import quat_from_euler
from .human_params import LINK_ALIASES, SITTING_POSE, HumanParams, human_params

DEFAULT_SKIN_RGBA = (0.8, 0.6, 0.4, 1.0)
PREFIX = 'human/'
GENDERS = ('male', 'female')
DEFAULT_MASS = {'male': 78.4, 'female': 62.5}   # config.ini [human_male] / [human_female]


def set_inertia_from_geometry(spec: mujoco.MjSpec, masses: Dict[str, float]):
    """Give each named body of ``spec`` the given mass, with the centre of mass and inertia
    of its collision geoms as uniform solids (visual geoms do not count).

    MuJoCo computes the geometry part (a compile with unit density on the collision geoms);
    the result is written as an explicit inertial, so the mass is exact in the file."""
    probe = spec.copy()
    for b in probe.bodies:
        b.explicitinertial = False
    for g in probe.geoms:
        g.density = 1000.0 if (g.contype or g.conaffinity) else 0.0
    probe.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_TRUE
    model = probe.compile()
    for name, mass in masses.items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise KeyError(name)
        body = spec.body(name)
        scale = mass / model.body_mass[bid]
        body.explicitinertial = True
        body.mass = mass
        body.ipos = model.body_ipos[bid].copy()
        body.iquat = model.body_iquat[bid].copy()
        body.inertia = model.body_inertia[bid] * scale


def build_human_spec(params: HumanParams, head_collision_files: List[str], head_visual_file: Optional[str],
                     limit_scale: float = 1.0, rgba=DEFAULT_SKIN_RGBA, meshdir: Optional[str] = None) -> mujoco.MjSpec:
    """MjSpec of the human with joints. ``head_collision_files`` are the convex parts of the
    reference's VHACD head mesh (paths relative to ``meshdir``, which the inertia computation
    needs to read the head meshes)."""
    spec = mujoco.MjSpec()
    spec.modelname = 'human_%s' % params.gender
    spec.compiler.degree = False
    head_scale = None
    bodies: Dict[str, mujoco.MjsBody] = {}
    for b in params.bodies:
        parent = spec.worldbody if b.parent is None else bodies[b.parent]
        body = parent.add_body(name=b.name, pos=list(b.pos))
        if b.parent is None:
            # Human.init places the chest at (0, 0.03, base_height), upright, in the wheelchair
            body.pos = [0.0, 0.03, params.base_height]
        bodies[b.name] = body
        for j in b.joints:
            scale = limit_scale if j.scaled_by_limit_scale else 1.0
            body.add_joint(name=j.name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=list(j.axis), pos=list(j.anchor),
                           range=[np.deg2rad(j.lower_deg) * scale, np.deg2rad(j.upper_deg) * scale],
                           limited=mujoco.mjtLimited.mjLIMITED_TRUE)
        for g in b.geoms:
            quat = quat_from_euler(g.euler)
            common = dict(pos=list(g.pos), quat=list(quat), rgba=list(rgba))
            if not g.collide:
                common.update(contype=0, conaffinity=0, group=1)
            if g.kind == 'capsule':
                body.add_geom(name=g.name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[g.radius, g.length / 2.0, 0], **common)
            elif g.kind == 'sphere':
                body.add_geom(name=g.name, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[g.radius, 0, 0], **common)
            elif g.kind == 'mesh':
                head_scale = g.scale
                for k, fname in enumerate(head_collision_files):
                    mname = '%s_%d' % (g.mesh, k)
                    spec.add_mesh(name=mname, file=fname, scale=[g.scale] * 3)
                    body.add_geom(name='%s_%d' % (g.name, k), type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname,
                                  group=3, **common)
                if head_visual_file is not None:
                    spec.add_mesh(name=g.visual_mesh, file=head_visual_file, scale=[g.scale] * 3)
                    body.add_geom(name=g.name + '_visual', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=g.visual_mesh,
                                  contype=0, conaffinity=0, group=1, pos=list(g.pos), quat=list(quat), rgba=list(rgba))
            else:
                raise ValueError(g.kind)
    assert head_scale is not None, 'params define no head mesh'
    if meshdir is not None:
        spec.meshdir = meshdir
    set_inertia_from_geometry(spec, {b.name: b.mass_fraction * params.mass for b in params.bodies})
    return spec


def default_human_spec(gender: str, head_collision_files: List[str], head_visual_file: Optional[str],
                       meshdir: Optional[str] = None) -> mujoco.MjSpec:
    return build_human_spec(human_params(gender), head_collision_files, head_visual_file, meshdir=meshdir)


# --------------------------------------------------------------------------- sizes
@dataclass(frozen=True)
class BodySize:
    """Upstream ``create_human(mass, radius_scale, height_scale)``. ``mass`` None is the gender's
    default (78.4 kg male, 62.5 kg female, config.ini). Upstream applies ``radius_scale`` to every
    capsule and sphere radius and to the radius-dependent offsets, ``height_scale`` to lengths and
    heights; the head mesh keeps its 0.89 scale."""
    mass: Optional[float] = None
    radius_scale: float = 1.0
    height_scale: float = 1.0

    def resolved_mass(self, gender: str) -> float:
        return float(self.mass) if self.mass is not None else DEFAULT_MASS[gender]

    def is_default(self, gender: str) -> bool:
        return (self.resolved_mass(gender) == DEFAULT_MASS[gender] and self.radius_scale == 1.0
                and self.height_scale == 1.0)

    def key(self, gender: str) -> tuple:
        return (self.resolved_mass(gender), float(self.radius_scale), float(self.height_scale))


DEFAULT_SIZE = BodySize()
HEAD_MESHDIR = os.path.join(ASSET_DIR, 'human', 'meshes')


def head_mesh_files(gender: str) -> Tuple[List[str], str]:
    """The generated head meshes (convex collision parts in order, visual mesh), file names in
    :data:`HEAD_MESHDIR`."""
    stem = 'head_%s_collision_' % gender
    parts = sorted((f for f in os.listdir(HEAD_MESHDIR) if f.startswith(stem) and f.endswith('.obj')),
                   key=lambda f: int(f[len(stem):-4]))
    if not parts:
        raise FileNotFoundError('no head meshes for %s in %s (run python -m assistive_mujoco.envs.assets.build)'
                                % (gender, HEAD_MESHDIR))
    return parts, 'head_%s.obj' % gender


def params_for(gender: str, size: Optional[BodySize] = None) -> HumanParams:
    size = DEFAULT_SIZE if size is None else size
    if gender not in GENDERS:
        raise ValueError("gender must be 'male' or 'female', got %r" % (gender,))
    return human_params(gender, mass=size.resolved_mass(gender), radius_scale=size.radius_scale,
                        height_scale=size.height_scale)


def human_spec(gender: str, size: Optional[BodySize] = None, limit_scale: float = 1.0,
               rgba=DEFAULT_SKIN_RGBA) -> mujoco.MjSpec:
    """The jointed human of this size at the zero pose, built in code (:func:`build_human_spec`), with
    absolute mesh paths so it can be attached to any scene. The chest is at upstream ``Human.init``'s
    seated base position (0, 0.03, 0.89 male / 0.86 female)."""
    parts, visual = head_mesh_files(gender)
    spec = build_human_spec(params_for(gender, size), parts, visual, limit_scale=limit_scale, rgba=rgba,
                            meshdir=HEAD_MESHDIR)
    for m in spec.meshes:
        if m.file and not os.path.isabs(m.file):
            m.file = os.path.join(HEAD_MESHDIR, m.file)
    spec.meshdir = ''
    return spec


# --------------------------------------------------------------------------- scene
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


def is_default_size(gender: str, size: Optional[BodySize]) -> bool:
    return size is None or size.is_default(gender)


def add_human(spec: mujoco.MjSpec, gender: str, live_joints: Sequence[str], pose: Optional[Dict[str, float]] = None,
              servo_force: float = 1.0, size: Optional[BodySize] = None, gravcomp: float = 1.0,
              servos: bool = True, free_base: bool = False):
    """Attach the human; keep ``live_joints`` (names without prefix) as hinge joints with a
    position servo each, freeze all other joints at ``pose`` (unclipped; the task re-poses
    the frozen bodies per reset with :class:`SeatedPoser`), set gravity compensation on
    every human body and add the reference's self-collision exclusions for the live bodies.

    Card #69 options: ``size`` (upstream ``create_human``'s mass, radius and height scales; the
    default size attaches the committed asset, any other builds the human in code with the same
    builder); ``gravcomp`` (1 is upstream's per-body gravity 0; ``1 - 1/9.81`` its gravity -1 in the
    bed tasks); ``servos`` False leaves the live joints passive (upstream's motors disabled);
    ``free_base`` gives the chest a free joint (upstream's ``fixed_human_base=False``)."""
    pose = SITTING_POSE if pose is None else pose
    params = params_for(gender, size) if not is_default_size(gender, size) else human_params(gender)
    if is_default_size(gender, size):
        attach_asset(spec, asset_for(gender), PREFIX)
    else:
        frame = spec.worldbody.add_frame()
        spec.attach(human_spec(gender, size), prefix=PREFIX, frame=frame)
    live = set(live_joints)
    unknown = live - set(params.joint_names())
    if unknown:
        raise KeyError('not joints of the human: %s' % sorted(unknown))
    freeze_joints(spec, {PREFIX + k: v for k, v in pose.items()},
                  [PREFIX + j for j in params.joint_names() if j not in live])
    for b in params.bodies:
        spec.body(PREFIX + b.name).gravcomp = gravcomp
    if free_base:
        spec.body(PREFIX + 'chest').add_freejoint(name=PREFIX + 'base')
    # self-collision: MuJoCo never collides two bodies welded to the world, so only pairs with a
    # live body matter; exclude those the reference does not collide
    live_bodies = [b for b in params.bodies if any(j.name in live for j in b.joints)]
    for a in live_bodies:
        for b in params.bodies:
            if b.name == a.name:
                continue
            if not upstream_self_collision(a.pybullet_link, b.pybullet_link):
                spec.add_exclude(bodyname1=PREFIX + a.name, bodyname2=PREFIX + b.name)
    for name in (live_joints if servos else ()):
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
                 pose: Optional[Dict[str, float]] = None, size: Optional[BodySize] = None):
        self.params = human_params(gender) if is_default_size(gender, size) else params_for(gender, size)
        self.pose = dict(SITTING_POSE if pose is None else pose)
        self.live_joints = list(live_joints)
        if is_default_size(gender, size):
            self.ref = mujoco.MjModel.from_xml_path(asset_path(asset_for(gender)))
        else:
            self.ref = human_spec(gender, size).compile()
        self.ref_data = mujoco.MjData(self.ref)
        self.ref_range = self.ref.jnt_range.copy()
        defs = {j.name: j for b in self.params.bodies for j in b.joints}
        self.ref_joint_scaled = np.array([defs[self.ref.joint(i).name].scaled_by_limit_scale
                                          for i in range(self.ref.njnt)])
        self.ref_joint_value = np.array([self.pose.get(self.ref.joint(i).name, 0.0) for i in range(self.ref.njnt)])
        # task-model ids
        self.model = model
        self.live_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, PREFIX + j) for j in live_joints],
                                 dtype=int)
        self.live_ref_ids = np.array([mujoco.mj_name2id(self.ref, mujoco.mjtObj.mjOBJ_JOINT, j) for j in live_joints],
                                     dtype=int)
        self.live_range = model.jnt_range[self.live_ids].copy()
        self.live_scaled = self.ref_joint_scaled[self.live_ref_ids]
        self.root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PREFIX + 'chest')
        self.ref_index = {self.ref.joint(i).name: i for i in range(self.ref.njnt)}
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

    def apply(self, limit_scale: float, angles: Optional[Dict[str, float]] = None) -> np.ndarray:
        """Write the seated pose for ``limit_scale`` into the task model; return the live joint
        angles (in ``live_joints`` order). The caller writes them to ``qpos``. ``angles`` replaces
        the pose's value of the named joints (clipped like them)."""
        rng = self.joint_ranges(limit_scale)
        value = self.ref_joint_value.copy()
        for name, angle in (angles or {}).items():
            value[self.ref_index[name]] = angle
        q = np.clip(value, rng[:, 0], rng[:, 1])
        return self.apply_configuration(q, limit_scale)

    def configuration(self, angles: Dict[str, float]) -> np.ndarray:
        """A joint vector of the jointed human (its joint order) from joint names; others 0."""
        q = np.zeros(self.ref.njnt)
        for name, value in angles.items():
            q[self.ref_index[name]] = value
        return q

    def apply_configuration(self, q: np.ndarray, limit_scale: float, root_pos=None, root_quat=None) -> np.ndarray:
        """Write the welded bodies' poses for the joint vector ``q`` (all joints of the jointed human,
        in its joint order, used as given) and scale the live joints' ranges; with ``root_pos`` /
        ``root_quat`` (world frame, MuJoCo ``wxyz``) also move the chest, which needs a chest without a
        joint (card #69: the human settled on the bed). Returns the live joints' angles from ``q``."""
        if root_pos is not None or root_quat is not None:
            if self.model.body_jntnum[self.root_id] != 0 or self.model.body_parentid[self.root_id] != 0:
                raise ValueError('the chest can be placed only when it is welded to the world')
            if root_pos is not None:
                self.model.body_pos[self.root_id] = root_pos
            if root_quat is not None:
                self.model.body_quat[self.root_id] = np.asarray(root_quat, dtype=np.float64) / np.linalg.norm(root_quat)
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
