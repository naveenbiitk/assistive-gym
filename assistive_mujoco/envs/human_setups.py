"""Standing, seated and lying set-ups of the human (card #69), as upstream builds them.

* **Seated** (Feeding, Drinking, ScratchItch, Dressing): ``Furniture.init('wheelchair')`` puts the
  wheelchair at (0, 0, 0.06); ``Human.init`` puts the chest at (0, 0.03, 0.89 male / 0.86 female),
  upright, with a fixed base; ``setup_joints`` sets the task's seated angles (clipped to the
  limits). The tasks give the human zero gravity (``human.set_gravity(0, 0, 0)``): ``gravcomp`` 1.
* **Lying** (BedBathing, ArmManipulation): ``Furniture.init('bed')`` at (-0.1, 0, 0), friction 5
  (Bullet multiplies it with the human's 0.5: 2.5 for the pair; MuJoCo takes the larger value, so
  the bed geoms get 2.5 and the human keeps 0.25). The human is not fixed: every joint is free and
  unactuated, the chest starts at (-0.15, 0.2, 0.95) rotated by (-pi/2, 0, 0), every joint is set to
  ``uniform(-0.1, 0.1)`` (clipped to its limits), and 100 steps of 0.02 s at gravity -1 let it settle
  onto the bed. Then everything but the live joints is static, and the human's gravity is -1 in the
  episode (``human.set_gravity(0, 0, -1)``): ``gravcomp = 1 - 1/9.81`` on the human.
  :class:`BedSettler` runs the settle on its own model (the jointed human with a free base on the
  bed); the scene model writes the settled pose into its welded bodies (``SeatedPoser``'s
  ``apply_configuration``).
* **Standing** (upstream ``HumanTesting``): no furniture; the human at its zero pose (joints clipped
  to their limits) with the lowest point of its shapes on the floor and a fixed base; upstream sets
  the world's gravity to 0 there, the port keeps -9.81 with ``gravcomp`` 1 on the human, which is
  the same for the human and keeps one gravity convention in the port.
"""
import copy
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import mujoco

from ..core import contact, scene
from ..core.sim import Simulator
from ..core.transforms import quat_from_euler
from . import human_creation as human_mod
from .agents.furniture import BED_FRICTION, BED_POS, Bed, Wheelchair  # BED_*: also read as human_setups.BED_*
from .agents.human import ALL_JOINT_INDICES, JOINT_GROUP_INDICES, joint_names_by_index
from .human_creation import BodySize, params_for
from .human_params import SITTING_POSE

SETUPS = ('standing', 'seated', 'lying')
LYING_START_POS = (-0.15, 0.2, 0.95)     # bed_bathing.py:121
LYING_START_EULER = (-np.pi / 2.0, 0.0, 0.0)
SETTLE_GRAVITY = -1.0                    # bed_bathing.py:123
SETTLE_STEPS = 100                       # bed_bathing.py:130, at the 0.02 s step
SETTLE_NOISE = 0.1                       # bed_bathing.py:127, uniform(-0.1, 0.1) on every motor joint
HUMAN_GRAVITY = {'standing': 0.0, 'seated': 0.0, 'lying': -1.0}   # per-body gravity upstream gives the human
# Upstream's settle starts with parts of the body inside each other (e.g. the forearm in the hips). Bullet moves
# them apart positionally, which adds no speed; MuJoCo's contacts push them apart with a velocity that threw
# the arm off (up to 2 rad from upstream's settled pose, card #123). So in the settle the body's own contacts
# are soft, with this solref (time constant 0.1 s, critically damped). Pairs with the bed keep the bed's settings
# (``Bed.set_friction`` gives it priority). Chosen on seeds 0-9, checked on seeds 100-131 (tools/check_card71_settle.py).
SETTLE_SELF_SOLREF = (0.1, 1.0)


def human_gravcomp(setup: str, world_gravity: float = -9.81) -> float:
    """``gravcomp`` that leaves the human the gravity upstream gives it in this set-up."""
    return 1.0 - HUMAN_GRAVITY[setup] / world_gravity


def default_pose(setup: str) -> Dict[str, float]:
    """The set-up's start angles before clipping: ScratchItch's seated pose; zero otherwise."""
    return dict(SITTING_POSE) if setup == 'seated' else {}


def build_scene(setup: str, gender: str, live_joints: Sequence[str], size: Optional[BodySize] = None,
                pose: Optional[Dict[str, float]] = None, timestep: float = 0.02, gravity: float = -9.81,
                name: Optional[str] = None) -> mujoco.MjModel:
    """Compiled scene: floor, the set-up's furniture, the human (``live_joints`` live with a servo
    each, the rest welded at ``pose``; the scene re-poses them per reset) and the port's contact
    settings (card #81)."""
    if setup not in SETUPS:
        raise ValueError('setup must be one of %s, got %r' % (SETUPS, setup))
    pose = default_pose(setup) if pose is None else pose
    spec = scene.new_world(timestep, (0, 0, gravity), name=name or 'human_%s_%s' % (setup, gender))
    scene.add_floor(spec)
    spec.worldbody.add_light(pos=[0, -1, 3], dir=[0, 0.3, -1], diffuse=[0.8, 0.8, 0.8])
    if setup == 'seated':
        Wheelchair.add_to_scene(spec)
    elif setup == 'lying':
        Bed.add_to_scene(spec)
    human_mod.add_human(spec, gender, live_joints, pose=pose, size=size, gravcomp=human_gravcomp(setup, gravity))
    model = spec.compile()
    contact.apply(model)
    if setup == 'lying':
        Bed.set_friction(model)
    return model


def build_passive_scene(setup: str, gender: str, size: Optional[BodySize] = None, timestep: float = 0.02,
                        gravity: float = -9.81) -> mujoco.MjModel:
    """A check beyond upstream (card #69): the set-up with the human's joints live and unactuated and
    no gravity compensation, so the body feels real gravity. Lying: every joint live and a free chest
    on the bed (the settle model at full gravity). Seated: the chest fixed in the wheelchair
    (upstream's fixed base) and the arms, neck and head live; waist and legs stay welded, because
    upstream's seated pose puts the hips about 2 cm into the seat and the feet into the footrest
    (harmless while they are welded, as in every upstream task, but a live leg would be pushed out
    hard). Used to show the set-ups come to rest under real gravity."""
    names = joint_names_by_index()
    if setup == 'seated':
        all_joints = [names[i] for g in ('right_arm', 'left_arm', 'head') for i in JOINT_GROUP_INDICES[g]]
    else:
        all_joints = [names[i] for i in ALL_JOINT_INDICES]
    spec = scene.new_world(timestep, (0, 0, gravity), name='human_passive_%s_%s' % (setup, gender))
    scene.add_floor(spec)
    if setup == 'seated':
        Wheelchair.add_to_scene(spec)
    elif setup == 'lying':
        Bed.add_to_scene(spec)
    else:
        raise ValueError('passive scenes exist for seated and lying, got %r' % (setup,))
    human_mod.add_human(spec, gender, all_joints, pose=default_pose(setup) if setup == 'seated' else {}, size=size,
                        gravcomp=0.0, servos=False, free_base=(setup == 'lying'))
    model = spec.compile()
    contact.apply(model)
    if setup == 'lying':
        Bed.set_friction(model)
    return model


def standing_root_height(poser: 'human_mod.SeatedPoser', q: np.ndarray) -> float:
    """Upstream ``HumanTesting``: chest height that puts the lowest point of the human on the floor
    (``Agent.get_heights``: base height minus the lowest AABB point, with the human at ``q``). Uses
    the exact extent of the capsules and spheres and the head mesh's vertices."""
    ref, d = poser.ref, poser.ref_data
    d.qpos[ref.jnt_qposadr] = q
    mujoco.mj_kinematics(ref, d)
    lowest = np.inf
    for g in range(ref.ngeom):
        if ref.geom_contype[g] == 0 and ref.geom_conaffinity[g] == 0:
            continue
        t = ref.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_SPHERE:
            z = d.geom_xpos[g, 2] - ref.geom_size[g, 0]
        elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            axis_z = d.geom_xmat[g].reshape(3, 3)[2, 2]
            z = d.geom_xpos[g, 2] - abs(axis_z) * ref.geom_size[g, 1] - ref.geom_size[g, 0]
        elif t == mujoco.mjtGeom.mjGEOM_MESH:
            mid = ref.geom_dataid[g]
            start, n = ref.mesh_vertadr[mid], ref.mesh_vertnum[mid]
            verts = ref.mesh_vert[start:start + n]
            z = (d.geom_xpos[g] + verts @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min()
        else:
            raise ValueError('unexpected geom type %d' % t)
        lowest = min(lowest, z)
    root = poser.ref.body('chest').id
    return float(d.xpos[root, 2] - lowest)


@dataclass
class SettledPose:
    root_pos: np.ndarray        # chest position (world)
    root_quat: np.ndarray       # chest orientation (MuJoCo wxyz)
    q: np.ndarray               # every joint of the jointed human (its joint order), clipped to the limits
    q_before_clip: np.ndarray
    max_joint_speed: float      # rad/s, at the end of the settle
    root_speed: float           # m/s, at the end of the settle


def draw_settle_noise(rng) -> np.ndarray:
    """``bed_bathing.py:127``: ``uniform(-0.1, 0.1)`` for each of the 41 motor joints (upstream
    indices 0-41 without 24), one draw of 41 values."""
    return rng.uniform(-SETTLE_NOISE, SETTLE_NOISE, size=len(ALL_JOINT_INDICES))


class BedSettler:
    """Upstream's settle on the bed (``BedBathingEnv.reset`` lines 118-131) for one gender and size:
    the jointed human with a free chest and passive joints, dropped onto the bed at gravity -1."""

    _models: Dict[tuple, mujoco.MjModel] = {}

    def __init__(self, gender: str, size: Optional[BodySize] = None, timestep: float = 0.02):
        self.gender = gender
        self.size = size if size is not None else BodySize()
        key = (gender, self.size.key(gender), timestep)
        if key not in BedSettler._models:
            BedSettler._models[key] = self.build_model(gender, self.size, timestep)
        self.model = copy.deepcopy(BedSettler._models[key])
        self.sim = Simulator(self.model, timestep, (0.0, 0.0, SETTLE_GRAVITY), 1)
        m = self.model
        params = params_for(gender, self.size)
        self.joint_defs = {j.name: j for b in params.bodies for j in b.joints}
        names = joint_names_by_index()
        self.noise_joints = [names[i] for i in ALL_JOINT_INDICES]
        self.hinge_ids = np.array([j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE])
        self.hinge_names = [m.joint(j).name[len(human_mod.PREFIX):] for j in self.hinge_ids]
        self.range0 = m.jnt_range[self.hinge_ids].copy()
        self.scaled = np.array([self.joint_defs[n].scaled_by_limit_scale for n in self.hinge_names])
        self.free_qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, human_mod.PREFIX + 'base')]
        self.root_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, human_mod.PREFIX + 'chest')

    @staticmethod
    def build_model(gender: str, size: BodySize, timestep: float) -> mujoco.MjModel:
        """The jointed human with a free chest and passive joints on the bed (gravity -1 is applied by
        the settler's simulator), the body's own contacts soft (``SETTLE_SELF_SOLREF``)."""
        model = build_passive_scene('lying', gender, size, timestep, SETTLE_GRAVITY)
        Bed.set_friction(model, rolling=True)
        for g in contact.contact_geoms(model):
            if model.geom(g).name.startswith(human_mod.PREFIX):
                model.geom_solref[g] = SETTLE_SELF_SOLREF
        return model

    def settle(self, noise: np.ndarray, limit_scale: float = 1.0, steps: int = SETTLE_STEPS,
               record=None, root_pos=LYING_START_POS) -> SettledPose:
        """Run the settle. ``noise`` are the 41 values of :func:`draw_settle_noise` (upstream joint
        order); each joint starts at its value clipped to the (``limit_scale``-scaled) limits.
        ``root_pos``: where the chest is let go (ArmManipulation's x is 10 cm further from the middle).
        ``record`` (optional) is called after every step with the simulator."""
        m, d = self.model, self.sim.data
        self.sim.reset()
        scale = np.where(self.scaled, limit_scale, 1.0)
        rng = self.range0 * scale[:, None]
        m.jnt_range[self.hinge_ids] = rng
        start = dict(zip(self.noise_joints, np.asarray(noise, dtype=np.float64)))
        q0 = np.array([start[n] for n in self.hinge_names])
        d.qpos[m.jnt_qposadr[self.hinge_ids]] = np.clip(q0, rng[:, 0], rng[:, 1])
        d.qpos[self.free_qadr:self.free_qadr + 3] = root_pos
        d.qpos[self.free_qadr + 3:self.free_qadr + 7] = quat_from_euler(LYING_START_EULER)
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        for _ in range(steps):
            self.sim.step()
            if record is not None:
                record(self.sim)
        q = d.qpos[m.jnt_qposadr[self.hinge_ids]].copy()
        q_clip = np.clip(q, rng[:, 0], rng[:, 1])   # setup_joints' enforce_joint_limits
        dofs = m.jnt_dofadr[self.hinge_ids]
        free_dof = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, human_mod.PREFIX + 'base')]
        return SettledPose(root_pos=d.xpos[self.root_body].copy(), root_quat=d.xquat[self.root_body].copy(),
                           q=q_clip, q_before_clip=q, max_joint_speed=float(np.abs(d.qvel[dofs]).max()),
                           root_speed=float(np.linalg.norm(d.qvel[free_dof:free_dof + 3])))

    def ordered(self, settled_q: np.ndarray, ref_model: mujoco.MjModel) -> np.ndarray:
        """The settled joint vector in another jointed human's joint order (by name)."""
        by_name = dict(zip(self.hinge_names, settled_q))
        return np.array([by_name[ref_model.joint(i).name] for i in range(ref_model.njnt)])

    def close(self):
        self.sim.close()
        self.model = None
