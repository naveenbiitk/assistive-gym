"""The base robot (upstream ``envs/agents/robot.py``): arm joints, action mapping, scene set-up,
base placement and start-pose search. Each robot module holds that robot's data (card #68).

Upstream ``agents/robot.py`` (``fb799c3``) is the specification; ScratchItch uses each robot's
**left** arm (``scratch_itch_envs.py``: ``robot_arm = 'left'``; the single-arm robots have the
same indices for both). The PR2 and the Baxter also have their right arm (``arm='right'``, upstream's
``controllable_joints='right'``): :attr:`Robot.right_arm` swaps in upstream's right-arm joints,
gripper, tool and end-effector links, and the left arm is then frozen at upstream's reset pose (card #68
review, finding 1). What the port takes from upstream, per robot module:

* the controlled joints (``left_arm_joint_indices``, plus the wheels for the mobile Stretch), in
  upstream's order, one action each, and the joints the servos drive (the Stretch duplicates its
  arm action onto 4 telescoping joints, ``action_duplication``);
* servo gains and force limits (``Robot.motor_gains`` 0.05 and ``motor_forces`` 1.0, or the
  Stretch's own lists), emulated as for the Jaco (``AssistiveMujocoEnv.set_servo_gains``);
* the end-effector, tool and gripper links, the gripper opening per task, the tool offsets, the
  base offsets and end-effector orientations of the initial-pose search;
* ``reset_joints``: every joint upstream does not control starts at 0, clipped to its limits,
  except the other arm of the PR2 and Baxter, which upstream poses; the open gripper. The port
  freezes these joints at that pose (welded bodies), as it does the Jaco's fingers;
* zero per-body gravity on every robot that is not mobile (``robot.set_gravity(0, 0, 0)`` at the
  end of ``ScratchItchEnv.reset``): ``gravcomp = 1`` on every robot body. The mobile Stretch keeps
  gravity, as upstream;
* self-collision: upstream loads the Jaco, the Sawyer and the Panda with ``URDF_USE_SELF_COLLISION``
  (and filters the Sawyer's pairs), the others without it. The Jaco's own scene code leaves MuJoCo's
  self-contacts on; its ``self_collision`` flag, which makes a self-penetrating start pose unusable, is
  set only by the bed tasks (card #71), where its base is searched.

Start pose (upstream ``env.init_robot_pose``), by :attr:`Robot.placement`:

* ``wheelchair``: the base is fixed to the wheelchair and the arm is sent to the start pose by IK
  with random restarts (:meth:`Robot.ik_random_restarts`);
* ``toc``: upstream's task-oriented base search (:meth:`Robot.position_robot_toc`, JLWKI), then the
  clearance test (:meth:`Robot.toc_initial_pose`);
* ``mobile``: a random base and lift (:meth:`Robot.mobile_initial_pose`).

The tests of an accepted pose (how far the person and the furniture are) belong to the env, which
passes them in as ``clearance_fn``.

Base pose: PyBullet places a robot by its base link's centre-of-mass frame
(``resetBasePositionAndOrientation``), which the asset marks with the site ``base_frame``; the
observation frame (``convert_to_realworld``) is that frame too. :meth:`Robot.root_pose`
turns a ``base_frame`` pose into the pose of the root body.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import mujoco

from ...core.scene import attach_asset, freeze_joints, load_asset_spec
from ...core.sim import geoms_of_bodies, subtree_body_ids
from ...core.transforms import invert_transform, multiply_transforms, quat_from_euler, to_frame
from .agent import Agent
from .furniture import WHEELCHAIR_POS

PLACEMENTS = ('wheelchair', 'toc', 'mobile')
# upstream Robot.position_robot_toc as init_robot_pose calls it (card #68)
TOC_BASE_ORIGIN = np.array([-0.85, -0.4, 0.0])
TOC_ATTEMPTS = 50                      # attempts=50
TOC_EXTRA_ATTEMPTS = 50                # upstream loops until a base pose is valid; the port stops here
TOC_RANDOM_POSITION = 0.5              # m, right_side=True: x in [-0.5, 0], y in [-0.5, 0.5]
TOC_RANDOM_ROTATION = 30.0             # degrees of yaw
TOC_IK_THRESHOLD = 0.03                # ik_random_restarts(success_threshold=0.03)
TOC_IK_ITERATIONS = 100                # max_ik_iterations=100, max_ik_random_restarts=1
# Joint-limited weighting of JLWKI (Robot.joint_limited_weighting)
JLW_PHI, JLW_LAMBDA, JLW_MIN = 0.5, 0.05, 0.001
UNLIMITED = 1e10                       # Agent.update_joint_limits: continuous joints get +-1e10


class InitialPoseError(RuntimeError):
    """reset() found no initial arm pose that keeps the clearance from the person. The env is
    then half reset (no target, no servo targets): call reset() again before step()."""


def joint_limited_weighting(q, lower, upper) -> np.ndarray:
    """Upstream ``Robot.joint_limited_weighting``: the diagonal weights of JLWKI."""
    q, lower, upper = (np.asarray(x, dtype=np.float64) for x in (q, lower, upper))
    qr = 0.5 * (upper - lower)
    w = 1.0 - np.power(JLW_PHI, (qr - np.abs(qr - q + lower)) / (JLW_LAMBDA * qr) + 1)
    return np.maximum(w, JLW_MIN)


def jlwki(jac: np.ndarray, weights: np.ndarray, order: int = 6) -> float:
    """Upstream's joint-limited-weighted kinematic isotropy: ``det(J W J^T)^(1/a) / (tr(J W J^T) / a)``
    with ``a = 6`` (a 6 x n Jacobian)."""
    a = jac @ np.diag(weights) @ jac.T
    det = max(np.linalg.det(a), 0.0)
    return float(np.power(det, 1.0 / order) / (np.trace(a) / order))


@dataclass
class Hand:
    """What one arm of a two-armed robot has (the :data:`Robot.ARM_FIELDS`)."""
    arm_joints: List[str]
    gripper_joints: List[str]
    gripper_bodies: List[str]
    tool_body: str
    end_effector_body: str
    tool_mount_site: Optional[str]
    end_effector_site: str


@dataclass
class Robot(Agent):
    # set by each robot module (values from upstream's agents/<robot>.py, left arm)
    name: str = ''
    # upstream's controllable_joints: 'left', 'right' or 'both' (ArmManipulation; the right arm's joints
    # first, :attr:`hands` right then left; a robot with one arm has one hand whatever this says)
    arm: str = 'left'
    # the right arm of a two-armed robot: the fields below that change with the arm (arm_joints,
    # gripper_joints, gripper_bodies, tool_body, end_effector_body and the two sites); None for a
    # robot with one arm, which upstream gives the same indices for both arms
    right_arm: Optional[Dict[str, object]] = None
    asset: str = ''
    base_body: str = ''
    tool_body: str = ''                 # upstream left_tool_joint's child link (holds site tool_mount)
    end_effector_body: str = ''         # upstream left_end_effector's child link
    arm_joints: List[str] = field(default_factory=list)       # one per action, upstream's order
    gripper_joints: List[str] = field(default_factory=list)   # left_gripper_indices
    gripper_pos: Dict[str, List[float]] = field(default_factory=dict)
    gripper_bodies: List[str] = field(default_factory=list)   # left_gripper_collision_indices' links
    reset_pose: Dict[str, float] = field(default_factory=dict)  # reset_joints values that are not 0
    tool_pos_offset: Dict[str, List[float]] = field(default_factory=dict)
    tool_orient_offset: Dict[str, List[float]] = field(default_factory=dict)
    toc_base_pos_offset: Dict[str, List[float]] = field(default_factory=dict)
    toc_ee_orient_rpy: Dict[str, list] = field(default_factory=dict)
    placement: str = 'toc'              # 'wheelchair' (IK from a fixed mount), 'toc' (base search), 'mobile'
    wheelchair_mounted: bool = False
    mobile: bool = False
    # bodies allowed closer than the clearance at reset when nothing else works (the Jaco's rule)
    mount_bodies: List[str] = field(default_factory=list)
    # control
    wheel_joints: List[str] = field(default_factory=list)    # actions that are wheels (not observed)
    action_multiplier: Union[float, List[float]] = 1.0
    action_duplication: Optional[List[int]] = None            # targets per action (the Stretch's arm: 4)
    servo_joint_names: Optional[List[str]] = None             # joints the servos drive; default arm_joints
    pybullet_position_gain: Union[float, List[float]] = 0.05  # Robot.motor_gains (per servo joint)
    motor_force_limit: Union[float, List[float]] = 1.0        # Robot.motor_forces (N m or N, per servo joint)
    pybullet_timestep: float = 0.02
    joint_armature: float = 0.0
    gravcomp: bool = True               # upstream robot.set_gravity(0, 0, 0) unless mobile
    self_collision: bool = False        # URDF_USE_SELF_COLLISION
    self_collision_filter: List[Tuple[Sequence[str], Sequence[str]]] = field(default_factory=list)
    prefix: str = 'robot/'
    base_frame_site: str = 'base_frame'
    tool_mount_site: str = 'tool_mount'
    end_effector_site: str = 'end_effector'

    ARM_FIELDS = ('arm_joints', 'gripper_joints', 'gripper_bodies', 'tool_body', 'end_effector_body',
                  'tool_mount_site', 'end_effector_site')

    def __post_init__(self):
        if self.arm not in ('left', 'right', 'both'):
            raise ValueError("%s: arm must be 'left', 'right' or 'both', not %r" % (self.name, self.arm))
        if self.right_arm is not None:
            unknown = set(self.right_arm) - set(self.ARM_FIELDS)
            if unknown:
                raise ValueError('%s: right_arm sets fields that do not depend on the arm: %s' % (self.name, sorted(unknown)))
        if self.arm == 'right' and self.right_arm is not None:
            for key, value in self.right_arm.items():
                setattr(self, key, list(value) if isinstance(value, list) else value)
        self.hands = [self._hand({})]
        if self.arm == 'both' and self.right_arm is not None:
            # upstream's controllable_joint_indices = right arm + left arm (agents/robot.py, 'wheel_both' etc.)
            self.hands = [self._hand(self.right_arm), self._hand({})]
            for key in ('arm_joints', 'gripper_joints', 'gripper_bodies'):
                setattr(self, key, [name for hand in self.hands for name in getattr(hand, key)])
            self.gripper_pos = {task: list(v) * 2 for task, v in self.gripper_pos.items()}

    def _hand(self, changes: Dict[str, object]) -> Hand:
        values = {key: changes.get(key, getattr(self, key)) for key in self.ARM_FIELDS}
        return Hand(**{k: list(v) if isinstance(v, list) else v for k, v in values.items()})

    # ------------------------------------------------------------------ names and settings
    @property
    def servo_joints(self) -> List[str]:
        return list(self.servo_joint_names or self.arm_joints)

    @property
    def obs_joints(self) -> List[str]:
        """Upstream's observed joint angles: the controlled joints without the wheels."""
        return [j for j in self.arm_joints if j not in self.wheel_joints]

    def _per_servo(self, value) -> np.ndarray:
        return np.broadcast_to(np.asarray(value, dtype=np.float64), (len(self.servo_joints),)).copy()

    @property
    def servo_rate(self) -> np.ndarray:
        """Bullet's velocity gain per servo, positionGain / time step (s^-1)."""
        return self._per_servo(self.pybullet_position_gain) / self.pybullet_timestep

    @property
    def servo_force_limit(self) -> np.ndarray:
        return self._per_servo(self.motor_force_limit)

    @property
    def action_scale(self) -> np.ndarray:
        """Robot.action_multiplier per action (env.take_step multiplies it into the 0.05 scale)."""
        return np.broadcast_to(np.asarray(self.action_multiplier, dtype=np.float64), (len(self.arm_joints),)).copy()

    @property
    def duplication(self) -> np.ndarray:
        dup = np.ones(len(self.arm_joints), dtype=int) if self.action_duplication is None else np.asarray(self.action_duplication)
        if dup.sum() != len(self.servo_joints):
            raise ValueError('%s: %d actions duplicated %s give %d targets, but there are %d servo joints'
                             % (self.name, len(self.arm_joints), list(dup), dup.sum(), len(self.servo_joints)))
        return dup

    @property
    def duplicates_actions(self) -> bool:
        """Whether an action drives more than one servo (the Stretch's arm drives 4): the tasks that give the robot's servos
        the task's own gain keep the robot's own gains when it does (upstream's ``take_step`` passes them). The Jaco says no
        whatever ``action_duplication`` holds, as :attr:`duplication` does (card #118, Codex round 5)."""
        return self.action_duplication is not None

    # ------------------------------------------------------------------ base frame
    def base_frame_offset(self) -> Tuple[np.ndarray, np.ndarray]:
        """Pose of the ``base_frame`` site in the root body (read from the generated asset); identity
        for a robot without that site (the Jaco's root body frame is PyBullet's base frame)."""
        if self.base_frame_site is None:
            return np.zeros(3), np.array([1.0, 0, 0, 0])
        spec = load_asset_spec(self.asset)
        site = spec.site(self.base_frame_site)
        if site.parent.name != self.base_body:
            raise ValueError('%s: site %s is not on the root body' % (self.name, self.base_frame_site))
        return np.array(site.pos, dtype=np.float64), np.array(site.quat, dtype=np.float64)

    def root_pose(self, base_pos, base_quat, offset=None) -> Tuple[np.ndarray, np.ndarray]:
        """Root-body pose that puts the ``base_frame`` site at (base_pos, base_quat) (w, x, y, z)."""
        off_pos, off_quat = self.base_frame_offset() if offset is None else offset
        inv_pos, inv_quat = invert_transform(off_pos, off_quat)
        return multiply_transforms(base_pos, base_quat, inv_pos, inv_quat)

    # ------------------------------------------------------------------ scene
    def frozen_pose(self, model: mujoco.MjModel, task: str) -> Dict[str, float]:
        """Angles of every robot joint that no servo drives: upstream's ``reset_joints`` (0, or the
        robot's own pose), the gripper opening of ``task``, clipped to the joint limits as
        upstream's ``set_joint_angles`` does."""
        servo = set(self.servo_joints)
        values = dict(self.reset_pose)
        values.update(zip(self.gripper_joints, self.gripper_pos[task]))
        out = {}
        for j in range(model.njnt):
            name = model.joint(j).name
            if not name.startswith(self.prefix) or model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                continue
            local = name[len(self.prefix):]
            if local in servo:
                continue
            v = values.get(local, 0.0)
            if model.jnt_limited[j]:
                v = float(np.clip(v, model.jnt_range[j, 0], model.jnt_range[j, 1]))
            out[name] = v
        return out

    def add_to_scene(self, spec: mujoco.MjSpec, task: str, base_pos, base_quat):
        """Attach the robot with its ``base_frame`` at (base_pos, base_quat), freeze the joints no
        servo drives, add the servos (gains set per reset by the task), gravity compensation,
        upstream's self-collision rule and, for a mobile robot, a free joint."""
        if self.placement not in PLACEMENTS:
            raise ValueError('placement must be one of %s' % (PLACEMENTS,))
        root_pos, root_quat = self.root_pose(base_pos, base_quat)
        attach_asset(spec, self.asset, self.prefix, root_pos, root_quat)
        probe = spec.compile()
        frozen = self.frozen_pose(probe, task)
        freeze_joints(spec, frozen, list(frozen))
        root = spec.body(self.n(self.base_body))
        if self.mobile:
            root.add_freejoint(name=self.n('base_free'))
        bodies = [root]
        stack = [root]
        while stack:
            b = stack.pop()
            stack.extend(b.bodies)
            bodies.extend(b.bodies)
        for b in bodies:
            b.gravcomp = 1.0 if self.gravcomp else 0.0
        if not self.self_collision:
            # no contact between two robot geoms, contacts with everything else as before:
            # contype 2 & conaffinity 1 is 0, while another geom's contype 1 & conaffinity 1 is 1
            for b in bodies:
                for g in b.geoms:
                    if g.contype or g.conaffinity:
                        g.contype, g.conaffinity = 2, 1
        pairs = sorted({tuple(sorted((a, b))) for group_a, group_b in self.self_collision_filter
                        for a in group_a for b in group_b if a != b})
        for a, b in pairs:
            spec.add_exclude(bodyname1=self.n(a), bodyname2=self.n(b))
        for jname in self.servo_joints:
            joint = spec.joint(self.n(jname))
            joint.armature = self.joint_armature
            act = spec.add_actuator(name=self.n('servo_' + jname), target=self.n(jname), trntype=mujoco.mjtTrn.mjTRN_JOINT)
            act.set_to_position(kp=1.0, kv=1.0)  # set per reset: AssistiveMujocoEnv.set_servo_gains
            jid = mujoco.mj_name2id(probe, mujoco.mjtObj.mjOBJ_JOINT, self.n(jname))
            if probe.jnt_limited[jid]:
                act.ctrlrange = list(probe.jnt_range[jid])
                act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
            else:   # continuous joints (PR2 rolls, Stretch wheels): upstream's limits are +-1e10
                act.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
            act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            act.forcerange = [-1.0, 1.0]   # set per reset (set_servo_gains)

    def tool_pose_in_body(self, task: str, hand: Optional[Hand] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Pose of the tool's base in the tool link's body frame: the ``tool_mount`` site (the
        link's centre-of-mass frame, PyBullet's constraint parent frame) times the task's offsets.
        A robot without that site (the Jaco's link 8 frame is that frame): the offsets themselves."""
        mount = (self if hand is None else hand).tool_mount_site
        if mount is None:
            return self.tool_pos_offset[task], quat_from_euler(self.tool_orient_offset[task])
        spec = load_asset_spec(self.asset)
        site = spec.site(mount)
        return multiply_transforms(np.array(site.pos), np.array(site.quat), self.tool_pos_offset[task],
                                   quat_from_euler(self.tool_orient_offset[task]))

    def finalize(self, model: mujoco.MjModel):
        """Model changes after compiling the scene (mass overrides of the Stretch). Default: none."""

    def initial_base_pose(self, task: str):
        """The robot's base pose (PyBullet's base frame: the base link's centre of mass) in the
        compiled model. Wheelchair-mounted robots keep it: the reset puts the base at the
        wheelchair position + toc_base_pos_offset, yaw -pi/2. The others are placed at every reset
        (:meth:`toc_initial_pose`, :meth:`mobile_initial_pose`); this is only where they start."""
        offset = np.array(self.toc_base_pos_offset[task], dtype=np.float64)
        if self.placement == 'wheelchair':
            return np.array(WHEELCHAIR_POS) + offset, quat_from_euler([0, 0, -np.pi / 2.0])
        if self.placement == 'mobile':
            return offset, quat_from_euler(self.toc_ee_orient_rpy[task])
        return TOC_BASE_ORIGIN + offset, quat_from_euler([0, 0, 0])

    def contact_settings(self, model: mujoco.MjModel):
        """Contact settings of a mobile robot, applied to a compiled scene after ``core.contact``.

        The Stretch's base slides on its caster (upstream friction 0 on the base link) and its
        wheels have Bullet's default 0.5, which Bullet multiplies with the floor's friction. MuJoCo
        takes the larger of a pair's two values unless one geom has a higher priority, so the base
        and wheel geoms get priority 1 and their own friction: 0 on the base, 0.5 x the floor's
        draw on the wheels (set per reset, :meth:`set_floor_friction`). Their contacts with the
        person or the wheelchair (none expected) then use these values too, as Bullet's products
        would give 0 for the base.

        The base's frictionless contact is ``condim=1`` (normal force only; the priority makes
        the pair use it), not friction 0 in a 3-D cone: with the scene's pyramidal cone a
        zero-friction pyramid has four identical edges, and the solver then fed energy into
        the free wheels and the base yaw: in 200 zero-action steps the robot tipped over on all
        6 seeds tried, drifting up to 11.6 m, one seed unstable; with ``condim=1`` the base
        moves under 7 mm and tilts under 0.3 degrees (card #68, ``tools/robot_checks.py
        --only stretch_contact``)."""
        if not self.mobile:
            return
        for bname in self.base_friction_bodies + self.wheel_bodies:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.n(bname))
            for g in geoms_of_bodies(model, [bid]):
                model.geom_priority[g] = 1
                if bname in self.base_friction_bodies:
                    model.geom_friction[g] = 0.0
                    model.geom_condim[g] = 1

    # ------------------------------------------------------------------ ids in a compiled scene
    def bind(self, sim, *tools):
        """Look up the robot's joints, servos, sites and geoms in ``sim``'s model. ``tools`` (bound
        already; Dressing has none) are welded to the arms; their bodies do not count as the robot's."""
        super().bind(sim)
        m = sim.model
        J, B, S = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_SITE
        self.joint_ids = [self.name2id(J, j) for j in self.arm_joints]   # one per action
        # one servo per driven joint (the Stretch: 5 actions, 8 servos)
        self.actuators = np.array([self.name2id(mujoco.mjtObj.mjOBJ_ACTUATOR, 'servo_' + j) for j in self.servo_joints])
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.joint_ids])
        self.dofadr = np.array([m.jnt_dofadr[j] for j in self.joint_ids])
        # continuous joints (PR2 rolls, Stretch wheels) have no limits: upstream's +-1e10 / +-inf
        self.lower = np.array([m.jnt_range[j][0] if m.jnt_limited[j] else -np.inf for j in self.joint_ids])
        self.upper = np.array([m.jnt_range[j][1] if m.jnt_limited[j] else np.inf for j in self.joint_ids])
        self.obs_qadr = np.array([m.jnt_qposadr[self.name2id(J, j)] for j in self.obs_joints])
        self.base_id = self.name2id(B, self.base_body)
        self.base_site = None if self.base_frame_site is None else self.name2id(S, self.base_frame_site)
        # the base_frame site in the root body (PyBullet's base frame; identity for the Jaco)
        if self.base_site is None:
            self.base_offset = (np.zeros(3), np.array([1.0, 0, 0, 0]))
        else:
            self.base_offset = (m.site_pos[self.base_site].copy(), m.site_quat[self.base_site].copy())
        self.base_free_qadr = None
        if self.mobile:
            self.base_free_qadr = m.jnt_qposadr[self.name2id(J, 'base_free')]
            self.lift_qadr = m.jnt_qposadr[self.name2id(J, self.lift_joint)]
            self.wheel_geoms = geoms_of_bodies(m, [self.name2id(B, b) for b in self.wheel_bodies])
        self.ee_sites = [self.name2id(S, hand.end_effector_site) for hand in self.hands]
        self.ee_site = self.name2id(S, self.end_effector_site)
        tool_bodies = {b for t in tools for b in t.bodies}
        robot_bodies = [b for b in subtree_body_ids(m, self.base_id) if b not in tool_bodies]
        self.geoms = geoms_of_bodies(m, robot_bodies)
        self.geom_set = set(self.geoms)
        mount = {self.name2id(B, b) for b in self.mount_bodies}
        self.mount_geoms = [g for g in self.geoms if m.geom_bodyid[g] in mount]
        self.moving_geoms = [g for g in self.geoms if m.geom_bodyid[g] not in mount]
        if self.placement == 'toc':
            self.ee_dofs = np.array([m.jnt_dofadr[j] for j in self.joint_ids])
            self.jlw_lower = np.where(np.isfinite(self.lower), self.lower, -UNLIMITED)
            self.jlw_upper = np.where(np.isfinite(self.upper), self.upper, UNLIMITED)

    # ------------------------------------------------------------------ state
    def set_floor_friction(self, floor_friction: float):
        if self.mobile:   # Bullet: wheel 0.5 x floor (see contact_settings)
            self.sim.model.geom_friction[self.wheel_geoms, 0] = self.wheel_friction * floor_friction

    def base_pose(self):
        """PyBullet's robot base pose (the base link's centre-of-mass frame; ``base_frame`` site),
        (w, x, y, z). The observation frame of ``convert_to_realworld``."""
        if self.base_site is None:
            return self.sim.body_pose(self.base_id)
        return self.sim.site_pose(self.base_site)

    def convert_to_realworld(self, pos, quat=None):
        """Upstream ``Agent.convert_to_realworld``: a world pose in the robot's base frame."""
        base_pos, base_quat = self.base_pose()
        return to_frame(base_pos, base_quat, pos, quat)

    def set_base_pos_orient(self, base_pos, base_quat):
        """``Agent.set_base_pos_orient``: put PyBullet's base frame at (base_pos, base_quat) (w, x,
        y, z). A fixed base moves the root body in the model (it is welded to the world); a mobile
        base sets the free joint, with zero velocity. Updates the kinematics."""
        pos, quat = self.root_pose(base_pos, base_quat, offset=self.base_offset)
        m, d = self.sim.model, self.sim.data
        if self.base_free_qadr is None:
            m.body_pos[self.base_id] = pos
            m.body_quat[self.base_id] = quat
        else:
            d.qpos[self.base_free_qadr:self.base_free_qadr + 3] = pos
            d.qpos[self.base_free_qadr + 3:self.base_free_qadr + 7] = quat
            d.qvel[m.jnt_dofadr[m.body_jntadr[self.base_id]]:][:6] = 0
        mujoco.mj_kinematics(m, d)

    def self_penetration(self) -> bool:
        """Whether two robot geoms that collide under upstream's self-collision rule (Sawyer, Panda:
        ``URDF_USE_SELF_COLLISION`` and their filters) overlap. Upstream does not test this. On the
        Sawyer the TOC search's IK solution put the forearm and wrist 2-16 cm into the pedestal on
        10 of 20 reset seeds; MuJoCo's contacts then pushed the arm out at up to 5.3 rad/s in five
        zero-action steps, and one seed went unstable (card #68, ``tools/robot_checks.py --only
        self_penetration``). The fork rejects such a pose like one touching the person.
        Robots without self-collision (and the Jaco, whose port keeps #67's rule): never. Needs
        the kinematics of the pose; overwrites the contact list (``reset`` recomputes it)."""
        if not self.self_collision:
            return False
        m, d = self.sim.model, self.sim.data
        mujoco.mj_collision(m, d)
        robot = self.geom_set
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist < 0 and int(c.geom1) in robot and int(c.geom2) in robot:
                return True
        return False

    # ------------------------------------------------------------------ start pose
    def ik_random_restarts(self, rng, ik, target_pos, target_quat, clearance_fn, clearance_goal: float,
                           max_restarts: int, success_threshold: float):
        """Upstream's ``ik_random_restarts`` with the fork's clearance (card #85 review, finding 1).

        Every IK restart's solution that ``clearance_fn`` allows is ranked by, in order: no contact
        with the person (upstream counts an IK success only without any contact), target reached,
        the whole robot's clearance from the person up to ``clearance_goal`` (5 cm; with contact:
        the smallest penetration), closeness to the target. The search stops at the first solution
        that reaches the target with the whole robot ``clearance_goal`` away. With upstream's
        seated pose clipped by ``limit_scale`` below 90/128 (the elbow cannot bend to 90
        degrees) the right hand rests next to the Jaco's link 1 and link 2; link 2 turns about
        joint 2, whose axis is horizontal, so many arm poses move it away, but on some seeds
        none that reaches the target keeps it 5 cm away, and on a few the hand is inside link 1
        (which only turns about the vertical joint-1 axis) at every joint-1 angle of a 5 degree
        grid (card #85 run 3 probe). Those resets
        start closer, and ``info['human_clearance']`` reports the whole robot's clearance.

        Returns (reached, q or None, restarts used); the model holds q's kinematics (or the
        entry pose when q is None)."""
        q_entry = self.sim.data.qpos[self.qadr].copy()
        best_key, best_q, best_reached, used = None, None, False, 0
        for used, q, reached, err in ik.solutions(rng, target_pos, target_quat, max_restarts=max_restarts,
                                                  success_threshold=success_threshold):
            clearance = clearance_fn(q)
            if clearance is None:
                continue
            key = (clearance > 0.0, reached, min(clearance, clearance_goal), -err)
            if best_key is None or key > best_key:
                best_key, best_q, best_reached = key, q.copy(), reached
            if reached and clearance >= clearance_goal:
                break
        self.sim.data.qpos[self.qadr] = q_entry if best_q is None else best_q
        mujoco.mj_kinematics(self.sim.model, self.sim.data)
        return best_reached, best_q, used

    def jlwki_of_pose(self, ee_site: Optional[int] = None, arm: slice = slice(None)) -> float:
        """JLWKI of the pose the model holds (the IK solver leaves its kinematics and com positions):
        Jacobian of the end effector (upstream: at the end-effector link's centre of mass, which is
        its frame on every robot here) over the arm joints."""
        jacp, jacr = np.zeros((3, self.sim.model.nv)), np.zeros((3, self.sim.model.nv))
        mujoco.mj_jacSite(self.sim.model, self.sim.data, jacp, jacr, self.ee_site if ee_site is None else ee_site)
        jac = np.vstack([jacp[:, self.ee_dofs[arm]], jacr[:, self.ee_dofs[arm]]])
        q = self.sim.data.qpos[self.qadr[arm]]
        return jlwki(jac, joint_limited_weighting(q, self.jlw_lower[arm], self.jlw_upper[arm]))

    def position_robot_toc(self, rng, task: str, ik, goals, n_start: int = 1, right_side: bool = True):
        """Upstream ``Robot.position_robot_toc`` (``init_robot_pose``'s arguments: attempts 50, one IK
        solve of 100 iterations per goal, success threshold 0.03, right_side, base yaw 0 +- 30
        degrees). Each attempt draws a base pose around the task's offset, solves IK for the start
        goal (the end-effector pose) and then the task's other goals (ScratchItch: the three arm
        joints of the person, position only); a base pose counts only if the start goal is reached,
        and the best has the most goals reached, then the largest summed JLWKI. Upstream keeps drawing
        until one base pose counts; the port stops after TOC_EXTRA_ATTEMPTS more. Returns (base_pos,
        base_quat, q_start, goals reached, attempts) or None. The fork also drops a base pose whose
        start pose makes the robot penetrate itself (:meth:`self_penetration`). The first ``n_start``
        goals are upstream's ``start_pos_orient``: missing any of them drops the base pose (Feeding
        and Drinking: the start pose and the mouth).

        Two arms (ArmManipulation): ``ik`` is a list of solvers, one per :attr:`hands`, and ``goals`` a
        list of that many goal lists; the arms are taken in turn, their goals and JLWKI summed, and a
        base pose counts only if every arm reaches its start goal.

        ``right_side`` False (Dressing): the person's left, so x is drawn from [0, 0.5] and the base
        yaws about pi, as upstream's ``right_side=False`` with ``base_euler_orient=[0, 0, pi]``."""
        iks, goal_sets = (list(ik), goals) if isinstance(ik, (list, tuple)) else ([ik], [goals])
        n = len(self.qadr) // len(iks)
        arms = [slice(i * n, (i + 1) * n) for i in range(len(iks))]
        offset = np.array(self.toc_base_pos_offset[task], dtype=np.float64)
        best, attempts = None, 0
        while attempts < TOC_ATTEMPTS or (best is None and attempts < TOC_ATTEMPTS + TOC_EXTRA_ATTEMPTS):
            attempts += 1
            x_range = (-TOC_RANDOM_POSITION, 0) if right_side else (0, TOC_RANDOM_POSITION)
            random_pos = np.array([rng.uniform(*x_range), rng.uniform(-TOC_RANDOM_POSITION, TOC_RANDOM_POSITION), 0])
            yaw = np.deg2rad(rng.uniform(-TOC_RANDOM_ROTATION, TOC_RANDOM_ROTATION)) + (0.0 if right_side else np.pi)
            base_pos, base_quat = TOC_BASE_ORIGIN + offset + random_pos, quat_from_euler([0, 0, yaw])
            self.set_base_pos_orient(base_pos, base_quat)
            reached, manipulability, q_start = 0, 0.0, [None] * len(iks)
            for i, (solver, arm_goals, arm) in enumerate(zip(iks, goal_sets, arms)):
                for j, (goal_pos, goal_quat) in enumerate(arm_goals):
                    q0 = solver.sample_lower + (solver.sample_upper - solver.sample_lower) * rng.random(len(solver.qadr))
                    q, pos_err, rot_err = solver.solve(goal_pos, goal_quat, q0, max_iters=TOC_IK_ITERATIONS)
                    if j == 0 and pos_err < TOC_IK_THRESHOLD and rot_err < TOC_IK_THRESHOLD and self.self_penetration():
                        reached = -1   # the fork's rule: a start pose inside the robot itself does not count
                        break
                    if pos_err < TOC_IK_THRESHOLD and rot_err < TOC_IK_THRESHOLD:
                        reached += 1
                        manipulability += self.jlwki_of_pose(solver.site_id, arm)
                        if j == 0:
                            q_start[i] = q.copy()
                    elif j < n_start:
                        reached = -1   # a start goal cannot be reached from this base
                        break
                if reached == -1:
                    break
            if reached > 0 and (best is None or (reached, manipulability) > (best[3], best[4])):
                best = (base_pos, base_quat, np.concatenate(q_start), reached, manipulability)
        if best is None:
            return None
        return best[0], best[1], best[2], best[3], attempts

    def toc_initial_pose(self, rng, task: str, ik, goals, clearance_fn, max_samples: int, clearance: float,
                         n_start: int = 1, right_side: bool = True):
        """``init_robot_pose`` for the PR2, Baxter and Sawyer: the TOC base search, then the clearance
        test; up to ``max_samples`` searches (the fork's card #44 rule; upstream 3 and then keeps the
        last), else :class:`InitialPoseError`. Returns (samples, goals reached, attempts of the
        search). ``clearance`` is only for the message."""
        m, d = self.sim.model, self.sim.data
        for sample in range(1, max_samples + 1):
            found = self.position_robot_toc(rng, task, ik, goals, n_start, right_side)
            if found is None:
                continue
            base_pos, base_quat, q, reached, attempts = found
            self.set_base_pos_orient(base_pos, base_quat)
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d)
            if clearance_fn(None) is not None:
                return sample, int(reached), attempts
        raise InitialPoseError('reset: none of %d TOC base searches gives a pose that keeps %.2f m from the person '
                               'and clear of the wheelchair' % (max_samples, clearance))

    def mobile_initial_pose(self, rng, task: str, clearance_fn, max_samples: int, clearance: float):
        """``init_robot_pose`` for the mobile Stretch: base at the task's offset +- 0.1 m (x, y), yaw
        from ``toc_ee_orient_rpy`` +- 30 degrees, lift from ``randomize_init_joint_angles``; every
        other driven joint at 0. Up to ``max_samples`` draws until the clearance test passes
        (upstream: 3, then keeps the last), else :class:`InitialPoseError`. Returns the number of
        draws. ``clearance`` is only for the message. Dressing's ``toc_ee_orient_rpy`` is a list of
        orientations: upstream takes the first and draws no yaw for it."""
        m, d = self.sim.model, self.sim.data
        lift = self.lift_joint
        lift_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, self.n(lift))
        for sample in range(1, max_samples + 1):
            pos = np.array(self.toc_base_pos_offset[task], dtype=np.float64)
            pos[:2] += rng.uniform(-0.1, 0.1, size=2)
            rpy = np.array(self.toc_ee_orient_rpy[task], dtype=np.float64)
            if rpy.ndim == 2:
                rpy = rpy[0]
            else:
                rpy[2] += rng.uniform(-np.deg2rad(30), np.deg2rad(30))
            self.set_base_pos_orient(pos, quat_from_euler(rpy))
            d.qpos[self.qadr] = 0.0
            d.qpos[self.lift_qadr] = np.clip(self.init_lift(rng, task), *m.jnt_range[lift_id])
            servo_qadr = m.jnt_qposadr[m.actuator_trnid[self.actuators, 0]]
            d.qpos[servo_qadr] = np.repeat(d.qpos[self.qadr], self.duplication)
            mujoco.mj_kinematics(m, d)
            if clearance_fn(None) is not None:
                return sample
        raise InitialPoseError('reset: none of %d random Stretch base poses keeps %.2f m from the person and clear '
                               'of the wheelchair' % (max_samples, clearance))

    def servo_gravity_feedforward(self):
        """For a robot with gravity (the Stretch): each servo also carries the gravity load on its
        joint at the initial pose, as a constant term inside its force limit. Bullet's position
        motor is a velocity constraint, which supplies whatever force (up to the limit) holds the
        joint; a MuJoCo position servo would sag by load / kp instead (0.4 m for the lift). The load
        is the joint's generalised gravity force at zero velocity minus the compensated part (the
        tool, which has zero gravity as upstream's): the weight above the lift, about 0 for the
        wheels, the horizontal arm and the vertical wrist axis."""
        m, d = self.sim.model, self.sim.data
        mujoco.mj_forward(m, d)
        dofs = m.jnt_dofadr[m.actuator_trnid[self.actuators, 0]]
        m.actuator_biasprm[self.actuators, 0] = d.qfrc_bias[dofs] - d.qfrc_gravcomp[dofs]
