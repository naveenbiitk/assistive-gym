"""Shared scene setup for the robots generated from upstream's URDFs (card #68).

Upstream ``agents/robot.py`` (``fb799c3``) is the specification; ScratchItch uses each robot's
**left** arm (``scratch_itch_envs.py``: ``robot_arm = 'left'``; the single-arm robots have the
same indices for both). The PR2 and the Baxter also have their right arm (``arm='right'``, upstream's
``controllable_joints='right'``): :attr:`URDFRobot.right_arm` swaps in upstream's right-arm joints,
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
* self-collision: upstream loads the Sawyer and the Panda with ``URDF_USE_SELF_COLLISION`` (and
  filters the Sawyer's pairs), the others without it.

Base pose: PyBullet places a robot by its base link's centre-of-mass frame
(``resetBasePositionAndOrientation``), which the asset marks with the site ``base_frame``; the
observation frame (``convert_to_realworld``) is that frame too. :meth:`URDFRobot.root_pose`
turns a ``base_frame`` pose into the pose of the root body.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import mujoco

from ...core.scene import attach_asset, freeze_joints, load_asset_spec
from ...core.transforms import invert_transform, multiply_transforms, quat_from_euler

PLACEMENTS = ('wheelchair', 'toc', 'mobile')


@dataclass
class URDFRobot:
    # set by each robot module (values from upstream's agents/<robot>.py, left arm)
    name: str = ''
    arm: str = 'left'                   # upstream's controllable_joints: 'left' or 'right'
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
        if self.arm not in ('left', 'right'):
            raise ValueError("%s: arm must be 'left' or 'right', not %r" % (self.name, self.arm))
        if self.arm == 'right' and self.right_arm is not None:
            unknown = set(self.right_arm) - set(self.ARM_FIELDS)
            if unknown:
                raise ValueError('%s: right_arm sets fields that do not depend on the arm: %s' % (self.name, sorted(unknown)))
            for key, value in self.right_arm.items():
                setattr(self, key, list(value) if isinstance(value, list) else value)

    # ------------------------------------------------------------------ names and settings
    def n(self, local_name: str) -> str:
        return self.prefix + local_name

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

    # ------------------------------------------------------------------ base frame
    def base_frame_offset(self) -> Tuple[np.ndarray, np.ndarray]:
        """Pose of the ``base_frame`` site in the root body (read from the generated asset)."""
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

    def tool_pose_in_body(self, task: str) -> Tuple[np.ndarray, np.ndarray]:
        """Pose of the tool's base in the tool link's body frame: the ``tool_mount`` site (the
        link's centre-of-mass frame, PyBullet's constraint parent frame) times the task's offsets."""
        spec = load_asset_spec(self.asset)
        site = spec.site(self.tool_mount_site)
        return multiply_transforms(np.array(site.pos), np.array(site.quat), self.tool_pos_offset[task],
                                   quat_from_euler(self.tool_orient_offset[task]))

    def finalize(self, model: mujoco.MjModel):
        """Model changes after compiling the scene (mass overrides of the Stretch). Default: none."""
