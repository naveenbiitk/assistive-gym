"""Kinova Jaco 2 (j2s7s300), 7 DOF, mounted on the wheelchair.

Task constants are copied from ``assistive_gym/envs/agents/jaco.py`` (upstream ``fb799c3``;
the fork has the same values). Joint names are the URDF's; PyBullet's joint indices 1..7
are the arm joints, 8 is the end effector frame, 9/11/13 the finger joints.

Control (card #85: upstream's actuators)
----------------------------------------
Upstream sends each arm joint a PyBullet POSITION_CONTROL motor with position gain 0.05
and force 1.0 (``Robot.motor_gains``, ``Robot.motor_forces``) at a 0.02 s step, and sets the
robot's per-body gravity to zero. Bullet solves that motor as a velocity constraint,
``qdot = 0.05 * (target - q) / 0.02 = 2.5 (target - q)``, limited to 1 N m. The port solves
the same velocity target as a bounded row of MuJoCo's constraint solver
(``AssistiveMujocoEnv.set_servo_gains``, card #102; card #85's position actuator per joint is
``servo_rule='independent'``), and sets ``gravcomp = 1`` on every arm body instead of zero gravity.

The real arm is far stronger (Kinova's ROS description: 40/80/40/40/20/20/20 N m,
36/36/36/36/48/48/48 deg/s; :data:`KINOVA_ROS_LIMITS`). Upstream's action scaling asks for
at most 0.25 rad per 0.1 s step, i.e. a servo speed of at most 2.5 * 0.25 = 0.625 rad/s,
which is within the real joint speeds (0.628 and 0.838 rad/s).
"""
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import mujoco

from ...core.scene import attach_asset, freeze_joints
from .robot import Robot


@dataclass
class Jaco(Robot):
    name: str = 'jaco'
    asset: str = 'jaco/jaco.xml'
    prefix: str = 'robot/'
    base_body: str = 'root'
    end_effector_body: str = 'j2s7s300_end_effector'   # PyBullet link 8 (tool joint and end effector)
    end_effector_site: str = 'end_effector'
    arm_joints: List[str] = field(default_factory=lambda: ['j2s7s300_joint_%d' % i for i in range(1, 8)])
    gripper_joints: List[str] = field(default_factory=lambda: ['j2s7s300_joint_finger_%d' % i for i in range(1, 4)])
    # reference right_gripper_collision_indices = links 7..14: no contacts between these and the tool
    gripper_bodies: List[str] = field(default_factory=lambda: (
        ['j2s7s300_link_7', 'j2s7s300_end_effector'] +
        ['j2s7s300_link_finger_%d' % i for i in range(1, 4)] + ['j2s7s300_link_finger_tip_%d' % i for i in range(1, 4)]))
    # the mount and shoulder: base, link 1 (turns about the vertical joint-1 axis) and link 2
    # (turns about joint 2, whose axis is horizontal). Next to the seated person's right hand;
    # the reset's IK ranking (Robot.ik_random_restarts) keeps them clear of the person when an IK solution allows it
    mount_bodies: List[str] = field(default_factory=lambda: ['root', 'j2s7s300_link_base', 'j2s7s300_link_1',
                                                             'j2s7s300_link_2'])
    wheelchair_mounted: bool = True
    action_multiplier: float = 1.0   # Robot.action_multiplier (reference default)
    gripper_pos: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [1] * 3, 'feeding': [1.33] * 3, 'drinking': [0.63] * 3, 'bed_bathing': [1.1] * 3,
        'dressing': [1.33] * 3, 'arm_manipulation': [1.05] * 3})
    tool_pos_offset: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [0, 0, 0.02], 'feeding': [0.1, -0.0225, 0.03], 'drinking': [0.05, -0.005, 0],
        'bed_bathing': [-0.01, 0, 0.03], 'arm_manipulation': [0.075, 0, 0.14]})
    tool_orient_offset: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [0, -np.pi / 2.0, 0], 'feeding': [-0.1, -np.pi / 2.0, 0], 'drinking': [0, -np.pi / 2.0, np.pi / 2.0],
        'bed_bathing': [0, -np.pi / 2.0, 0], 'arm_manipulation': [np.pi / 2.0, -np.pi / 2.0, 0]})
    toc_base_pos_offset: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [-0.35, -0.3, 0.3], 'feeding': [-0.35, -0.3, 0.3], 'drinking': [-0.35, -0.3, 0.3],
        'bed_bathing': [-0.05, 1.05, 0.6], 'dressing': [0.35, -0.3, 0.3], 'arm_manipulation': [-0.25, 1.15, 0.6]})
    toc_ee_orient_rpy: Dict[str, list] = field(default_factory=lambda: {
        'scratch_itch': [0, np.pi / 2.0, 0], 'feeding': [np.pi / 2.0, 0, np.pi / 2.0], 'drinking': [0, np.pi / 2.0, 0],
        'bed_bathing': [0, np.pi / 2.0, 0], 'dressing': [[0, -np.pi / 2.0, 0]], 'arm_manipulation': [0, np.pi / 2.0, 0]})
    # servo (see module docstring): upstream Robot.motor_gains / motor_forces at env.py's time step
    pybullet_position_gain: float = 0.05
    pybullet_timestep: float = 0.02
    motor_force_limit: float = 1.0     # N m (upstream Robot.motor_forces; the fork used 200)
    # Reflected rotor inertia (kg m^2) per arm joint. Not in the URDF and not in upstream; the
    # real value is not known from a source (card #85 doc), so it stays 0 as upstream.
    joint_armature: float = 0.0
    # The Jaco keeps its own scene code (card #85, below); the rest is the base Robot's.
    placement: str = 'wheelchair'
    tool_body: str = 'j2s7s300_end_effector'
    tool_mount_site: str = None        # link 8's frame is its centre-of-mass frame
    base_frame_site: str = None        # the root body's frame is PyBullet's base frame (no offset)

    @property
    def finger_joints(self) -> List[str]:
        """The old name of :attr:`gripper_joints`: the Jaco had a field ``finger_joints`` before card #118 and
        code (and pattern matching) reads it by that name. The constructor accepts the old keyword too.
        :meth:`add_to_scene` reads this name, so a subclass that declares a ``finger_joints`` field of its own
        (as the old class had) freezes the fingers it names, as before."""
        return self.gripper_joints

    @finger_joints.setter
    def finger_joints(self, value: List[str]):
        self.gripper_joints = value

    @property
    def servo_rate(self) -> float:
        return self.pybullet_position_gain / self.pybullet_timestep

    @property
    def duplication(self) -> np.ndarray:
        """One target per action, whatever ``action_duplication`` says. The old ``Jaco`` kept ``action_duplication =
        None`` as a plain class attribute that nothing read, and its ``duplication`` was ones; :class:`Robot` reads
        the field (the Stretch's arm drives 4 joints), so this restores the old property. The field is inherited from
        :class:`Robot`, so the constructor now takes it (a ``TypeError`` before) and it can be assigned; nothing reads
        it for the Jaco: not the targets sent, and not :attr:`duplicates_actions` (card #118, Codex round 5)."""
        return np.ones(len(self.arm_joints), dtype=int)

    @property
    def duplicates_actions(self) -> bool:
        return False

    @property
    def obs_joints(self) -> List[str]:
        """Every arm joint, as before card #118 (upstream observes all of the Jaco's controlled joints).
        ``wheel_joints`` is a field only so that the old positional constructor still works; the Jaco has no
        wheels, so unlike :class:`Robot` this does not drop the joints it names (card #118, Codex round 2)."""
        return list(self.arm_joints)

    def add_to_scene(self, spec: mujoco.MjSpec, task: str, base_pos, base_quat):
        """Attach the arm at the base pose, freeze the fingers at the task's gripper opening,
        add the servos (gains set per reset by the task) and gravity compensation."""
        attach_asset(spec, self.asset, self.prefix, base_pos, base_quat)
        # ``finger_joints``, not ``gripper_joints``: a subclass that declares its own ``finger_joints`` field (the
        # Jaco's field before card #118) decides which fingers are frozen, as it did (Codex round 4)
        freeze_joints(spec, {self.n(j): v for j, v in zip(self.finger_joints, self.gripper_pos[task])},
                      [self.n(j) for j in self.finger_joints])
        root = spec.body(self.n(self.base_body))
        stack = [root]
        while stack:
            b = stack.pop()
            b.gravcomp = 1.0
            stack.extend(b.bodies)
        for jname in self.arm_joints:
            joint = spec.joint(self.n(jname))
            joint.armature = self.joint_armature
            act = spec.add_actuator(name=self.n('servo_' + jname), target=self.n(jname), trntype=mujoco.mjtTrn.mjTRN_JOINT)
            act.set_to_position(kp=1.0, kv=1.0)  # set per reset: AssistiveMujocoEnv.set_servo_gains
            act.ctrlrange = list(joint.range)
            act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
            act.forcerange = [-self.motor_force_limit, self.motor_force_limit]
            act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE


# Before card #118 the Jaco was a stand-alone dataclass; its positional constructor order was this
# (``finger_joints`` is now ``gripper_joints``). The dataclass is now built on Robot, whose fields
# come first, so positional calls would bind to the wrong fields: keep the old order working.
_LEGACY_POSITIONAL = (
    'name', 'asset', 'prefix', 'base_body', 'end_effector_body', 'end_effector_site', 'arm_joints',
    'gripper_joints', 'gripper_bodies', 'mount_bodies', 'wheelchair_mounted', 'action_multiplier',
    'gripper_pos', 'tool_pos_offset', 'tool_orient_offset', 'toc_base_pos_offset', 'toc_ee_orient_rpy',
    'pybullet_position_gain', 'pybullet_timestep', 'motor_force_limit', 'joint_armature', 'placement',
    'mobile', 'gravcomp', 'wheel_joints', 'tool_body')
_dataclass_init = Jaco.__init__


def _init(self, *args, **kwargs):
    if len(args) > len(_LEGACY_POSITIONAL):
        raise TypeError('Jaco() takes at most %d positional arguments (%d given)'
                        % (len(_LEGACY_POSITIONAL), len(args)))
    if 'finger_joints' in kwargs:   # the old keyword
        kwargs['gripper_joints'] = kwargs.pop('finger_joints')
    for name, value in zip(_LEGACY_POSITIONAL, args):
        if name in kwargs:
            raise TypeError("Jaco() got multiple values for argument '%s'" % name)
        kwargs[name] = value
    _dataclass_init(self, **kwargs)


_init.__doc__ = _dataclass_init.__doc__
Jaco.__init__ = _init
# ``case Jaco('jaco', 'jaco/jaco.xml')`` reads the positional fields in ``__match_args__`` order, which the
# dataclass took from the new field order: set the old one, with its old names (the eighth is ``finger_joints``,
# which the property above makes read ``gripper_joints``). Codex round 3, card #118.
Jaco.__match_args__ = tuple('finger_joints' if name == 'gripper_joints' else name for name in _LEGACY_POSITIONAL)


# Joint limits of the real arm as Kinova publishes them in its ROS description
# (github.com/Kinovarobotics/kinova-ros, kinova_description/urdf/j2s7s300.xacro lines 62-123,
# commit 924781d3dfe241b2b94b3c72a804b80d3658cf02, BSD-3-Clause; kinova_common.xacro maps them to
# URDF <limit effort velocity>). Not a datasheet: Kinova's Gen2 datasheet with actuator torque
# ratings was not found in card #85. Listed beside upstream's 1 N m in docs/mujoco-migration.md;
# not used by the simulation.
KINOVA_ROS_LIMITS = {
    'effort_nm': (40.0, 80.0, 40.0, 40.0, 20.0, 20.0, 20.0),
    'velocity_deg_s': (36.0, 36.0, 36.0, 36.0, 48.0, 48.0, 48.0),
}
