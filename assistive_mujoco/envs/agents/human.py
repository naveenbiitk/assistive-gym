"""The person (upstream ``envs/agents/human.py``): joint tables, impairments, limits, targets.

Upstream (``Healthcare-Robotics/assistive-gym`` ``fb799c3``) splits its human into
``human_creation.py`` (the body; ``envs/human_creation.py`` here), ``agents/human.py`` (``Human``:
the draws of ``init``, ``setup_joints``, the realistic arm limits) and the human's branch of
``env.py`` ``AssistiveEnv.take_step``. This module is the MuJoCo side of the last two for any task.

* Draws: :func:`draw_human` makes ``Human.init``'s draws (gender, impairment, ``limit_scale``,
  ``strength``, tremors) and ``create_human``'s skin colour in upstream's order, from any NumPy
  generator. With ``np.random.RandomState(seed)`` it reproduces upstream's values exactly (test
  against card #69's upstream record).
* Static joints: :func:`static_joint_indices` is ``Human.setup_joints``'s rule for which joints
  become static (mass 0 upstream; welded in the port, see ``envs/human_creation.py``).
* The person of a robot task: :class:`Human`, static except a few joints held by weak servos.
* A controllable person: :class:`HumanController` drives the live joints as upstream does: position
  servos (Bullet's position motor, emulated as in ``envs/env.py``), the tremor's alternating
  targets, the action rule of ``take_step`` for a controllable human and its action space,
  upstream's joint clamp after every physics substep, and ``Human.enforce_realistic_joint_limits``
  with the fork's NumPy evaluation of ``realistic_arm_limits_model.h5``
  (``legacy/assistive_gym/envs/arm_limits_model.py``, loaded by file path so the PyBullet package is not
  imported). Torque control is an addition the card asked for; upstream has position control only.
"""
import colorsys
import importlib.util
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import mujoco
from gymnasium import spaces

from ...core.sim import geoms_of_bodies, subtree_body_ids
from ...reference import REFERENCE_DIR
from ..human_creation import GENDERS, PREFIX, SeatedPoser, add_human, body_name
from ..human_params import RIGHT_ARM_JOINTS, human_params
from .agent import Agent

IMPAIRMENTS = ('none', 'limits', 'weakness', 'tremor')

# upstream agents/human.py index lists (PyBullet joint indices of the reference human)
JOINT_GROUP_INDICES: Dict[str, Tuple[int, ...]] = {
    'right_arm': tuple(range(0, 10)),
    'left_arm': tuple(range(10, 20)),
    'head': (20, 21, 22, 23),
    'right_leg': tuple(range(28, 35)),
    'left_leg': tuple(range(35, 42)),
}
HEAD_LINK = 23                 # upstream Human.head; a tremor of a human whose controllable joints
                               # include index 23 is drawn in +-20 degrees, otherwise +-10
ALL_JOINT_INDICES = tuple(j for j in range(42) if j != 24)   # 24 is upstream's fixed joint (stomach)

# upstream Human defaults (agents/human.py): take_step's gain and force for a human in env.agents
MOTOR_GAIN = 0.05
MOTOR_FORCE = 1.0
PYBULLET_TIMESTEP = 0.02       # Bullet position gain is per physics step (see envs/env.py set_servo_gains)
ACTION_MULTIPLIER = 0.05       # env.take_step's action_multiplier (a Human has no extra multiplier)
FRAME_SKIP = 5

# the joints the realistic arm limit reads, per side (upstream ``enforce_realistic_joint_limits``)
ARM_JOINT_PATTERNS = ('j_%s_shoulder_x', 'j_%s_shoulder_y', 'j_%s_shoulder_z', 'j_%s_elbow')

ARM_LIMITS_MODEL_FILE = os.path.join(REFERENCE_DIR, 'envs', 'arm_limits_model.py')
ARM_LIMITS_WEIGHTS = os.path.join(os.path.dirname(ARM_LIMITS_MODEL_FILE), 'assets', 'realistic_arm_limits_model.h5')


# --------------------------------------------------------------------------- joints
def joint_names_by_index() -> Dict[int, str]:
    """Upstream joint index -> joint name (``j_right_elbow`` and so on); the same for both genders."""
    return {j.pybullet_index: j.name for b in human_params('male').bodies for j in b.joints}


def joint_index_by_name() -> Dict[str, int]:
    return {v: k for k, v in joint_names_by_index().items()}


def group_joints(*groups: str) -> Tuple[str, ...]:
    """Joint names of upstream's index lists, in upstream's order, e.g. ``group_joints('right_arm')``."""
    names = joint_names_by_index()
    return tuple(names[i] for g in groups for i in JOINT_GROUP_INDICES[g])


def static_joint_indices(controllable_joint_indices: Iterable[int], impairment: str, controllable: bool,
                         reactive_force: Optional[float], use_static_joints: bool = True) -> List[int]:
    """Joints ``Human.setup_joints`` makes static (``changeDynamics(mass=0)``), as upstream decides:
    none without ``use_static_joints``; otherwise every joint outside the controllable ones, and the
    controllable ones too when the human has no tremor, no reactive force and is not controllable
    (nothing would drive them)."""
    if not use_static_joints:
        return []
    ctrl = set(controllable_joint_indices)
    nothing_drives = impairment != 'tremor' and reactive_force is None and not controllable
    return [j for j in ALL_JOINT_INDICES if j not in ctrl or nothing_drives]


def live_joints(controllable_joints: Sequence[str], impairment: str, controllable: bool,
                reactive_force: Optional[float], use_static_joints: bool = True) -> Tuple[str, ...]:
    """Names of the joints that stay live after ``setup_joints`` (the complement of
    :func:`static_joint_indices`), in upstream index order. A task builds its model with these live
    and the others welded; where the answer depends on the impairment (Feeding and Drinking keep the
    head live only with a tremor) it needs one model per case."""
    idx = joint_index_by_name()
    names = joint_names_by_index()
    static = set(static_joint_indices([idx[n] for n in controllable_joints], impairment, controllable,
                                      reactive_force, use_static_joints))
    return tuple(names[j] for j in ALL_JOINT_INDICES if j not in static)


# --------------------------------------------------------------------------- draws
@dataclass
class HumanDraws:
    """What upstream ``Human.init`` and ``create_human`` draw for one reset."""
    gender: str
    impairment: str
    limit_scale: float
    strength: float
    tremors: np.ndarray
    skin_value: float = 0.6

    def skin_rgb(self) -> Tuple[float, float, float]:
        """``create_human``'s random skin colour: the HSV value of (0.8, 0.6, 0.4) replaced."""
        h, s, _ = colorsys.rgb_to_hsv(0.8, 0.6, 0.4)
        return colorsys.hsv_to_rgb(h, s, self.skin_value)


def draw_human(rng, controllable_joint_indices: Sequence[int], gender: str = 'random',
               impairment: str = 'random', skin_color: bool = True) -> HumanDraws:
    """``Human.init`` (gender, impairment, limit_scale, strength, tremors), then ``create_human``'s
    skin colour (``skin_color='random'``), in upstream's order and with upstream's distributions.
    ``rng`` is any NumPy generator with ``choice`` and ``uniform`` (``self.np_random`` in a task;
    ``np.random.RandomState(seed)`` reproduces upstream's draws for that seed). ``impairment`` is
    'random', 'no_tremor' or one of :data:`IMPAIRMENTS`; ``gender`` 'random', 'male' or 'female'."""
    if gender not in GENDERS:
        if gender != 'random':
            raise ValueError("gender must be 'random', 'male' or 'female', got %r" % (gender,))
        gender = rng.choice(['male', 'female'])
    if impairment == 'random':
        impairment = rng.choice(['none', 'limits', 'weakness', 'tremor'])
    elif impairment == 'no_tremor':
        impairment = rng.choice(['none', 'limits', 'weakness'])
    elif impairment not in IMPAIRMENTS:
        raise ValueError('impairment must be random, no_tremor or one of %s, got %r' % (IMPAIRMENTS, impairment))
    limit_scale = 1.0 if impairment != 'limits' else rng.uniform(0.5, 1.0)
    strength = 1.0 if impairment != 'weakness' else rng.uniform(0.25, 1.0)
    n = len(controllable_joint_indices)
    if impairment != 'tremor':
        tremors = np.zeros(n)
    elif HEAD_LINK in controllable_joint_indices:
        tremors = rng.uniform(np.deg2rad(-20), np.deg2rad(20), size=n)
    else:
        tremors = rng.uniform(np.deg2rad(-10), np.deg2rad(10), size=n)
    value = rng.uniform(0.4, 0.8) if skin_color else 0.6
    return HumanDraws(gender=str(gender), impairment=str(impairment), limit_scale=float(limit_scale),
                      strength=float(strength), tremors=np.asarray(tremors, dtype=np.float64), skin_value=float(value))


# --------------------------------------------------------------------------- realistic arm limits
_ARM_LIMITS = None


def arm_limits_model():
    """The fork's NumPy evaluation of upstream's ``realistic_arm_limits_model.h5`` (a 4-64-64-64-1
    MLP), loaded once per process. ``legacy/assistive_gym/envs/arm_limits_model.py`` is loaded by its file
    path: importing it as a module of ``assistive_gym.envs`` would import the PyBullet envs."""
    global _ARM_LIMITS
    if _ARM_LIMITS is None:
        spec = importlib.util.spec_from_file_location('_assistive_gym_arm_limits_model', ARM_LIMITS_MODEL_FILE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _ARM_LIMITS = module.ArmLimitsModel(ARM_LIMITS_WEIGHTS)
    return _ARM_LIMITS


def arm_pose_features(shoulder_x: float, shoulder_y: float, shoulder_z: float, elbow: float, right: bool) -> np.ndarray:
    """Upstream ``enforce_realistic_joint_limits``'s transform of (shoulder x, y, z, elbow) to the
    model's input (the Matlab data's angles): ``tz, tx, ty, qe`` in upstream's names."""
    s = -1.0 if right else 1.0
    tz2 = (s * shoulder_x + 2 * np.pi) % (2 * np.pi)
    tx2 = (shoulder_y + 2 * np.pi) % (2 * np.pi)
    ty2 = s * shoulder_z
    qe2 = (-elbow + 2 * np.pi) % (2 * np.pi)
    return np.array([[tz2, tx2, ty2, qe2]])


def arm_pose_valid(shoulder_x, shoulder_y, shoulder_z, elbow, right: bool) -> bool:
    """Keras ``Sequential.predict_classes`` on the model: class 1 (valid pose) when the sigmoid
    output is above 0.5 (Keras 2.3.0 source, card #84 ``keras_2.3.0_predict_classes.txt``)."""
    proba = arm_limits_model().predict(arm_pose_features(shoulder_x, shoulder_y, shoulder_z, elbow, right))
    return bool(proba[0, 0] > 0.5)


# --------------------------------------------------------------------------- controller
class HumanController:
    """Runtime part of upstream ``agents/human.py`` ``Human`` for a scene built with
    :func:`assistive_mujoco.envs.human_creation.add_human`: the live joints' servos, targets, limits.

    ``controllable_joints`` are upstream's ``controllable_joint_indices`` (by name); every one must
    be live in the model. ``controllable`` makes the human take actions (cooperative envs and
    ``HumanTesting``). ``control`` is ``'position'`` (upstream: ``take_step`` adds ``0.05 x action``
    to the measured angles five times, with upstream's limit rule, and position motors drive the
    joints there) or ``'torque'`` (not upstream: the action times the force limit is the joint
    torque).

    Per reset, :meth:`reset` applies upstream's rules:

    The servos emulate Bullet's position motor as the robot's do: the env passes
    :attr:`actuator_ids`, :attr:`servo_rates` and :attr:`force_limit` to
    ``AssistiveMujocoEnv.set_servo_gains`` (card #102's coupled rule, or card #85's independent one),
    under position control only; with torque control the actuators are plain motors. Setting the
    ``force_limit`` here alone does not make a servo.

    * upstream adds the human to ``env.agents`` when it is controllable or has a tremor
      (``env.py:130``); then ``take_step`` drives its motors with the human's ``motor_gains`` and
      ``motor_forces`` (0.05, 1 by default; tasks change them) and ``enforce_joint_limits`` runs
      after every physics substep (``Simulator.set_joint_clamp``);
    * otherwise ``setup_joints``' reactive servos hold the start pose (gain ``reactive_gain``, force
      ``reactive_force x strength``), or, without a reactive force, the joints are free (upstream
      disables the motors);
    * a controllable human with a shoulder among its controllable joints also gets
      ``enforce_realistic_joint_limits`` after every substep (after the clamp, as upstream). The
      classifier reads that arm's shoulder x, y, z and elbow; one that is not controllable is welded
      and enters at its fixed angle (``reset(fixed_angles=...)``), as upstream reads a static joint.
    """

    POSITION = 'position'
    TORQUE = 'torque'

    def __init__(self, model: mujoco.MjModel, controllable_joints: Sequence[str], controllable: bool = False,
                 control: str = POSITION, prefix: str = PREFIX):
        if control not in (self.POSITION, self.TORQUE):
            raise ValueError("control must be 'position' or 'torque', got %r" % (control,))
        self.controllable_joints = tuple(controllable_joints)
        self.controllable = bool(controllable)
        self.control = control
        self.prefix = prefix
        idx = joint_index_by_name()
        self.controllable_indices = [idx[j] for j in self.controllable_joints]
        self.model = model
        name2id = lambda t, n: mujoco.mj_name2id(model, t, n)
        J, A = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_ACTUATOR
        self.joint_ids = np.array([name2id(J, prefix + j) for j in self.controllable_joints], dtype=int)
        missing = [j for j, i in zip(self.controllable_joints, self.joint_ids) if i < 0]
        if missing:
            raise KeyError('controllable joints not live in the model: %s' % missing)
        self.actuator_ids = np.array([name2id(A, prefix + 'servo_' + j) for j in self.controllable_joints], dtype=int)
        if np.any(self.actuator_ids < 0):
            raise KeyError('live joints without a servo: %s'
                           % [j for j, a in zip(self.controllable_joints, self.actuator_ids) if a < 0])
        self.qadr = model.jnt_qposadr[self.joint_ids].copy()
        self.dofadr = model.jnt_dofadr[self.joint_ids].copy()
        # the realistic arm limit acts on one arm: the right one if its shoulder is controllable
        # (upstream ``enforce_realistic_joint_limits``). It classifies the arm's shoulder x, y, z and
        # elbow, whichever of them are live; the others are welded at the pose and their angles come
        # from ``reset(fixed_angles=...)`` (card #69 review 2: a shoulder-only selection is valid).
        self.arm_side = None
        if 'j_right_shoulder_x' in self.controllable_joints:
            self.arm_side = 'right'
        elif 'j_left_shoulder_x' in self.controllable_joints:
            self.arm_side = 'left'
        self.arm_names: Tuple[str, ...] = ()
        self.arm_live = np.zeros(0, dtype=bool)
        self.arm_ids = np.zeros(0, dtype=int)       # the live ones among the four, in the order x, y, z, elbow
        self.arm_qadr = np.zeros(0, dtype=int)
        self.arm_dofadr = np.zeros(0, dtype=int)
        if self.arm_side is not None:
            self.arm_names = tuple(n % self.arm_side for n in ARM_JOINT_PATTERNS)
            all_ids = np.array([name2id(J, prefix + n) for n in self.arm_names], dtype=int)
            self.arm_live = all_ids >= 0
            self.arm_ids = all_ids[self.arm_live]
            self.arm_qadr = model.jnt_qposadr[self.arm_ids].copy()
            self.arm_dofadr = model.jnt_dofadr[self.arm_ids].copy()
        self.fixed_angles: Dict[str, float] = {}
        self.sim = None
        self.draws: Optional[HumanDraws] = None
        self.in_agents = False
        self.target_joint_angles = np.zeros(len(self.joint_ids))
        self.lower = np.zeros(len(self.joint_ids))
        self.upper = np.zeros(len(self.joint_ids))
        self.servo_rates = np.zeros(len(self.joint_ids))
        self.force_limit = np.zeros(len(self.joint_ids))
        self.arm_previous_valid_pose = None
        self.realistic_limit_resets = 0
        self._hook = None

    # ------------------------------------------------------------------ spaces
    @property
    def action_len(self) -> int:
        return len(self.joint_ids) if self.controllable else 0

    @property
    def action_space(self) -> spaces.Box:
        """Upstream ``action_space_human``: ``[-1, 1]`` per controllable joint, float32; empty when
        the human is not controllable."""
        return spaces.Box(low=-1.0, high=1.0, shape=(self.action_len,), dtype=np.float32)

    # ------------------------------------------------------------------ reset
    def reset(self, sim, draws: HumanDraws, start_angles: np.ndarray, reactive_force: Optional[float] = None,
              reactive_gain: float = 0.05, motor_gain: float = MOTOR_GAIN, motor_force: float = MOTOR_FORCE,
              fixed_angles: Optional[Mapping[str, float]] = None):
        """Set the live joints up after the task has posed the human (``qpos`` of the controllable
        joints = ``start_angles``, ranges already scaled by ``limit_scale``). ``start_angles`` is in the
        order of ``controllable_joints`` (``SeatedPoser`` returns its angles in the order of the live
        joints it was given). The joints' ranges in the model are upstream's
        ``controllable_joint_lower_limits`` / ``upper_limits``.

        ``fixed_angles`` (joint name without prefix, rad): the angles of the welded joints of this
        episode, at least those of the arm the realistic limit classifies and that are not live. Upstream
        reads every joint of that arm from Bullet, static ones too (``get_joint_angles``); here a welded
        joint has no ``qpos``. Needed only by a controllable human whose arm is not entirely live, since
        only then does the classifier run with a welded input (``KeyError`` at reset if one is missing)."""
        if sim.model is not self.model:
            raise ValueError('the simulator does not run the model this controller was made for')
        if self.control == self.TORQUE and self.controllable and draws.impairment == 'tremor':
            raise ValueError("a tremor needs position control (upstream's tremor is alternating position "
                             "targets); draw with impairment='no_tremor' for torque control")
        self.sim = sim
        self.draws = draws
        m, d = sim.model, sim.data
        self.lower = m.jnt_range[self.joint_ids, 0].copy()
        self.upper = m.jnt_range[self.joint_ids, 1].copy()
        q = np.clip(np.asarray(start_angles, dtype=np.float64), self.lower, self.upper)
        d.qpos[self.qadr] = q
        d.qvel[self.dofadr] = 0.0
        self.target_joint_angles = q.copy()
        self.in_agents = self.controllable or draws.impairment == 'tremor'
        if self.in_agents:
            # env.py:225-229, agents/agent.py:240 enforce_joint_limits after every stepSimulation
            sim.set_joint_clamp(self.joint_ids)
        torque = self.control == self.TORQUE and self.controllable
        if torque:
            rate, force = 0.0, motor_force * draws.strength
        elif self.in_agents:
            rate, force = motor_gain / PYBULLET_TIMESTEP, motor_force
        elif reactive_force is not None:
            rate, force = reactive_gain / PYBULLET_TIMESTEP, reactive_force * draws.strength
        else:
            rate, force = 0.0, 0.0   # setup_joints disabled the motors (velocity control, force 0)
        self.servo_rates[:] = rate
        self.force_limit[:] = force
        m.actuator_forcerange[self.actuator_ids, 0] = -force
        m.actuator_forcerange[self.actuator_ids, 1] = force
        if torque:
            m.actuator_gainprm[self.actuator_ids, 0] = 1.0
            m.actuator_biasprm[self.actuator_ids, :3] = 0.0
            d.ctrl[self.actuator_ids] = 0.0
        else:
            d.ctrl[self.actuator_ids] = self.target_joint_angles
        self.arm_previous_valid_pose = {True: None, False: None}
        self.realistic_limit_resets = 0
        self.fixed_angles = {k: float(v) for k, v in dict(fixed_angles or {}).items()}
        if self.controllable and self.arm_side is not None:
            missing = [n for n, live in zip(self.arm_names, self.arm_live) if not live and n not in self.fixed_angles]
            if missing:
                raise KeyError('the realistic arm limit reads the welded joints %s: pass their angles as '
                               'reset(fixed_angles={...})' % missing)
            self._hook = self.enforce_realistic_joint_limits
            sim.substep_hooks.append(self._hook)
        else:
            self._hook = None

    def detach(self):
        """Remove the per-substep hook from the simulator (before a reset on another model)."""
        if self.sim is not None and self._hook is not None and self._hook in self.sim.substep_hooks:
            self.sim.substep_hooks.remove(self._hook)
        self._hook = None

    # ------------------------------------------------------------------ stepping
    def apply_action(self, action: Optional[np.ndarray], iteration: int) -> np.ndarray:
        """The human's branch of upstream ``take_step`` for one control step (``iteration`` is the
        env's step counter, already advanced). Writes and returns the servo targets (position) or
        torques (torque). A human outside ``env.agents`` keeps its targets."""
        m, d = self.sim.model, self.sim.data
        if self.control == self.TORQUE and self.controllable:
            a = np.clip(np.asarray(action, dtype=np.float64).ravel(), -1.0, 1.0)
            if a.shape[0] != self.action_len:
                raise ValueError('human action length %d, expected %d' % (a.shape[0], self.action_len))
            torques = a * self.force_limit
            d.ctrl[self.actuator_ids] = torques
            return torques
        if not self.in_agents:
            return d.ctrl[self.actuator_ids].copy()
        needs_action = self.controllable
        if needs_action:
            a = np.asarray(action, dtype=np.float64).ravel()
            if a.shape[0] != self.action_len:
                raise ValueError('human action length %d, expected %d' % (a.shape[0], self.action_len))
            a = np.clip(a, -1.0, 1.0) * ACTION_MULTIPLIER
        q = d.qpos[self.qadr].copy()
        tremor = self.draws.impairment == 'tremor'
        sign = 1.0 if iteration % 2 == 0 else -1.0
        for _ in range(FRAME_SKIP):
            if needs_action:
                below = q + a < self.lower
                above = q + a > self.upper
                a[below] = 0
                a[above] = 0
                q[below] = self.lower[below]
                q[above] = self.upper[above]
            if tremor:
                if needs_action:
                    self.target_joint_angles += a
                q = self.target_joint_angles + self.draws.tremors * sign
            else:
                q += a
        d.ctrl[self.actuator_ids] = q
        return q

    def arm_angles(self) -> np.ndarray:
        """The four angles the realistic arm limit classifies (shoulder x, y, z, elbow of the limited
        arm): live joints from ``qpos``, welded ones from ``fixed_angles``."""
        q = np.empty(len(self.arm_names))
        q[self.arm_live] = self.sim.data.qpos[self.arm_qadr]
        for k, name in enumerate(self.arm_names):
            if not self.arm_live[k]:
                q[k] = self.fixed_angles[name]
        return q

    def enforce_realistic_joint_limits(self) -> bool:
        """Upstream ``Human.enforce_realistic_joint_limits``: classify the arm's (shoulder x, y, z,
        elbow) with the realistic-limit model; remember a valid pose, and move an invalid one back to
        the last valid pose (angles clipped to the joint ranges, velocities 0, as upstream's
        ``set_joint_angles``). Welded joints of the arm enter the classifier at their fixed angles and
        stay where they are. Returns True when it moved the arm."""
        d = self.sim.data
        right = self.arm_side == 'right'
        q = self.arm_angles()
        valid = arm_pose_valid(q[0], q[1], q[2], q[3], right)
        if valid:
            self.arm_previous_valid_pose[right] = q
            return False
        prev = self.arm_previous_valid_pose[right]
        if prev is None:
            return False
        rng = self.sim.model.jnt_range[self.arm_ids]
        d.qpos[self.arm_qadr] = np.clip(prev[self.arm_live], rng[:, 0], rng[:, 1])
        d.qvel[self.arm_dofadr] = 0.0
        self.realistic_limit_resets += 1
        return True

    # ------------------------------------------------------------------ queries
    def joint_angles(self) -> np.ndarray:
        return self.sim.data.qpos[self.qadr].copy()


# --------------------------------------------------------------------------- the person of a task
# Upstream human servos (agents/human.py, scratch_itch.py), as PyBullet position gains at the 0.02 s step
HUMAN_REACTIVE_GAIN = 0.01             # setup_joints(reactive_gain=0.01), force 1 * strength
HUMAN_TREMOR_GAIN = 0.05               # Human.motor_gains, used by take_step for a tremor human
HUMAN_TREMOR_FORCE = 1.0               # Human.motor_forces
HUMAN_REACTIVE_FORCE = 1.0             # reactive_force=1 for a non-controllable human (times strength)


class Human(Agent):
    """The person of a robot task: upstream's non-controllable ``Human`` after
    ``setup_joints(use_static_joints=True)``. ``live_joints`` stay live, held at the seated pose by
    weak servos (shaken, with a tremor); every other joint is welded at it. A person who takes
    actions is driven by :class:`HumanController` instead (``envs/human_testing.py``)."""
    prefix = PREFIX

    def __init__(self, live_joints: Sequence[str] = RIGHT_ARM_JOINTS, pose: Optional[Dict[str, float]] = None):
        """``pose``: the task's ``joints_positions`` in radians (default ScratchItch's ``SITTING_POSE``)."""
        self.live_joints = tuple(live_joints)
        self.pose = None if pose is None else dict(pose)
        self.impairment = None
        self.target_angles = np.zeros(len(self.live_joints))
        self.tremors = np.zeros(len(self.live_joints))
        self.poser: Optional[SeatedPoser] = None
        self._posers: Dict[str, SeatedPoser] = {}

    def add_to_scene(self, spec: mujoco.MjSpec, gender: str):
        add_human(spec, gender, self.live_joints, pose=self.pose)

    def bind(self, sim, gender: str):
        super().bind(sim)
        m = sim.model
        J, B, A = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_ACTUATOR
        self.joint_ids = [self.name2id(J, j) for j in self.live_joints]
        # integer arrays also with no live joint (Feeding and Drinking without a tremor)
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.joint_ids], dtype=int)
        self.dofadr = np.array([m.jnt_dofadr[j] for j in self.joint_ids], dtype=int)
        self.actuators = np.array([self.name2id(A, 'servo_' + j) for j in self.live_joints], dtype=int)
        if gender not in self._posers or self._posers[gender].model is not m:
            self._posers[gender] = SeatedPoser(gender, m, self.live_joints, pose=self.pose)
        self.poser = self._posers[gender]
        self.bodies = subtree_body_ids(m, self.name2id(B, 'chest'))
        self.geoms = geoms_of_bodies(m, self.bodies)
        self.visual_geoms = geoms_of_bodies(m, self.bodies, collision_only=False)
        self.shoulder_id = mujoco.mj_name2id(m, B, body_name('right_shoulder'))
        self.elbow_id = mujoco.mj_name2id(m, B, body_name('right_elbow'))
        self.wrist_id = mujoco.mj_name2id(m, B, body_name('right_wrist'))
        self.head_id = mujoco.mj_name2id(m, B, body_name('head'))

    def set_skin_colour(self, rgb):
        for g in self.visual_geoms:
            self.sim.model.geom_rgba[g, :3] = rgb

    def setup_joints(self, limit_scale: float, impairment: str, tremors: np.ndarray,
                     angles: Optional[Dict[str, float]] = None):
        """Upstream ``Human.init`` + ``setup_joints`` for one reset: the seated pose for
        ``limit_scale`` (limits scaled, pose clipped), the live joints set to it, the joint clamp
        of a tremor human, and the servo targets. ``angles`` (rad): joints the task draws per reset (the head)."""
        d = self.sim.data
        self.impairment = impairment
        self.target_angles = self.poser.apply(limit_scale, angles)
        d.qpos[self.qadr] = self.target_angles
        # upstream enforce_joint_limits after every physics substep: live joints past a (scaled)
        # limit are set back to it with velocity 0 (card #85 run 4). Upstream does this only for
        # a human in env.agents, and a non-controllable human is added there only with a tremor
        # (env.py:130; the loop is env.py:225-229). Every other impairment keeps the soft limits
        # alone (card #85 run 5; run 4 clamped every impairment).
        if impairment == 'tremor':
            self.sim.set_joint_clamp(self.joint_ids)
        d.ctrl[self.actuators] = self.target_angles
        self.tremors = tremors

    def update_targets(self, iteration: int):
        """Upstream take_step for a tremor human: the seated pose plus the tremor offsets, with
        the sign alternating every step (+ on even steps; ``iteration`` is already advanced)."""
        if self.impairment == 'tremor':
            self.drive_tremor(iteration)

    def drive_tremor(self, iteration: int):
        """The write of :meth:`update_targets` without its test: the env decides whether the person is a
        tremor person from *its* ``impairment``, as ``ScratchItchEnv.update_human_targets`` did at ``25cab20``."""
        sign = 1.0 if iteration % 2 == 0 else -1.0
        self.sim.data.ctrl[self.actuators] = self.target_angles + self.tremors * sign

    def close(self):
        for poser in self._posers.values():
            poser.close()
        self._posers = {}
        self.poser = None
        self.unbind()
