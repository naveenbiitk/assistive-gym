"""Base class of the MuJoCo tasks (upstream ``envs/env.py``, ``AssistiveEnv``): seeding, control,
servos, human preferences, the set-up and reset a robot task shares, rendering and lifetime.

Mirrors ``assistive_gym/envs/env.py`` where the reference's behaviour defines the task: the
action meaning (``take_step``), the human-preference reward (``human_preferences``), the
config weights and the order of a reset's random draws. Physics goes through
:class:`assistive_mujoco.core.sim.Simulator` only.

A robot task (``envs/<task>.py``) sets ``task_name``, ``robot_class`` and ``tool_class``, builds
its model with :meth:`AssistiveMujocoEnv.build_assistive_env` and, in ``reset``, calls
:meth:`~AssistiveMujocoEnv.reset_assistive_env`, :meth:`~AssistiveMujocoEnv.init_robot_pose`,
:meth:`~AssistiveMujocoEnv.hold_initial_pose` and :meth:`~AssistiveMujocoEnv.start_servos`.
"""
import colorsys
import configparser
import copy
import os
from typing import Dict, Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

from ..core import contact, scene
from ..core.ik import SiteIK
from ..core.render import DEFAULT_HEIGHT, DEFAULT_WIDTH, RENDER_MODES, FrameRenderer, InteractiveViewer
from ..core.sim import Simulator
from ..core.transforms import wxyz_to_xyzw
from .agents.agent import Agent
from .agents.furniture import Wheelchair
from .agents.human import (HUMAN_REACTIVE_FORCE, HUMAN_REACTIVE_GAIN, HUMAN_TREMOR_FORCE, HUMAN_TREMOR_GAIN,
                           Human)
from .agents.robot import InitialPoseError

CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config.ini')

# compiled models, one per (task class, gender, variant); every env works on its own deep copy
_MODEL_CACHE: Dict[tuple, mujoco.MjModel] = {}


_NOT_SET = object()   # "no instance attribute" in AssistiveMujocoEnv.mobile_reach (None and 0 are values there)


class _RobotField:
    """An env name that is a field of the env's robot: ``env.robot_base_id`` reads and writes ``env.robot.base_id``.

    ``25cab20`` kept the robot's ids in the env, and the env's own methods read them there; the ids are now the
    robot's (``agents/robot.py`` binds and reads them). A name that held a copy would let an assignment after a
    reset (``env.robot_base_id = 0``) reach the env's reads and not the robot's, or the other way round. The
    names that are views, not copies, are those that a public method of the env reads through the robot:
    ``robot_base_frame`` (the base body, the base-frame site) and ``mobile_reach`` (the end effector's site, the
    base's free joint, the number of starts). Card #118, Codex round 4 (``env_method_probe.py`` in the hub record
    finds the first four; a reviewer pass found ``REACH_STARTS``, a class attribute of the old env).
    """

    def __init__(self, field):
        self.field = field

    def __get__(self, env, owner=None):
        if env is None:
            # read on the class: what the old class attribute gave (``ScratchItchStretchEnv.REACH_STARTS`` is 5) when the
            # robot class has a default of that name; the descriptor itself otherwise (the ids exist only on a bound robot)
            return getattr(getattr(owner, 'robot_class', None), self.field, self)
        return getattr(env.robot, self.field)

    def __set__(self, env, value):
        setattr(env.robot, self.field, value)

    def __delete__(self, env):
        delattr(env.robot, self.field)


class AssistiveMujocoEnv(gym.Env):
    metadata = {'render_modes': list(RENDER_MODES), 'render_fps': 10}  # fps: 1 / control_dt, set per env

    # Physics (card #85): upstream's 0.02 s time step, 5 substeps per action (0.1 s per env
    # step), gravity -9.81. Bodies upstream gives zero per-body gravity (robot, human, tool)
    # get gravcomp = 1 in the scene; nothing is made massless.
    TIME_STEP = 0.02
    N_SUBSTEPS = 5
    GRAVITY = -9.81
    # Position servos (see set_servo_gains). 'coupled' (card #102, the default): Bullet's motors as
    # bounded velocity rows of MuJoCo's constraint solver, solved together (Simulator.set_servos).
    # 'independent' (card #85): one position actuator per joint, forces clipped one by one; kept
    # only to compare with card #85's numbers, not upstream's behaviour.
    SERVO_RULES = ('coupled', 'independent')
    SERVO_RULE = 'coupled'
    # 'independent' only: kv = SERVO_DAMPING * I_j / dt (see refresh_servo_damping).
    SERVO_DAMPING = 1.0
    # Action meaning (reference take_step): clip to [-1, 1], scale by 0.05 (and the robot's
    # action_multiplier), add that delta to the measured joint angles ACTION_REPEAT times
    # (the reference's frame_skip), zeroing a joint's delta when it would leave its limits.
    ACTION_SCALE = 0.05
    ACTION_REPEAT = 5
    EPISODE_STEPS = 200
    # upstream tasks that change Bullet's engine or motor settings (Feeding and Drinking, card #70):
    # their ``numSubSteps`` (1: none) and the position gain they give the robot and the person
    # (``motor_gains``; None keeps the robot's own 0.05). With n sub-steps Bullet's motor drives
    # towards the target n times faster and may apply n times its force limit (one limit's impulse
    # per sub-step), and it reports contact forces as impulse / 0.02 s, 1/n of the true value
    # (measured, card #70 upstream reference).
    BULLET_SUBSTEPS = 1
    MOTOR_GAIN: Optional[float] = None
    # robot tasks: the agents (envs/agents), and the rules of the initial pose
    robot_class = None
    # keyword arguments of robot_class: {'arm': 'right'} gives the PR2's or the Baxter's right arm (card
    # #68 review, finding 1). The registered envs keep upstream's left arm; no right-arm env is registered
    # (upstream's ScratchItch attaches the tool to the left arm, scratch_itch.py:112, right=False).
    robot_kwargs: dict = {}
    tool_class = None
    human = None        # agents.human.Human in a robot task (HumanSceneEnv: a HumanController)
    tool = None
    furniture = None
    # the robot's ids under the env's old names (see _RobotField); set by the robot's bind, not by the env
    robot_base_id = _RobotField('base_id')
    base_free_qadr = _RobotField('base_free_qadr')
    ee_site = _RobotField('ee_site')
    base_frame_site = _RobotField('base_site')
    REACH_STARTS = _RobotField('REACH_STARTS')   # the Stretch's: the number of starts of mobile_reach
    human_clearance = 0.05             # reference human_init_clearance (card #44)
    # what Human.init draws the impairment from ('random'; ArmManipulation: 'no_tremor')
    HUMAN_IMPAIRMENTS = ('none', 'limits', 'weakness', 'tremor')
    # The reference allows 1000 restarts (x 3 outer attempts) of PyBullet's C++ IK. Here a
    # reachable target needs 1-12 restarts (card #67 log), so 100 bounds the reset time when
    # the target is out of reach.
    ik_max_restarts = 100
    ik_success_threshold = 0.01
    # base searches (TOC) or random base draws before InitialPoseError: the fork's card #44
    # init_pose_max_samples (upstream: 3, then it keeps the last sample)
    init_pose_max_samples = 20

    def __init__(self, robot, task: str, obs_robot_len: int, time_step: Optional[float] = None,
                 n_substeps: Optional[int] = None, gravity: float = GRAVITY, render_mode: Optional[str] = None,
                 width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT, servo_rule: Optional[str] = None):
        super().__init__()
        self.servo_rule = self.SERVO_RULE if servo_rule is None else servo_rule
        if self.servo_rule not in self.SERVO_RULES:
            raise ValueError('servo_rule must be one of %s, got %r' % (self.SERVO_RULES, servo_rule))
        self.robot = robot
        self.task = task
        self.time_step = float(self.TIME_STEP if time_step is None else time_step)
        self.n_substeps = int(self.N_SUBSTEPS if n_substeps is None else n_substeps)
        self.gravity = float(gravity)
        self.configp = configparser.ConfigParser()
        self.configp.read(CONFIG_PATH)
        self.C_v = self.config('velocity_weight', 'human_preferences')
        self.C_f = self.config('force_nontarget_weight', 'human_preferences')
        self.C_hf = self.config('high_forces_weight', 'human_preferences')
        self.C_fd = self.config('food_hit_weight', 'human_preferences')
        self.C_fdv = self.config('food_velocities_weight', 'human_preferences')
        self.C_d = self.config('dressing_force_weight', 'human_preferences')
        self.C_p = self.config('high_pressures_weight', 'human_preferences')

        self.action_robot_len = len(robot.arm_joints)
        self.action_human_len = 0
        self.obs_robot_len = obs_robot_len
        self.obs_human_len = 0
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.action_robot_len,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1e9, high=1e9, shape=(obs_robot_len,), dtype=np.float32)

        self._sims: Dict[object, Simulator] = {}   # by gender, or (gender, model variant)
        self.sim: Optional[Simulator] = None
        self.ik = None  # a task's IK solver; it refers to the current simulator's model and data
        self._servo_unit = None
        self.iteration = 0
        self.task_success = 0
        self._closed = False
        self._init_rendering(render_mode, width, height)

    # ------------------------------------------------------------------ config and models
    def config(self, tag, section=None):
        return float(self.configp[self.task if section is None else section][tag])

    @classmethod
    def build_model(cls, gender: str, variant: Optional[str] = None) -> mujoco.MjModel:
        raise NotImplementedError

    @classmethod
    def compiled_model(cls, gender: str, variant: Optional[str] = None) -> mujoco.MjModel:
        """``variant``: a task that needs more than one model per gender (Feeding and Drinking: the
        person's head live or welded) names it; None for the task's only model."""
        key = (cls.__module__, cls.__qualname__, gender, variant)
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = cls.build_model(gender) if variant is None else cls.build_model(gender, variant)
        return _MODEL_CACHE[key]

    def _simulator(self, gender: str, variant: Optional[str] = None) -> Simulator:
        if self._closed:
            raise RuntimeError('environment is closed')
        key = gender if variant is None else (gender, variant)
        if key not in self._sims:
            model = copy.deepcopy(self.compiled_model(gender, variant))
            self._sims[key] = Simulator(model, self.time_step, (0.0, 0.0, self.gravity), self.n_substeps)
        return self._sims[key]

    @property
    def control_dt(self) -> float:
        return self.time_step * self.n_substeps

    # ------------------------------------------------------------------ gymnasium API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self._closed:
            raise RuntimeError('environment is closed')
        self.iteration = 0
        self.task_success = 0

    def take_step(self, action):
        """The reference's take_step for a robot-only task: returns the joint targets sent."""
        if self.sim is None:
            raise RuntimeError('call reset() before step()')
        self.iteration += 1
        a = np.asarray(action, dtype=np.float64).ravel()
        if a.shape[0] != self.action_robot_len:
            raise ValueError('Action length mismatch: got %d, expected %d' % (a.shape[0], self.action_robot_len))
        # upstream: actions *= 0.05, then each robot's action_multiplier (a list for the Stretch)
        # the robot's part of the space: a cooperative env's also holds the person's actions
        n = self.action_robot_len
        a = np.clip(a, self.action_space.low[:n], self.action_space.high[:n]) * self.ACTION_SCALE * self.action_scale()
        q = self.robot_joint_angles()
        lo, hi = self.robot_lower, self.robot_upper
        for _ in range(self.ACTION_REPEAT):
            below = q + a < lo
            above = q + a > hi
            a[below] = 0
            a[above] = 0
            q[below] = lo[below]
            q[above] = hi[above]
            q += a
        self.sim.data.ctrl[self.robot_actuators] = self.servo_targets(q)
        self.update_human_targets()
        self.refresh_servo_damping()
        self.sim.step()
        return q

    def action_scale(self):
        """Per action, ``Robot.action_multiplier``."""
        return self.robot.action_scale

    def servo_targets(self, q: np.ndarray) -> np.ndarray:
        """One target per servo from the targets per action: upstream repeats an action's target over
        its joints (``Robot.action_duplication``: the Stretch's arm drives 4 telescoping joints)."""
        return np.repeat(q, self.robot.duplication)

    def update_human_targets(self):
        """Called before each control step: a tremor person's targets (upstream take_step). The test is the
        env's own ``impairment``, as at ``25cab20`` (card #118, review round 3): assigning it after a reset switches
        the offsets on or off, as it did; ``Human.impairment`` is the copy ``setup_joints`` keeps."""
        if isinstance(self.human, Human) and self.impairment == 'tremor':
            self.human.drive_tremor(self.iteration)

    def set_servo_gains(self, actuator_ids, rate: float, force_limit):
        """Make position servos that behave like upstream's PyBullet POSITION_CONTROL motor:
        each physics step it drives the joint velocity to ``rate * (target - q)`` with
        ``rate = positionGain / timestep``, with at most ``force * timestep`` of impulse, solved
        together with every other motor, contact, limit and weld.

        ``coupled`` rule (the default, card #102): exactly that, as rows of MuJoCo's own
        constraint solver (:meth:`Simulator.set_servos`). ``independent`` rule (card #85): a
        position actuator ``force = clip(kp (target - q) - kv qdot, +-force)`` with
        ``kp = rate kv`` (the same velocity target) and ``kv`` from
        :meth:`refresh_servo_damping`, each clipped on its own. This sets rate and force limit."""
        ids = np.asarray(actuator_ids, dtype=int)
        self.servo_rate[ids] = rate
        if self.servo_rule == 'coupled':
            self.sim.set_servos(ids, rate, force_limit)
            return
        self.sim.model.actuator_forcerange[ids, 0] = -np.broadcast_to(force_limit, ids.shape)
        self.sim.model.actuator_forcerange[ids, 1] = np.broadcast_to(force_limit, ids.shape)

    def refresh_servo_damping(self):
        """``independent`` rule only (a no-op for ``coupled``, whose servos need no gains):
        ``kv = SERVO_DAMPING * I_j / dt`` and ``kp = rate kv`` for every servo, with ``I_j =
        1 / (M^-1)_jj`` the inertia joint j feels with all other joints free, at the current
        configuration.

        With ``kv = I_j / dt`` the implicit integrator closes half the gap to the target
        velocity per 0.02 s substep (97 % over a control step; Bullet's constraint closes it in
        one), and a force-limited servo cannot overshoot its velocity target within one
        substep: the clipped force changes the velocity by at most ``force dt / I_j``, no more
        than the width ``2 force / kv`` of the unclipped band. Using the mass-matrix diagonal
        instead ignores the coupling between joints, and fixing ``kv`` for an episode fails
        near singular arm poses (joints 1 and 3 of the Jaco aligned): in both cases the
        servos chattered at up to 12-14 rad/s (card #85 log). Needs the mass matrix of the
        current state (after ``mj_forward``)."""
        if self.servo_rule == 'coupled':
            return
        m, d = self.sim.model, self.sim.data
        ids = self.servo_ids
        if len(ids) == 0:
            return
        # (M^-1)_jj from MuJoCo's own factorisation of M (mj_solveM on unit vectors). Not
        # numpy.linalg.inv: its multithreaded BLAS made SubprocVecEnv workers 25x slower (card #85 log).
        unit = self._servo_unit
        if unit is None or unit.shape[1] != m.nv:
            unit = self._servo_unit = np.zeros((len(ids), m.nv))
            unit[np.arange(len(ids)), self.servo_dofs] = 1.0
        solved = np.zeros_like(unit)
        mujoco.mj_solveM(m, d, solved, unit)
        inertia = 1.0 / solved[np.arange(len(ids)), self.servo_dofs]
        kv = self.SERVO_DAMPING * inertia / self.time_step
        kp = self.servo_rate[ids] * kv
        m.actuator_gainprm[ids, 0] = kp
        m.actuator_biasprm[ids, 1] = -kp
        m.actuator_biasprm[ids, 2] = -kv

    def human_preferences(self, end_effector_velocity=0, total_force_on_human=0, tool_force_at_target=0,
                          food_hit_human_reward=0, food_mouth_velocities=(), dressing_forces=((),),
                          arm_manipulation_tool_forces_on_human=(0, 0), arm_manipulation_tool_points=(0, 0),
                          arm_manipulation_total_force_on_human=0):
        """Reference ``AssistiveEnv.human_preferences``. ArmManipulation: the forces of the right and
        left tool on the person, how many points of each tool are within 1 cm of the person (upstream
        asks PyBullet here; the task passes them in) and the total force."""
        reward_velocity = -end_effector_velocity
        reward_high_target_forces = 0 if tool_force_at_target < 10 else -tool_force_at_target
        reward_force_nontarget = -(total_force_on_human - tool_force_at_target)
        if self.task in ('feeding', 'drinking'):
            reward_force_nontarget = -total_force_on_human
        reward_food_hit_human = food_hit_human_reward
        reward_food_velocities = 0 if len(food_mouth_velocities) == 0 else -np.sum(food_mouth_velocities)
        reward_dressing_force = -np.sum(np.linalg.norm(np.asarray(dressing_forces, dtype=np.float64), axis=-1))
        reward_tool_pressures = 0.0
        if self.task == 'arm_manipulation':
            # large pressure: high force over few contact points
            reward_tool_pressures = -sum(f / n if n > 0 else 0 for f, n in
                                         zip(arm_manipulation_tool_forces_on_human, arm_manipulation_tool_points))
            reward_force_nontarget = -(arm_manipulation_total_force_on_human - np.sum(arm_manipulation_tool_forces_on_human))
        return (self.C_v * reward_velocity + self.C_f * reward_force_nontarget + self.C_hf * reward_high_target_forces
                + self.C_fd * reward_food_hit_human + self.C_fdv * reward_food_velocities + self.C_d * reward_dressing_force
                + self.C_p * reward_tool_pressures)

    # ------------------------------------------------------------------ robot tasks: scene (upstream build_assistive_env)
    @classmethod
    def make_robot(cls):
        return cls.robot_class(**cls.robot_kwargs)

    @classmethod
    def make_human(cls) -> Human:
        return Human()

    @classmethod
    def robot_base_pose(cls, robot):
        """The robot's base pose in the compiled model (:meth:`agents.robot.Robot.initial_base_pose`)."""
        return robot.initial_base_pose(cls.task_name)

    @classmethod
    def add_task_objects(cls, spec: mujoco.MjSpec):
        """Hook: bodies a task adds after the robot and the tool (ScratchItch's target)."""

    @classmethod
    def finalize_task_model(cls, model: mujoco.MjModel):
        """Hook: a task's own settings of the compiled model, after the port's contact settings."""

    @classmethod
    def build_assistive_env(cls, gender: str, human: Optional[Human] = None) -> mujoco.MjModel:
        """A seated task's compiled scene: floor, wheelchair, the person (``human``, default
        :meth:`make_human`: static but for the live joints), the robot, the task's tool and objects,
        and the port's contact settings."""
        robot = cls.make_robot()
        spec = scene.new_world(cls.TIME_STEP, (0, 0, cls.GRAVITY), name='%s_%s_%s' % (cls.task_name, robot.name, gender))
        scene.add_floor(spec)
        spec.worldbody.add_light(pos=[0, -1, 3], dir=[0, 0.3, -1], diffuse=[0.8, 0.8, 0.8])
        Wheelchair.add_to_scene(spec, arm_mount=robot.wheelchair_mounted)
        (cls.make_human() if human is None else human).add_to_scene(spec, gender)
        base_pos, base_quat = cls.robot_base_pose(robot)
        robot.add_to_scene(spec, cls.task_name, base_pos, base_quat)
        if cls.tool_class is not None:
            cls.tool_class.attach_to_robot(spec, robot, cls.task_name)
        cls.add_task_objects(spec)
        model = spec.compile()
        robot.finalize(model)  # the Stretch's mass overrides
        contact.apply(model)   # solref, solimp, friction (card #81)
        robot.contact_settings(model)  # a mobile robot's base and wheels
        cls.finalize_task_model(model)
        return model

    def create_agents(self):
        """The person, tool and wheelchair of a robot task (the robot is made before __init__).
        Dressing has no tool (``tool_class`` None): the robot holds the cloth."""
        self.human = self.make_human()
        self.tool = None if self.tool_class is None else self.tool_class()
        self.furniture = Wheelchair()
        self.gender = None
        self.impairment = None
        self.poser = None

    # The person's servo targets, tremor offsets and servo ids, as ScratchItchEnv's attributes of these names
    # at ``25cab20`` (card #118, review round 3). ``Human.update_targets`` reads the arrays ``Human`` holds,
    # so these read and write the *current* person's: a copy made at reset would let an assignment such
    # as ``env.tremors = np.zeros_like(env.tremors)`` reach nothing, and the bed and mouth tasks swap the
    # person between model variants. Only for an env whose ``human`` is a :class:`Human`.
    @property
    def human_actuators(self) -> np.ndarray:
        return self.human.actuators

    @human_actuators.setter
    def human_actuators(self, value):
        self.human.actuators = value

    @property
    def human_target_angles(self) -> np.ndarray:
        return self.human.target_angles

    @human_target_angles.setter
    def human_target_angles(self, value):
        self.human.target_angles = value

    @property
    def tremors(self) -> np.ndarray:
        return self.human.tremors

    @tremors.setter
    def tremors(self, value):
        self.human.tremors = value

    def tools(self):
        """The task's tools, the one in ``tool`` first (ArmManipulation: two with a two-armed robot;
        Dressing: none)."""
        return () if self.tool is None else (self.tool,)

    def _resolve_ids(self):
        """Bind the agents to the current simulator's model, and keep their ids under the env's
        names (used here, by the tasks, tests and tools)."""
        m = self.sim.model
        robot, human, tool = self.robot, self.human, self.tool
        self.furniture.bind(self.sim)
        for t in self.tools():
            t.bind(self.sim)
        robot.bind(self.sim, *self.tools())
        human.bind(self.sim, self.gender)

        self.robot_joint_ids = robot.joint_ids
        self.robot_actuators = robot.actuators
        self.robot_qadr, self.robot_dofadr = robot.qadr, robot.dofadr
        self.robot_lower, self.robot_upper = robot.lower, robot.upper
        self.robot_obs_qadr = robot.obs_qadr
        if robot.mobile:
            self.lift_qadr, self.wheel_geoms = robot.lift_qadr, robot.wheel_geoms
        self.robot_geoms = robot.geoms
        self.robot_mount_geoms, self.robot_moving_geoms = robot.mount_geoms, robot.moving_geoms

        if tool is None:
            self.tool_body, self.tool_tip_site, self.tool_target_geoms, self.tool_geoms = None, None, set(), []
        else:
            self.tool_body, self.tool_tip_site = tool.body, tool.tip_site
            self.tool_target_geoms, self.tool_geoms = tool.target_geoms, tool.geoms

        self.human_joint_ids = human.joint_ids
        self.human_qadr, self.human_dofadr = human.qadr, human.dofadr
        self.human_bodies, self.human_geoms = human.bodies, human.geoms
        self.human_visual_geoms = human.visual_geoms
        self.shoulder_id, self.elbow_id, self.wrist_id = human.shoulder_id, human.elbow_id, human.wrist_id
        self.poser = human.poser

        self.furniture_geoms = self.furniture.geoms
        self.floor_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'floor')

        self.servo_ids = np.concatenate([self.robot_actuators, self.human_actuators])
        self.servo_dofs = np.array([m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in self.servo_ids])
        self.servo_rate = np.zeros(m.nu)
        self._servo_unit = None
        if self.ik is not None:
            self.ik.close()  # the previous reset's solver (possibly on the other gender's simulator)
        self.ik = None if robot.placement == 'mobile' else SiteIK(m, self.sim.data, self.ee_site, robot.joint_ids)

    # ------------------------------------------------------------------ robot tasks: reset
    def human_tremor_spec(self):
        """(joints, half range in rad) of the person's tremor draw (upstream ``Human.init``): one
        value per controllable joint, +-10 degrees. ScratchItch: the 10 right arm joints."""
        return len(self.make_human().live_joints), np.deg2rad(10)

    def _sample_human(self):
        """Draws of build_assistive_env / Human.init / create_human, in the reference's order."""
        rng = self.np_random
        floor_friction = rng.uniform(0.025, 0.5)
        gender = rng.choice(['male', 'female'])
        impairment = rng.choice(list(self.HUMAN_IMPAIRMENTS))
        limit_scale = 1.0 if impairment != 'limits' else rng.uniform(0.5, 1.0)
        strength = 1.0 if impairment != 'weakness' else rng.uniform(0.25, 1.0)
        n_human_joints, tremor_range = self.human_tremor_spec()
        tremors = np.zeros(n_human_joints) if impairment != 'tremor' else rng.uniform(-tremor_range, tremor_range, size=n_human_joints)
        value = rng.uniform(0.4, 0.8)  # skin colour: HSV value of (0.8, 0.6, 0.4)
        return dict(floor_friction=float(floor_friction), gender=str(gender), impairment=str(impairment),
                    limit_scale=float(limit_scale), strength=float(strength), tremors=tremors, skin_value=float(value))

    def model_variant(self, draws: dict) -> Optional[str]:
        """Which of the task's models this reset's draws need (:meth:`compiled_model`)."""
        return None

    def pose_human(self, draws: dict):
        """The seated pose of this reset (upstream ``setup_joints``)."""
        self.human.setup_joints(draws['limit_scale'], self.impairment, draws['tremors'])

    def reset_assistive_env(self, options=None) -> dict:
        """The start of a robot task's reset (upstream ``build_assistive_env`` and
        ``setup_joints``): draw the person, take the gender's model, set the floor's friction and
        the skin colour, seat the person. Returns the draws. ``options['human_draws']`` replaces
        some of them."""
        draws = self._sample_human()
        if options and 'human_draws' in options:
            # parity tests replay a reference reset's human draws (the RNGs differ); the draws
            # above are still made so the rest of the reset uses the same random stream
            draws.update(options['human_draws'])
            draws['tremors'] = np.asarray(draws['tremors'], dtype=np.float64)
        self.gender, self.impairment = draws['gender'], draws['impairment']
        self.human_draws = draws
        self.sim = self._simulator(self.gender, self.model_variant(draws))
        self._resolve_ids()
        self.sim.reset()
        m, d = self.sim.model, self.sim.data
        m.geom_friction[self.floor_geom, 0] = draws['floor_friction']
        self.robot.set_floor_friction(draws['floor_friction'])
        h, s, _ = colorsys.rgb_to_hsv(0.8, 0.6, 0.4)
        self.human.set_skin_colour(colorsys.hsv_to_rgb(h, s, draws['skin_value']))

        # seated human (Human.init + setup_joints): limits scaled, pose clipped, right arm live
        self.pose_human(draws)
        mujoco.mj_kinematics(m, d)
        return draws

    # ------------------------------------------------------------------ robot tasks: initial pose
    def _initial_pose_clearance(self, q):
        """Collision test for an initial pose. ``None``: the pose is never used. Otherwise the
        whole robot's and tool's clearance from the person, up to ``human_clearance`` (negative:
        penetration depth), for :meth:`_initial_pose`'s ranking.

        Never used: the moving arm (links 3-7, gripper) or the tool within ``human_clearance``
        (5 cm, the fork's card #44 rule) of the person, or any part of the robot or tool
        touching the furniture. The clearance includes the mount, base, link 1 and link 2
        (``Jaco.mount_bodies``); above 0 the robot is clear of the person, upstream's own test
        (``get_closest_points(human, distance=0)`` on every robot link). Needs the kinematics
        of ``q`` (the IK solver leaves them)."""
        if self.sim.min_distance(self.robot_moving_geoms + self.tool_geoms, self.human_geoms,
                                 self.human_clearance) < self.human_clearance:
            return None
        if self.sim.min_distance(self.robot_geoms + self.tool_geoms, self.furniture_geoms, 1e-3) <= 0.0:
            return None
        if self._robot_self_penetration():
            return None
        # the moving arm keeps >= human_clearance here, so this is the whole robot's clearance up to it
        return self.sim.min_distance(self.robot_mount_geoms, self.human_geoms, self.human_clearance)

    def _initial_pose(self, target_pos, target_quat):
        """The ranked IK restarts (:meth:`agents.robot.Robot.ik_random_restarts`) with this env's
        clearance test."""
        return self.robot.ik_random_restarts(self.np_random, self.ik, target_pos, target_quat,
                                             self._initial_pose_clearance, self.human_clearance,
                                             self.ik_max_restarts, self.ik_success_threshold)

    def init_robot_pose(self, target_ee_pos, target_ee_quat, goals, n_start: int = 1, right_side: bool = True):
        """Upstream ``init_robot_pose``: put the robot at its start pose, by its ``placement``.
        ``goals`` are the (position, quaternion or None) the base search should reach, the first
        being the start pose of the end effector (used by ``toc`` robots). The first ``n_start`` of them
        are upstream's ``start_pos_orient``: a base pose that misses one does not count. ``right_side``
        False (Dressing): the TOC search stands the robot at the person's left, as upstream's."""
        d = self.sim.data
        self.init_pose_samples = 1
        self.toc_goals_reached = None
        if self.robot.placement == 'wheelchair':
            self.ik_success, q, self.ik_restarts = self._initial_pose(target_ee_pos, target_ee_quat)
            if q is None:
                # Every restart's solution touched the wheelchair or brought the moving arm or the
                # tool within human_clearance of the person. Not expected: on the 125 targets of
                # seeds 0-999 the arm cannot reach, 98-100 of 100 restart solutions pass this test
                # (card #67 run 4).
                raise InitialPoseError('reset: no initial arm pose out of %d IK restarts keeps %.2f m from the '
                                       'person and clear of the wheelchair (target %s)'
                                       % (self.ik_max_restarts, self.human_clearance, np.round(target_ee_pos, 4)))
            d.qpos[self.robot_qadr] = q
        elif self.robot.placement == 'toc':
            self.init_pose_samples, self.toc_goals_reached, attempts = self.robot.toc_initial_pose(
                self.np_random, self.task, self.ik, goals, self._initial_pose_clearance,
                self.init_pose_max_samples, self.human_clearance, n_start, right_side)
            self.ik_success, self.ik_restarts = True, attempts
        else:
            self.init_pose_samples = self.robot.mobile_initial_pose(
                self.np_random, self.task, self._initial_pose_clearance, self.init_pose_max_samples,
                self.human_clearance)
            # no IK runs for a mobile robot (upstream init_robot_pose, mobile branch), so reset's
            # info reports ik_success None; mobile_reach checks the reach apart (card #68 review,
            # finding 2)
            self.ik_success, self.ik_restarts = None, 0
        mujoco.mj_kinematics(self.sim.model, d)
        # clearance of the whole robot and tool, mount included (see Robot.ik_random_restarts);
        # reset_info reports it
        self.init_human_clearance = self.sim.min_distance(self.robot_geoms + self.tool_geoms, self.human_geoms, 1.0)

    def hold_initial_pose(self):
        """Zero velocity and servo targets at the initial pose (each driven joint's own angle)."""
        m, d = self.sim.model, self.sim.data
        d.qvel[:] = 0
        d.ctrl[self.robot_actuators] = d.qpos[m.jnt_qposadr[m.actuator_trnid[self.robot_actuators, 0]]]

    def start_servos(self, strength: float):
        """Set the episode's servos and compute the state's forces (``forward``)."""
        if self.servo_rule == 'coupled':
            # the servo rows are part of the state's constraint solve: set them before forward()
            self._set_episode_servos(strength)
        self.sim.forward()
        if self.servo_rule != 'coupled':
            self._set_episode_servos(strength)   # card #85's order, kept for its numbers
        self.refresh_servo_damping()

    def reset_info(self, draws: dict) -> dict:
        base_pos, base_quat = self.robot_base_frame()
        return {'gender': self.gender, 'impairment': self.impairment, 'limit_scale': float(draws['limit_scale']),
                'strength': float(draws['strength']), 'human_clearance': float(self.init_human_clearance),
                # None for the mobile Stretch: no IK runs at its reset (see mobile_reach)
                'ik_success': None if self.ik_success is None else bool(self.ik_success),
                'ik_restarts': int(self.ik_restarts),
                'init_pose_samples': int(self.init_pose_samples),
                'toc_goals_reached': self.toc_goals_reached,
                'robot_base_pos': base_pos, 'robot_base_quat': wxyz_to_xyzw(base_quat)}

    def robot_servo_settings(self):
        """(rate, force limit) of the robot's servos: upstream's gains and forces, with the task's
        ``motor_gains`` and Bullet's behaviour under ``numSubSteps`` (see :attr:`BULLET_SUBSTEPS`). A
        robot with duplicated actions (the Stretch) keeps its own gains, as upstream's ``take_step``
        passes them instead of ``motor_gains``."""
        rate = self.robot.servo_rate
        if self.MOTOR_GAIN is not None and not self.robot.duplicates_actions:
            rate = np.full_like(rate, self.MOTOR_GAIN / self.robot.pybullet_timestep)
        n = self.BULLET_SUBSTEPS
        return rate * n, self.robot.servo_force_limit * n

    def human_servo_settings(self, strength: float):
        """(rate, force limit) of the person's servos: as ``setup_joints``, or a tremor person as
        ``take_step`` drives them (gain 0.05 or the task's, force 1)."""
        n = self.BULLET_SUBSTEPS
        if self.impairment == 'tremor':
            gain = HUMAN_TREMOR_GAIN if self.MOTOR_GAIN is None else self.MOTOR_GAIN
            force = HUMAN_TREMOR_FORCE
        else:
            gain, force = HUMAN_REACTIVE_GAIN, HUMAN_REACTIVE_FORCE * strength
        return gain / self.robot.pybullet_timestep * n, force * n

    def _set_episode_servos(self, strength):
        """Servos: robot as upstream's Robot (gain 0.05, force 1; the Stretch's own lists); human as
        setup_joints, or a tremor human as take_step drives it (gain 0.05, force 1, targets in
        update_human_targets). A robot with gravity (the Stretch) gets card #68's gravity feedforward
        under the ``independent`` rule only: a ``coupled`` servo is a velocity constraint that supplies
        the holding force itself, up to its limit, as Bullet's motor does."""
        self.set_servo_gains(self.robot_actuators, *self.robot_servo_settings())
        if not self.robot.gravcomp and self.servo_rule != 'coupled':
            self.robot.servo_gravity_feedforward()
        self.set_servo_gains(self.human_actuators, *self.human_servo_settings(strength))

    # ------------------------------------------------------------------ robot queries (agents/robot.py)
    def robot_base_frame(self):
        """PyBullet's robot base pose, (w, x, y, z): the observation frame."""
        return self.robot.base_pose()

    def _robot_self_penetration(self) -> bool:
        return self.robot.self_penetration()

    def mobile_reach(self, goal_pos, *args, **kwargs):
        """The Stretch's reach check (:meth:`agents.stretch.Stretch.mobile_reach`). The number of starts is whatever
        ``self.REACH_STARTS`` reads, as at ``25cab20`` where it was a class attribute of the env: the robot's value
        (through :class:`_RobotField`, which an instance assignment also writes), or the value of a class-level override in
        an env subclass, which replaces the view on that subclass and is the env's own (card #118, Codex round 5).

        A class-level value that differs from the robot's is lent to the robot for this one call (the robot's own
        ``mobile_reach`` reads ``self.REACH_STARTS``) and the robot is put back as it was, also when the call raises. The
        call itself stays ``robot.mobile_reach(goal_pos, *args, **kwargs)``: a robot subclass that overrides
        ``mobile_reach`` with the signature it had before round 5 (no ``starts``) keeps working, with or without a
        class-level override (Codex round 6). ``starts=`` stays a keyword for a caller that wants it explicitly. ``REACH_STARTS`` is
        written as a plain attribute of the robot: a robot subclass that makes it a read-only property or a slot is not supported."""
        robot = self.robot
        if not robot.mobile:
            raise ValueError('mobile_reach is for a mobile robot')
        starts = self.REACH_STARTS
        if starts == robot.REACH_STARTS:
            return robot.mobile_reach(goal_pos, *args, **kwargs)
        own = vars(robot).get('REACH_STARTS', _NOT_SET)
        robot.REACH_STARTS = starts
        try:
            return robot.mobile_reach(goal_pos, *args, **kwargs)
        finally:
            if own is _NOT_SET:
                del robot.REACH_STARTS
            else:
                robot.REACH_STARTS = own

    # ------------------------------------------------------------------ rendering (card #82)
    def _init_rendering(self, render_mode: Optional[str], width: int, height: int):
        """``render_mode`` None (no rendering, the default), ``'rgb_array'`` (offscreen frames of
        ``height`` x ``width`` from the reference's camera) or ``'human'`` (MuJoCo's passive
        viewer, drawn by the task after every reset and step, real time). See core/render.py."""
        if render_mode is not None and render_mode not in RENDER_MODES:
            raise ValueError('render_mode must be None or one of %s, got %r' % (RENDER_MODES, render_mode))
        self.render_mode = render_mode
        self.metadata = dict(self.metadata, render_fps=int(round(1.0 / self.control_dt)))
        self._frames = FrameRenderer(width, height) if render_mode == 'rgb_array' else None
        self._viewer = InteractiveViewer(self.control_dt) if render_mode == 'human' else None

    def render(self):
        """``rgb_array``: an ``(height, width, 3)`` uint8 frame of the current state. ``human``:
        draws the viewer (the task already does after every reset and step) and returns None.
        None: warns and returns None, as Gymnasium envs do."""
        if self.render_mode is None:
            gym.logger.warn('render() called with render_mode None; pass render_mode="rgb_array" or '
                            '"human" to gym.make')
            return None
        if self._closed:
            raise RuntimeError('environment is closed')
        if self.sim is None:
            raise RuntimeError('call reset() before render()')
        if self.render_mode == 'rgb_array':
            return self._frames.render(self.sim.model, self.sim.data)
        self._viewer.sync(self.sim.model, self.sim.data)
        return None

    def render_human(self):
        """For tasks, at the end of reset() and step(): draw the viewer in human mode."""
        if self.render_mode == 'human':
            self.render()

    @property
    def viewer_closed(self) -> bool:
        """True once the user has closed the human-mode viewer window (it is not reopened)."""
        return self._viewer is not None and self._viewer.closed_by_user

    def close(self):
        """Release every simulator and everything else that refers to their model and data
        (the IK solver: the env holds one, for the current simulator; a task closes the
        previous one when it makes a new one). Idempotent; the env cannot be reset afterwards."""
        for renderer in (getattr(self, '_frames', None), getattr(self, '_viewer', None)):
            if renderer is not None:
                renderer.close()  # renderers and the viewer hold the models; release them first
        if self.ik is not None:
            self.ik.close()
        self.ik = None
        agents = [self.robot, self.human, self.furniture] + (list(self.tools()) if self.tool is not None else [])
        for agent in agents:
            if isinstance(agent, Agent):
                agent.close()  # drops the agent's references to the model and data
        for sim in self._sims.values():
            sim.close()
        self._sims = {}
        self.sim = None
        self._closed = True

    # ------------------------------------------------------------------ robot state (set by _resolve_ids)
    robot_qadr: np.ndarray          # the joint each action moves
    robot_actuators: np.ndarray     # the robot's servos, one per driven joint (more than actions on the Stretch)
    servo_ids: np.ndarray       # every position servo of the scene (set by the task)
    servo_dofs: np.ndarray      # the dof each one drives
    servo_rate: np.ndarray      # per actuator id: Bullet's positionGain / timestep
    robot_lower: np.ndarray
    robot_upper: np.ndarray

    def robot_joint_angles(self) -> np.ndarray:
        return self.sim.data.qpos[self.robot_qadr].copy()
