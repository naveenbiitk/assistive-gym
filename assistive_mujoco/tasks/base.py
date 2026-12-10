"""Base class of the MuJoCo tasks: seeding, control, human preferences, lifetime.

Mirrors ``assistive_gym/envs/env.py`` (``AssistiveEnv``) where the reference's
behaviour defines the task: the action meaning (``take_step``), the human-preference
reward (``human_preferences``) and the config weights. Physics goes through
:class:`assistive_mujoco.core.sim.Simulator` only.
"""
import configparser
import copy
import os
from typing import Dict, Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

from ..core.render import DEFAULT_HEIGHT, DEFAULT_WIDTH, RENDER_MODES, FrameRenderer, InteractiveViewer
from ..core.sim import Simulator

CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config.ini')

# compiled models, one per (task class, gender); every env works on its own deep copy
_MODEL_CACHE: Dict[tuple, mujoco.MjModel] = {}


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

    def __init__(self, robot, task: str, obs_robot_len: int, time_step: float = TIME_STEP,
                 n_substeps: int = N_SUBSTEPS, gravity: float = GRAVITY, render_mode: Optional[str] = None,
                 width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT, servo_rule: Optional[str] = None):
        super().__init__()
        self.servo_rule = self.SERVO_RULE if servo_rule is None else servo_rule
        if self.servo_rule not in self.SERVO_RULES:
            raise ValueError('servo_rule must be one of %s, got %r' % (self.SERVO_RULES, servo_rule))
        self.robot = robot
        self.task = task
        self.time_step = float(time_step)
        self.n_substeps = int(n_substeps)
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

        self._sims: Dict[str, Simulator] = {}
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
    def build_model(cls, gender: str) -> mujoco.MjModel:
        raise NotImplementedError

    @classmethod
    def compiled_model(cls, gender: str) -> mujoco.MjModel:
        key = (cls.__module__, cls.__qualname__, gender)
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = cls.build_model(gender)
        return _MODEL_CACHE[key]

    def _simulator(self, gender: str) -> Simulator:
        if self._closed:
            raise RuntimeError('environment is closed')
        if gender not in self._sims:
            model = copy.deepcopy(self.compiled_model(gender))
            self._sims[gender] = Simulator(model, self.time_step, (0.0, 0.0, self.gravity), self.n_substeps)
        return self._sims[gender]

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
        a = np.clip(a, self.action_space.low, self.action_space.high) * self.ACTION_SCALE * self.robot.action_scale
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
        # one target per servo: upstream repeats an action's target over its joints
        # (Robot.action_duplication: the Stretch's arm drives 4 telescoping joints)
        self.sim.data.ctrl[self.robot_actuators] = np.repeat(q, self.robot.duplication)
        self.update_human_targets()
        self.refresh_servo_damping()
        self.sim.step()
        return q

    def update_human_targets(self):
        """Hook for tasks whose human moves (upstream's tremor targets); called before each control step."""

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
                          food_hit_human_reward=0, food_mouth_velocities=(), dressing_forces=((),)):
        """Reference ``AssistiveEnv.human_preferences`` for the tasks ported so far
        (arm manipulation's pressure terms come with card #71)."""
        reward_velocity = -end_effector_velocity
        reward_high_target_forces = 0 if tool_force_at_target < 10 else -tool_force_at_target
        reward_force_nontarget = -(total_force_on_human - tool_force_at_target)
        if self.task in ('feeding', 'drinking'):
            reward_force_nontarget = -total_force_on_human
        reward_food_hit_human = food_hit_human_reward
        reward_food_velocities = 0 if len(food_mouth_velocities) == 0 else -np.sum(food_mouth_velocities)
        reward_dressing_force = -np.sum(np.linalg.norm(np.asarray(dressing_forces, dtype=np.float64), axis=-1))
        return (self.C_v * reward_velocity + self.C_f * reward_force_nontarget + self.C_hf * reward_high_target_forces
                + self.C_fd * reward_food_hit_human + self.C_fdv * reward_food_velocities + self.C_d * reward_dressing_force)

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
        for sim in self._sims.values():
            sim.close()
        self._sims = {}
        self.sim = None
        self._closed = True

    # ------------------------------------------------------------------ robot state (set by subclasses)
    robot_qadr: np.ndarray          # the joint each action moves
    robot_actuators: np.ndarray     # the robot's servos, one per driven joint (more than actions on the Stretch)
    servo_ids: np.ndarray       # every position servo of the scene (set by the task)
    servo_dofs: np.ndarray      # the dof each one drives
    servo_rate: np.ndarray      # per actuator id: Bullet's positionGain / timestep
    robot_lower: np.ndarray
    robot_upper: np.ndarray

    def robot_joint_angles(self) -> np.ndarray:
        return self.sim.data.qpos[self.robot_qadr].copy()
