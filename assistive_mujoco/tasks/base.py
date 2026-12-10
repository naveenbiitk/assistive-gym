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

    # Physics. The reference steps PyBullet at 0.02 s, 5 substeps per action (0.1 s per
    # env step). MuJoCo's soft contacts need a finer step, so the same 0.1 s control
    # period is 20 substeps of 0.005 s.
    TIME_STEP = 0.005
    N_SUBSTEPS = 20
    GRAVITY = -9.81
    # Action meaning (reference take_step): clip to [-1, 1], scale by 0.05 (and the robot's
    # action_multiplier), add that delta to the measured joint angles ACTION_REPEAT times
    # (the reference's frame_skip), zeroing a joint's delta when it would leave its limits.
    ACTION_SCALE = 0.05
    ACTION_REPEAT = 5
    EPISODE_STEPS = 200

    def __init__(self, robot, task: str, obs_robot_len: int, time_step: float = TIME_STEP,
                 n_substeps: int = N_SUBSTEPS, gravity: float = GRAVITY, render_mode: Optional[str] = None,
                 width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT):
        super().__init__()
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
        a = np.clip(a, self.action_space.low, self.action_space.high) * self.ACTION_SCALE * self.robot.action_multiplier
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
        self.sim.step(ctrl=q)
        return q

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
    robot_qadr: np.ndarray
    robot_lower: np.ndarray
    robot_upper: np.ndarray

    def robot_joint_angles(self) -> np.ndarray:
        return self.sim.data.qpos[self.robot_qadr].copy()
