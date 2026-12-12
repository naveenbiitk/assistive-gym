"""Envs with the human alone (card #69): upstream ``HumanTesting`` and the set-ups behind it.

:class:`HumanSceneEnv` puts the full human (``envs/human_creation.py``) in one of the set-ups of
``envs/human_setups.py`` (standing, seated in the wheelchair, lying on the bed) and steps it as upstream's
``AssistiveEnv.take_step`` steps a human agent. It has no robot and no task reward; tests and the
card #69 checks use it, and tasks with a robot reuse its pieces (:class:`HumanController`,
``SeatedPoser``, :class:`BedSettler`).

:class:`HumanTestingEnv` is upstream ``human_testing.py`` (``HumanTesting-v1``): a controllable
human, both arms (20 joints), impairment ``none``, random gender, standing with a fixed base,
``take_step(action, gains=0.05, forces=1.0)``, an empty observation and reward 0. Registered as
``assistive_mujoco/HumanTesting-v0``.

Reset, in upstream's draw order (``build_assistive_env`` then the task's reset):

1. the floor's friction, ``uniform(0.025, 0.5)``;
2. the human's draws (``Human.init``, ``create_human``'s skin colour; :func:`draw_human`);
3. lying only: the 41 joint offsets before the settle (``bed_bathing.py:127``).
"""
import copy
from typing import Dict, Optional, Sequence

import numpy as np
import mujoco
from gymnasium import spaces

from ..core.sim import Simulator, geoms_of_bodies, subtree_body_ids
from . import human_creation as human_mod
from . import human_setups as setups
from .agents.human import (HumanController, MOTOR_FORCE, MOTOR_GAIN, draw_human, group_joints,
                           joint_index_by_name, live_joints)
from .env import AssistiveMujocoEnv
from .human_creation import BodySize

# compiled scene models, keyed by everything that changes the model; every env deep-copies its own
_SCENE_CACHE: Dict[tuple, mujoco.MjModel] = {}


class _NoRobot:
    """Upstream ``HumanTesting`` has ``robot=None``; the base class needs an object with these."""
    name = 'none'
    arm_joints = ()
    action_multiplier = 1.0


class HumanSceneEnv(AssistiveMujocoEnv):
    """The human alone in a set-up. Parameters are upstream's:

    * ``setup``: 'standing' (``HumanTesting``), 'seated' (wheelchair tasks), 'lying' (bed tasks);
    * ``controllable_joints``: upstream's ``controllable_joint_indices`` by name (default the right arm);
    * ``controllable``: the human takes actions; ``control``: 'position' (upstream) or 'torque';
    * ``gender``, ``human_impairment`` ('random', 'no_tremor', or one), ``size`` (:class:`BodySize`);
    * ``pose``: start angles before clipping (default: ScratchItch's seated pose when seated, else 0);
    * ``reactive_force``, ``reactive_gain``: ``setup_joints``' reactive servos (None: no servo);
    * ``motor_gain``, ``motor_force``: the human's ``motor_gains`` / ``motor_forces`` for ``take_step``;
    * ``use_static_joints``: ``setup_joints``' flag (joints outside the controllable ones static).
    """

    def __init__(self, setup: str = 'seated', controllable_joints: Sequence[str] = group_joints('right_arm'),
                 controllable: bool = False, control: str = HumanController.POSITION, gender: str = 'random',
                 human_impairment: str = 'random', size: Optional[BodySize] = None,
                 pose: Optional[Dict[str, float]] = None, reactive_force: Optional[float] = None,
                 reactive_gain: float = 0.05, motor_gain: float = MOTOR_GAIN, motor_force: float = MOTOR_FORCE,
                 use_static_joints: bool = True, task: str = 'human_testing', **kwargs):
        if setup not in setups.SETUPS:
            raise ValueError('setup must be one of %s, got %r' % (setups.SETUPS, setup))
        if control not in (HumanController.POSITION, HumanController.TORQUE):
            raise ValueError("control must be 'position' or 'torque', got %r" % (control,))
        super().__init__(robot=_NoRobot(), task=task, obs_robot_len=0, **kwargs)
        self.setup = setup
        self.controllable_joints = tuple(controllable_joints)
        idx = joint_index_by_name()
        self.controllable_indices = [idx[j] for j in self.controllable_joints]
        self.controllable = bool(controllable)
        self.control = control
        self.gender_arg = gender
        self.impairment_arg = human_impairment
        self.size = size if size is not None else BodySize()
        self.pose = setups.default_pose(setup) if pose is None else dict(pose)
        self.reactive_force = reactive_force
        self.reactive_gain = float(reactive_gain)
        self.motor_gain = float(motor_gain)
        self.motor_force = float(motor_force)
        self.use_static_joints = bool(use_static_joints)
        n = len(self.controllable_joints) if self.controllable else 0
        self.action_human_len = n
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(n,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1e9, high=1e9, shape=(0,), dtype=np.float32)
        self.human: Optional[HumanController] = None
        self.poser = None
        self.draws = None
        self.live = ()
        self._parts: Dict[tuple, dict] = {}
        self._settlers: Dict[str, setups.BedSettler] = {}
        self.settled = None
        self.total_force_on_human = 0.0

    # ------------------------------------------------------------------ models
    def _scene_key(self, gender: str, live: tuple) -> tuple:
        return (self.setup, gender, self.size.key(gender), live, tuple(sorted(self.pose.items())),
                self.time_step, self.gravity)

    def _scene_simulator(self, gender: str, live: tuple) -> Simulator:
        if self._closed:
            raise RuntimeError('environment is closed')
        key = (gender, live)
        if key not in self._sims:
            ckey = self._scene_key(gender, live)
            if ckey not in _SCENE_CACHE:
                _SCENE_CACHE[ckey] = setups.build_scene(self.setup, gender, live, size=self.size, pose=self.pose,
                                                        timestep=self.time_step, gravity=self.gravity)
            self._sims[key] = Simulator(copy.deepcopy(_SCENE_CACHE[ckey]), self.time_step, (0.0, 0.0, self.gravity),
                                        self.n_substeps)
        return self._sims[key]

    def _resolve(self, gender: str, live: tuple):
        key = (gender, live)
        if key not in self._parts:
            m = self.sim.model
            name2id = lambda t, n: mujoco.mj_name2id(m, t, n)
            human_root = name2id(mujoco.mjtObj.mjOBJ_BODY, human_mod.PREFIX + 'chest')
            human_bodies = subtree_body_ids(m, human_root)
            ctrl = HumanController(m, self.controllable_joints if live else (), self.controllable and bool(live),
                                   self.control)
            self._parts[key] = dict(
                poser=human_mod.SeatedPoser(gender, m, live, pose=self.pose, size=self.size),
                controller=ctrl,
                human_bodies=human_bodies,
                human_geoms=geoms_of_bodies(m, human_bodies),
                human_visual_geoms=geoms_of_bodies(m, human_bodies, collision_only=False),
                floor_geom=name2id(mujoco.mjtObj.mjOBJ_GEOM, 'floor'),
            )
        p = self._parts[key]
        self.poser, self.human = p['poser'], p['controller']
        self.human_bodies, self.human_geoms = p['human_bodies'], p['human_geoms']
        self.human_visual_geoms, self.floor_geom = p['human_visual_geoms'], p['floor_geom']

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        rng = self.np_random
        floor_friction = rng.uniform(0.025, 0.5)
        draws = draw_human(rng, self.controllable_indices, self.gender_arg, self.impairment_arg)
        if options and 'human_draws' in options:
            for k, v in options['human_draws'].items():
                setattr(draws, k, np.asarray(v, dtype=np.float64) if k == 'tremors' else v)
        self.draws = draws
        if self.human is not None:
            self.human.detach()
        self.live = live_joints(self.controllable_joints, draws.impairment, self.controllable, self.reactive_force,
                                self.use_static_joints)
        if any(j not in self.controllable_joints for j in self.live):
            raise NotImplementedError('use_static_joints=False keeps every joint live; this env keeps only the '
                                      'controllable joints live (the bed settle has its own model)')
        self.sim = self._scene_simulator(draws.gender, self.live)
        self._resolve(draws.gender, self.live)
        self.sim.reset()
        m, d = self.sim.model, self.sim.data
        m.geom_friction[self.floor_geom, 0] = floor_friction
        rgb = draws.skin_rgb()
        for g in self.human_visual_geoms:
            m.geom_rgba[g, :3] = rgb

        ls = draws.limit_scale
        self.settled = None
        if self.setup == 'seated':
            q_live = self.poser.apply(ls)
            q_all = np.clip(self.poser.ref_joint_value, *self.poser.joint_ranges(ls).T)
        elif self.setup == 'standing':
            rng_all = self.poser.joint_ranges(ls)
            q = np.clip(self.poser.configuration(self.pose), rng_all[:, 0], rng_all[:, 1])
            height = setups.standing_root_height(self.poser, q)
            q_live = self.poser.apply_configuration(q, ls, root_pos=(0.0, 0.0, height), root_quat=(1.0, 0.0, 0.0, 0.0))
            q_all = q
        else:
            noise = setups.draw_settle_noise(rng)
            if draws.gender not in self._settlers:
                self._settlers[draws.gender] = setups.BedSettler(draws.gender, self.size, self.time_step)
            settler = self._settlers[draws.gender]
            self.settled = settler.settle(noise, ls)
            q = settler.ordered(self.settled.q, self.poser.ref)
            q_live = self.poser.apply_configuration(q, ls, root_pos=self.settled.root_pos,
                                                    root_quat=self.settled.root_quat)
            q_all = q
        mujoco.mj_kinematics(m, d)
        if self.live:
            # the poser's angles come in upstream index order (``self.live``); the controller keeps the
            # caller's order of ``controllable_joints``, so match them by joint name
            by_name = dict(zip(self.live, q_live))
            q_live = np.array([by_name[j] for j in self.human.controllable_joints])
            # every joint's angle by name: the welded ones of the arm enter the realistic-limit classifier
            fixed = {self.poser.ref.joint(i).name: float(q_all[i]) for i in range(self.poser.ref.njnt)}
            self.human.reset(self.sim, draws, q_live, reactive_force=self.reactive_force,
                             reactive_gain=self.reactive_gain, motor_gain=self.motor_gain, motor_force=self.motor_force,
                             fixed_angles=fixed)
            torque = self.control == HumanController.TORQUE and self.controllable
            self.servo_ids = np.array([] if torque else self.human.actuator_ids, dtype=int)
        else:
            self.servo_ids = np.array([], dtype=int)
        self.servo_dofs = np.array([m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in self.servo_ids], dtype=int)
        self.servo_rate = np.zeros(m.nu)
        self._servo_unit = None
        if len(self.servo_ids):
            # upstream's motors on the live joints under either servo rule (card #102): without this the
            # coupled rule would leave the actuators at their build-time placeholder gains
            self.set_servo_gains(self.servo_ids, self.human.servo_rates, self.human.force_limit)
        d.qvel[:] = 0.0
        self.sim.forward()
        self.refresh_servo_damping()
        self.total_force_on_human = self.force_on_human()
        self.render_human()
        return self._get_obs(), self._info()

    # ------------------------------------------------------------------ step
    def step(self, action):
        if self.sim is None:
            raise RuntimeError('call reset() before step()')
        self.iteration += 1
        if self.live:
            self.human.apply_action(action if self.controllable else None, self.iteration)
        elif self.action_human_len:
            raise RuntimeError('the human has no live joints in this episode')
        self.refresh_servo_damping()
        self.sim.step()
        self.total_force_on_human = self.force_on_human()
        self.render_human()
        return self._get_obs(), 0.0, False, False, self._info()

    def force_on_human(self) -> float:
        """Sum of the normal forces of every contact that involves the human (furniture, floor and
        self-contact; a self-contact counts once), at the current state."""
        human = set(self.human_geoms)
        total = 0.0
        f = np.zeros(6)
        m, d = self.sim.model, self.sim.data
        for i in range(d.ncon):
            c = d.contact[i]
            if c.efc_address < 0 or (c.geom1 not in human and c.geom2 not in human):
                continue
            mujoco.mj_contactForce(m, d, i, f)
            total += f[0]
        return float(total)

    def _get_obs(self):
        return np.zeros(0, dtype=np.float32)   # upstream HumanTesting: []

    def _info(self) -> dict:
        d = self.draws
        info = {'gender': d.gender, 'impairment': d.impairment, 'limit_scale': d.limit_scale,
                'strength': d.strength, 'total_force_on_human': self.total_force_on_human, 'live_joints': self.live}
        if self.settled is not None:
            info['settled_max_joint_speed'] = self.settled.max_joint_speed
        return info

    def close(self):
        for s in self._settlers.values():
            s.close()
        self._settlers = {}
        self.human = None
        self.poser = None
        for p in self._parts.values():
            p['poser'].close()
        self._parts = {}
        super().close()


class HumanTestingEnv(HumanSceneEnv):
    """Upstream ``HumanTestingEnv`` (``human_testing.py``, ``HumanTesting-v1``)."""

    def __init__(self, control: str = HumanController.POSITION, **kwargs):
        super().__init__(setup='standing', controllable_joints=group_joints('right_arm', 'left_arm'), controllable=True,
                         control=control, gender='random', human_impairment='none', motor_gain=0.05, motor_force=1.0,
                         **kwargs)
