"""What BedBathing and ArmManipulation share (card #71): a person lying on the bed.

Port of what upstream Assistive Gym's ``envs/bed_bathing.py`` and ``envs/arm_manipulation.py``
(``fb799c3``) have in common; ``envs/bed_bathing.py`` and ``envs/arm_manipulation.py`` hold what
differs. Kept from the reference, in its reset order:

* the person (``Human.init``: gender, impairment, ...) is let go above the bed with every joint at
  ``uniform(-0.1, 0.1)`` and settles for 2 s at gravity -1 (:class:`~.human_setups.BedSettler`, on
  its own model); the settled pose is then welded, except the right arm where the task keeps it live;
* the robot: **no wheelchair**; a wheelchair-mounted arm (Jaco, Panda) is placed by the same TOC
  base search as the others (``init_robot_pose(wheelchair_enabled=False)``) and gets a nightstand
  next to its base; the mobile Stretch draws a base pose;
* gravity: the world's -9.81; robot (but the Stretch) and tools weightless; the person's per-body
  gravity is the task's.
"""
import contextlib
from typing import Optional

import numpy as np
import mujoco

from ..core import contact, scene
from ..core.ik import SiteIK
from ..core.transforms import quat_from_euler
from .agents.furniture import Bed, Nightstand
from .agents.human import Human
from .agents.robot import TOC_BASE_ORIGIN
from .env import AssistiveMujocoEnv
from .human_creation import add_human, body_name
from .human_params import RIGHT_ARM_JOINTS
from .human_setups import BedSettler, draw_settle_noise, human_gravcomp

LIVE_ARM = 'right_arm_live'            # the model variant with the right arm's ten joints live
PARKED = (-5.0, -5.0, 0.0)             # where the nightstand waits until the robot is placed


class LyingHuman(Human):
    """The person on the bed. ``live_joints`` stay live; the others are welded at the settled pose."""

    def __init__(self, live_joints=()):
        super().__init__(live_joints=live_joints, pose={})

    def add_to_scene(self, spec: mujoco.MjSpec, gender: str):
        add_human(spec, gender, self.live_joints, pose={}, gravcomp=human_gravcomp('lying'))

    def lie(self, settled: dict, limit_scale: float, impairment: str, tremors: np.ndarray, angles=None):
        """Write a settled pose (``root_pos``, ``root_quat`` wxyz, ``q``: angle by joint name) into the
        model: the welded bodies, the live joints and their servo targets. ``angles``: joints the task
        then sets (``setup_joints``' ``joints_positions``). All angles are clipped to the
        ``limit_scale``-scaled limits, as upstream's ``enforce_joint_limits``."""
        d = self.sim.data
        self.impairment = impairment
        values = dict(settled['q'])
        values.update(angles or {})
        ranges = self.poser.joint_ranges(limit_scale)
        q = np.clip(self.poser.configuration(values), ranges[:, 0], ranges[:, 1])
        self.target_angles = self.poser.apply_configuration(q, limit_scale, settled['root_pos'], settled['root_quat'])
        d.qpos[self.qadr] = self.target_angles
        if impairment == 'tremor':           # upstream enforce_joint_limits after every substep
            self.sim.set_joint_clamp(self.joint_ids)
        d.ctrl[self.actuators] = self.target_angles
        self.tremors = tremors


class _ArmSolvers(list):
    """One IK solver per arm of a two-armed robot (``Robot.position_robot_toc``); ``close`` as one."""

    def close(self):
        for solver in self:
            solver.close()


class BedTaskEnv(AssistiveMujocoEnv):
    """Base of ``BedBathingEnv`` and ``ArmManipulationEnv``."""
    LYING_START_POS = (-0.15, 0.2, 0.95)   # where the person is let go
    NIGHTSTAND_POS = (-0.9, 0.7, 0.0)      # + the base search's random offset in x, y
    ARM_ALWAYS_LIVE = False                # False: the right arm is live only with a tremor
    contacts_unread = False                # True while ``reset`` reads the first observation (see ``no_contact_readings``)

    def __init__(self, **kwargs):
        robot = self.make_robot()
        super().__init__(robot=robot, task=self.task_name, obs_robot_len=self.observation_length(robot), **kwargs)
        self._humans = {None: self.make_human(None), LIVE_ARM: self.make_human(LIVE_ARM)}
        self._settlers = {}
        self.settled = None
        self.total_force_on_human = 0.0
        self.create_agents()

    @classmethod
    def observation_length(cls, robot) -> int:
        raise NotImplementedError

    # ------------------------------------------------------------------ model
    @classmethod
    def make_robot(cls):
        robot = cls.robot_class(**cls.robot_kwargs)
        if robot.placement == 'wheelchair':
            # upstream wheelchair_enabled=False: a mounted arm's base is searched like the others'
            robot.placement = 'toc'
            robot.mount_bodies = []
            # upstream loads the Jaco and the Panda with URDF_USE_SELF_COLLISION: a start pose with the arm
            # inside itself is not used (``Robot.self_penetration``; such a pose of the Jaco threw its wrist)
            robot.self_collision = True
        return robot

    @classmethod
    def make_human(cls, variant: Optional[str] = None) -> LyingHuman:
        live = variant == LIVE_ARM or cls.ARM_ALWAYS_LIVE
        return LyingHuman(RIGHT_ARM_JOINTS if live else ())

    @classmethod
    def attach_tools(cls, spec: mujoco.MjSpec, robot):
        cls.tool_class.attach_to_robot(spec, robot, cls.task_name)

    @classmethod
    def add_targets(cls, spec: mujoco.MjSpec, gender: str):
        """Hook: bodies or sites a task adds for its targets."""

    @classmethod
    def build_model(cls, gender: str, variant: Optional[str] = None) -> mujoco.MjModel:
        robot = cls.make_robot()
        spec = scene.new_world(cls.TIME_STEP, (0, 0, cls.GRAVITY), name='%s_%s_%s' % (cls.task_name, robot.name, gender))
        scene.add_floor(spec)
        spec.worldbody.add_light(pos=[0, -1, 3], dir=[0, 0.3, -1], diffuse=[0.8, 0.8, 0.8])
        Bed.add_to_scene(spec)
        if robot.wheelchair_mounted:
            Nightstand.add_to_scene(spec)
        cls.make_human(variant).add_to_scene(spec, gender)
        base_pos, base_quat = cls.robot_base_pose(robot)
        robot.add_to_scene(spec, cls.task_name, base_pos, base_quat)
        cls.attach_tools(spec, robot)
        cls.add_targets(spec, gender)
        model = spec.compile()
        robot.finalize(model)
        contact.apply(model)
        Bed.set_friction(model)
        if robot.wheelchair_mounted:
            Nightstand.set_contacts(model)
        robot.contact_settings(model)
        cls.finalize_task_model(model)
        return model

    def create_agents(self):
        self.human = self._humans[None]
        self.tool = self.tool_class()
        self.furniture = Bed()
        self.nightstand = Nightstand() if self.robot.wheelchair_mounted else None
        self.gender = None
        self.impairment = None
        self.poser = None

    def model_variant(self, draws: dict) -> Optional[str]:
        variant = LIVE_ARM if self.ARM_ALWAYS_LIVE or draws['impairment'] == 'tremor' else None
        self.human = self._humans[variant]
        return variant

    def _resolve_ids(self):
        super()._resolve_ids()
        m = self.sim.model
        if self.nightstand is not None:
            self.nightstand.bind(self.sim)
            self.nightstand_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.nightstand.n(self.nightstand.BODY))
        self.chest_geoms = {g for g in self.human_geoms
                            if m.geom_bodyid[g] == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.human.n('chest'))}
        if len(self.robot.hands) == 2:        # one solver per arm, in place of the base class's one
            self.ik.close()
            n = len(self.robot.joint_ids) // 2
            self.ik = _ArmSolvers(SiteIK(m, self.sim.data, self.robot.ee_sites[i], self.robot.joint_ids[i * n:(i + 1) * n])
                                  for i in range(2))

    # ------------------------------------------------------------------ reset
    def human_tremor_spec(self):
        return len(RIGHT_ARM_JOINTS), np.deg2rad(10)

    def _sample_human(self):
        draws = super()._sample_human()
        draws['settle_noise'] = draw_settle_noise(self.np_random)
        return draws

    def settle(self, draws: dict) -> dict:
        """The person's pose after upstream's 2 s settle on the bed (a model of its own)."""
        settler = self._settlers.get(self.gender)
        if settler is None:
            settler = self._settlers[self.gender] = BedSettler(self.gender)
        res = settler.settle(draws['settle_noise'], draws['limit_scale'], root_pos=self.LYING_START_POS)
        return dict(root_pos=res.root_pos, root_quat=res.root_quat, q=dict(zip(settler.hinge_names, res.q)))

    def joint_positions_after_settle(self) -> dict:
        """Joint angles (rad, by name) the task sets after the settle (``setup_joints``)."""
        return {}

    def pose_human(self, draws: dict):
        # ``draws['settled']`` (a test replaying upstream's pose) takes the place of the settle
        self.settled = draws['settled'] if draws.get('settled') is not None else self.settle(draws)
        tremors = draws['tremors'] if self.impairment == 'tremor' else np.zeros(len(RIGHT_ARM_JOINTS))
        self.human.lie(self.settled, draws['limit_scale'], self.impairment, tremors, self.joint_positions_after_settle())

    def after_lying(self, draws: dict):
        """Hook: what happens to the person before the robot is placed (ArmManipulation's arm)."""

    def start_goals(self):
        """(end-effector start position, its quaternion, the base search's goals); draws."""
        raise NotImplementedError

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        draws = self.reset_assistive_env(options)
        if self.nightstand is not None:
            # upstream creates the nightstand after the robot is placed; the model still has the last
            # episode's, which the falling arm could hit
            self.sim.model.body_pos[self.nightstand_id] = PARKED
        self.after_lying(draws)
        mujoco.mj_kinematics(self.sim.model, self.sim.data)
        target_pos, target_quat, goals = self.start_goals()
        self.init_robot_pose(target_pos, target_quat, goals)
        self.target_ee_pos = target_pos
        self.place_nightstand()
        falling = self.sim.data.qvel[self.human_dofadr].copy()
        self.hold_initial_pose()                          # zeroes every velocity
        self.sim.data.qvel[self.human_dofadr] = falling   # upstream's arm keeps what the fall gave it
        mujoco.mj_kinematics(self.sim.model, self.sim.data)
        self.reset_targets()
        self.start_servos(draws['strength'])
        self.render_human()
        with self.no_contact_readings():
            obs = self._get_obs()
        return obs, self.reset_info(draws)

    @contextlib.contextmanager
    def no_contact_readings(self):
        """The first observation reads no contact: its forces are 0 and nothing is wiped. Upstream's ``reset``
        ends with ``_get_obs()``, which reads the contact points of the last physics step, the settle's, before
        the robot and the tools were placed: 0 in all eleven envs and seeds 0-2 recorded (card #71). The port
        has just placed everything, and a contact of the placed state (the PR2's scooper overlapping its own
        shoulder link, 224-376 N in two seeds) would reach the policy as the first observation only."""
        self.contacts_unread = True
        try:
            yield
        finally:
            self.contacts_unread = False

    def place_nightstand(self):
        """Upstream: the nightstand goes where the base search's random offset put the mounted arm."""
        if self.nightstand is None:
            return
        base_pos, _ = self.robot.base_pose()
        offset = base_pos - TOC_BASE_ORIGIN - np.array(self.robot.toc_base_pos_offset[self.task], dtype=np.float64)
        self.sim.model.body_pos[self.nightstand_id] = np.array(self.NIGHTSTAND_POS) + [offset[0], offset[1], 0.0]
        mujoco.mj_kinematics(self.sim.model, self.sim.data)

    def reset_targets(self):
        """Hook: the task's targets for the new episode."""

    # ------------------------------------------------------------------ observation and step
    def link_position(self, link: str) -> np.ndarray:
        """World position of a link of the person (reference name, e.g. 'right_elbow', 'stomach')."""
        return self.sim.body_pose(self.link_ids[link])[0]

    def bind_links(self, links):
        m = self.sim.model
        self.link_ids = {link: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name(link)) for link in links}

    def robot_force_on_person(self) -> float:
        return float(sum(f for _, _, _, f in self.sim.contacts(self.robot_geoms, self.human_geoms)))

    def _get_obs(self):
        raise NotImplementedError

    def step_info(self, success: bool, terms: dict) -> dict:
        return {'total_force_on_human': self.total_force_on_human, 'task_success': int(success),
                'action_robot_len': self.action_robot_len, 'action_human_len': self.action_human_len,
                'obs_robot_len': self.obs_robot_len, 'obs_human_len': self.obs_human_len, 'reward_terms': terms}

    def close(self):
        for human in getattr(self, '_humans', {}).values():
            human.close()
        for settler in getattr(self, '_settlers', {}).values():
            settler.close()
        self._settlers = {}
        if getattr(self, 'nightstand', None) is not None:
            self.nightstand.close()
        super().close()
