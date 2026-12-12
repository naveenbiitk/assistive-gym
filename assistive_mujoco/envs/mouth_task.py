"""What Feeding and Drinking share (card #70): a robot brings a tool with food or water to the
mouth of a seated person who can move the head.

Port of what upstream Assistive Gym's ``envs/feeding.py`` and ``envs/drinking.py`` (``fb799c3``)
have in common; ``envs/feeding.py`` and ``envs/drinking.py`` hold what differs. Kept from the
reference:

* robot: the right arm; observation (18 + controlled joints), in the robot base frame: tool
  position and orientation quaternion x, y, z, w of its base frame (3 + 4), tool minus mouth
  target (3), arm joint angles wrapped to [-pi, pi], head position and orientation (3 + 4), the
  tool's contact force on the person (1);
* person: ``setup_joints(use_static_joints=True, reactive_force=None)``: head x, y and z are drawn
  at +-30 degrees (the neck stays 0) and every joint is welded, except with a tremor (+-20 degrees;
  neck and head joints are live) or when the person takes actions (``<Task><Robot>Human-v0``: they
  are live and driven);
* particles (``envs/agents/particles.py``): placed above the tool at the end of reset and settled
  for the task's time. Each step, in upstream's order: a particle within 3 cm of the mouth target
  is rewarded, counted and removed; one farther than 10 cm from the tool is penalised once as
  spilled (it stays in the scene); one that touches the person is penalised once;
* the human-preference reward with the food terms; episode end after 200 steps.

The person who takes actions: upstream's step takes ``{'robot', 'human'}`` and returns a
dict of observations (RLlib's multi-agent form). Here ``action_space`` is upstream's, the robot's
actions then the person's four, in one Box (``step`` also takes the dict), the observation is a
``Dict`` space with the same two keys, and the reward, which upstream gives to both, is one float.
"""
from contextlib import nullcontext
from typing import Optional

import numpy as np
import mujoco
from gymnasium import spaces

from ..core.transforms import multiply_transforms, quat_from_euler, to_frame, wxyz_to_xyzw
from .agents.furniture import Wheelchair
from .agents.human import HumanController, HumanDraws, MOTOR_FORCE, MOTOR_GAIN, Human, group_joints
from .agents.particles import Particles
from .env import AssistiveMujocoEnv
from .human_params import SITTING_POSE

HEAD_JOINTS = group_joints('head')                 # upstream human.head_joints: neck, head x, y, z
HEAD_LIVE = 'head_live'                            # the model variant with the head joints live
HEAD_ANGLE_RANGE = np.deg2rad(30)                  # joints_positions: j_head_x, y, z ~ +-30 degrees
HEAD_TREMOR_RANGE = np.deg2rad(20)                 # Human.init with the head controllable
# upstream's joints_positions here: ScratchItch's without the right shoulder
MOUTH_TASK_POSE = {k: v for k, v in SITTING_POSE.items() if k != 'j_right_shoulder_x'}
MOUTH_POS = {'male': (0.0, -0.11, 0.03), 'female': (0.0, -0.1, 0.03)}   # in the head frame
MOUTH_RADIUS = 0.03                                # m: a particle this close to the target is eaten
SPILL_DISTANCE = 0.1                               # m from the tool's surface: spilled
TARGET_BODY = 'target'


class MouthTaskEnv(AssistiveMujocoEnv):
    """Base of ``FeedingEnv`` and ``DrinkingEnv``. A subclass sets the class attributes below and
    ``particle_positions``, ``in_tool`` and ``task_reward_terms``."""
    robot_kwargs = {'arm': 'right'}       # upstream feeding_envs.py / drinking_envs.py robot_arm
    human_controllable = False
    PARTICLE_KIND: str
    PARTICLE_COUNT: int
    PARTICLES_ROTATE = True               # envs/agents/particles.py: why Drinking's do not
    FRICTIONLESS_PARTICLES = False
    MOUTH_REWARD: float
    SPILL_PENALTY: float
    EE_TARGET: tuple                      # start position of the end effector, +-5 cm
    SETTLE_STEPS: int                     # control steps of the particles' settle in reset
    SETTLE_TIME_STEP: Optional[float] = None   # physics step of that settle alone (s); None: the task's
    SOLVER: Optional[str] = None          # None: MuJoCo's Newton; 'pgs': an option for turning water, off in both tasks
    SOLVER_ITERATIONS: Optional[int] = None    # None: MuJoCo's 100 (envs/agents/particles.py says why)

    def __init__(self, **kwargs):
        robot = self.make_robot()
        super().__init__(robot=robot, task=self.task_name, obs_robot_len=18 + len(robot.obs_joints), **kwargs)
        self.create_agents()
        self.target_pos = np.zeros(3)
        self.total_force_on_human = 0.0       # as upstream reads it (see REPORTED_FORCE_SCALE)
        self.robot_force_on_human = 0.0
        self.tool_force_on_human = 0.0
        self.particles_in_play: list = []     # upstream self.foods / self.waters
        self.particles_active: list = []      # upstream foods_active: may still hit the person
        self.controller: Optional[HumanController] = None
        self._controllers = {}
        self._human_action = None
        if self.human_controllable:
            self.action_human_len = len(HEAD_JOINTS)
            self.obs_human_len = 19 + len(HEAD_JOINTS)
            n = self.action_robot_len + self.action_human_len
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(n,), dtype=np.float32)
            self.observation_space = spaces.Dict({
                'robot': spaces.Box(low=-1e9, high=1e9, shape=(self.obs_robot_len,), dtype=np.float32),
                'human': spaces.Box(low=-1e9, high=1e9, shape=(self.obs_human_len,), dtype=np.float32)})

    @property
    def REPORTED_FORCE_SCALE(self) -> float:
        """Upstream's reported contact force over the true one (``BULLET_SUBSTEPS``): observation
        and reward use upstream's reading; ``info['total_force_on_human_newtons']`` the true one."""
        return 1.0 / self.BULLET_SUBSTEPS

    # ------------------------------------------------------------------ model
    @classmethod
    def make_human(cls, live_joints=()) -> Human:
        return Human(live_joints=live_joints, pose=MOUTH_TASK_POSE)

    @classmethod
    def make_particles(cls) -> Particles:
        return Particles(cls.PARTICLE_COUNT, cls.PARTICLE_KIND, rotates=cls.PARTICLES_ROTATE,
                         frictionless=cls.FRICTIONLESS_PARTICLES)

    @classmethod
    def build_model(cls, gender: str, variant: Optional[str] = None) -> mujoco.MjModel:
        return cls.build_assistive_env(gender, cls.make_human(HEAD_JOINTS if variant == HEAD_LIVE else ()))

    @classmethod
    def add_task_objects(cls, spec: mujoco.MjSpec):
        target = spec.worldbody.add_body(name=TARGET_BODY, mocap=True)
        target.add_geom(name='target', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], rgba=[0, 1, 0, 1],
                        contype=0, conaffinity=0, group=1)
        cls.make_particles().add_to_scene(spec)

    @classmethod
    def finalize_task_model(cls, model: mujoco.MjModel):
        cls.make_particles().finalize(model)
        # Elliptic friction cone, these two tasks only (card #70). With MuJoCo's default pyramidal cone
        # a sliding contact also pushes along its normal: where the cup's convex parts met the person's
        # forearm they squeezed it from above and below with 1100 N each (the Stretch, 4900 N against
        # about 30 N upstream), and food and water were lost more readily than upstream's.
        model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        if cls.SOLVER is not None:
            model.opt.solver = {'pgs': mujoco.mjtSolver.mjSOL_PGS}[cls.SOLVER]
        if cls.SOLVER_ITERATIONS is not None:
            model.opt.iterations = cls.SOLVER_ITERATIONS

    def create_agents(self):
        self.tool = self.tool_class()
        self.furniture = Wheelchair()
        self.particles = self.make_particles()
        # one person per model variant (each caches its posers); model_variant picks
        self._humans = {None: self.make_human(), HEAD_LIVE: self.make_human(HEAD_JOINTS)}
        self.human = self._humans[None]
        self.gender = None
        self.impairment = None
        self.poser = None

    def model_variant(self, draws: dict) -> Optional[str]:
        variant = HEAD_LIVE if self.human_controllable or draws['impairment'] == 'tremor' else None
        self.human = self._humans[variant]
        return variant

    def _resolve_ids(self):
        super()._resolve_ids()
        m = self.sim.model
        self.particles.bind(self.sim)
        self.head_id = self.human.head_id
        self.chest_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.human.n('chest'))
        self.target_mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, TARGET_BODY)]
        self.tool_geom_ids = np.array(sorted(self.tool_geoms), dtype=int)

    # ------------------------------------------------------------------ reset
    def human_tremor_spec(self):
        return len(HEAD_JOINTS), HEAD_TREMOR_RANGE

    def _sample_human(self):
        draws = super()._sample_human()
        # upstream draws the head's joint angles right after Human.init (reset of the task)
        draws['head_angles'] = self.np_random.uniform(-HEAD_ANGLE_RANGE, HEAD_ANGLE_RANGE, size=3)
        return draws

    def pose_human(self, draws: dict):
        angles = dict(zip(HEAD_JOINTS[1:], np.asarray(draws['head_angles'], dtype=np.float64)))
        tremors = draws['tremors'] if self.impairment == 'tremor' else np.zeros(len(self.human.live_joints))
        self.human.setup_joints(draws['limit_scale'], self.impairment, tremors, angles)

    def _setup_controller(self, draws: dict):
        """The person who takes actions: :class:`HumanController` with Bullet's motors under the
        task's sub-steps (see ``BULLET_SUBSTEPS``)."""
        m = self.sim.model
        controller = self._controllers.get(self.gender)
        if controller is None or controller.model is not m:
            controller = self._controllers[self.gender] = HumanController(m, HEAD_JOINTS, controllable=True,
                                                                          prefix=self.human.prefix)
        self.controller = controller
        human = HumanDraws(gender=self.gender, impairment=self.impairment, limit_scale=float(draws['limit_scale']),
                           strength=float(draws['strength']), tremors=np.asarray(draws['tremors'], dtype=np.float64))
        gain = MOTOR_GAIN if self.MOTOR_GAIN is None else self.MOTOR_GAIN
        controller.reset(self.sim, human, self.human.target_angles, motor_gain=gain * self.BULLET_SUBSTEPS,
                         motor_force=MOTOR_FORCE * self.BULLET_SUBSTEPS)

    def human_servo_settings(self, strength: float):
        if self.human_controllable:
            return self.controller.servo_rates, self.controller.force_limit
        return super().human_servo_settings(strength)

    def particle_positions(self, tool_pos: np.ndarray) -> np.ndarray:
        """Where reset puts the particles (upstream's grid above the tool's base position)."""
        raise NotImplementedError

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        draws = self.reset_assistive_env(options)
        d = self.sim.data
        if self.human_controllable:
            self._setup_controller(draws)
        self.particles.reset()
        self.update_targets()

        target_ee_pos = np.array(self.EE_TARGET) + self.np_random.uniform(-0.05, 0.05, size=3)
        target_ee_quat = quat_from_euler(self.robot.toc_ee_orient_rpy[self.task])
        mouth = self.target_pos.copy()
        # upstream init_robot_pose: start goals [end-effector pose, mouth], target goals [mouth pose]
        goals = [(target_ee_pos, target_ee_quat), (mouth, None), (mouth, target_ee_quat)]
        self.init_robot_pose(target_ee_pos, target_ee_quat, goals, n_start=2)
        self.target_ee_pos = target_ee_pos
        self.hold_initial_pose()
        self.place_task_objects(draws)
        mujoco.mj_kinematics(self.sim.model, d)
        self.start_servos(draws['strength'])

        tool_pos = self.sim.site_pose(self.tool_tip_site)[0]
        self.particles.place(self.particle_positions(tool_pos))
        self.sim.forward()
        self.release_person()
        self.settle_particles()
        self.engage_person(draws['strength'])
        self.particles_in_play = list(range(self.particles.count))
        self.particles_active = list(range(self.particles.count))
        self.update_targets()
        self.render_human()
        obs = self._get_obs()
        info = self.reset_info(draws)
        info['particles'] = self.particles.count
        return obs, info

    def release_person(self):
        """No servo on the person while the particles settle. Upstream's ``setup_joints(reactive_force=None)``
        disables every motor of the person (a head that is live, with a tremor or an action space, has none
        until ``take_step`` drives it at the first control step), and the person has no weight, so the head
        stays where reset put it unless something pushes it (card #70 review 1, Codex finding 3)."""
        if len(self.human_actuators):
            rate, _ = self.human_servo_settings(1.0)
            self.set_servo_gains(self.human_actuators, rate, 0.0)
            self.sim.forward()

    def engage_person(self, strength: float):
        """The person's servos as the task drives them, from the first control step on; the state's forces are
        computed again, as the servo rows are part of the constraint solve."""
        if len(self.human_actuators):
            self.set_servo_gains(self.human_actuators, *self.human_servo_settings(strength))
            self.sim.forward()

    def settle_particles(self):
        """Upstream's settle at reset: ``SETTLE_STEPS`` control steps with the motors holding. With
        ``SETTLE_TIME_STEP`` these steps alone use that physics step, with the particles' contacts as
        stiff as it allows."""
        fine = self.SETTLE_TIME_STEP
        with self.sim.finer_physics(fine) if fine else nullcontext():
            with self.particles.stiffness(fine) if fine else nullcontext():
                for _ in range(self.SETTLE_STEPS):
                    self.sim.step()
        if fine:
            self.sim.forward()            # contacts and forces again with the task's settings

    def place_task_objects(self, draws: dict):
        """Hook: objects placed after the robot (Feeding's bowl)."""

    def update_targets(self):
        """Upstream ``update_targets``: the mouth target follows the head. Needs current positions."""
        head_pos, head_quat = self.sim.body_pose(self.head_id)
        self.target_pos, _ = multiply_transforms(head_pos, head_quat, MOUTH_POS[self.gender], [1, 0, 0, 0])
        self.sim.data.mocap_pos[self.target_mocap] = self.target_pos

    # ------------------------------------------------------------------ observation
    def get_total_force(self):
        """(robot, tool) force on the person in N, as MuJoCo has it."""
        robot = sum(f for _, _, _, f in self.sim.contacts(self.robot_geoms, self.human_geoms))
        tool = sum(f for _, _, _, f in self.sim.contacts(self.tool_geoms, self.human_geoms))
        return float(robot), float(tool)

    def _get_obs(self):
        d = self.sim.data
        tool_pos, tool_quat = self.sim.site_pose(self.tool_tip_site)
        head_pos, head_quat = self.sim.body_pose(self.head_id)
        robot, tool = self.get_total_force()
        self.force_newtons = robot + tool
        self.robot_force_on_human = robot * self.REPORTED_FORCE_SCALE
        self.tool_force_on_human = tool * self.REPORTED_FORCE_SCALE
        self.total_force_on_human = self.robot_force_on_human + self.tool_force_on_human

        def part(frame_pos, frame_quat, joints, forces):
            real = lambda p, q=None: to_frame(frame_pos, frame_quat, p, q)
            tool_p, tool_q = real(tool_pos, tool_quat)
            head_p, head_q = real(head_pos, head_quat)
            return np.concatenate([tool_p, wxyz_to_xyzw(tool_q), tool_p - real(self.target_pos)[0], joints,
                                   head_p, wxyz_to_xyzw(head_q), forces]).astype(np.float32)

        angles = (d.qpos[self.robot_obs_qadr] + np.pi) % (2 * np.pi) - np.pi
        robot_obs = part(*self.robot_base_frame(), angles, [self.tool_force_on_human])
        if not self.human_controllable:
            return robot_obs
        human_obs = part(*self.sim.body_pose(self.chest_id), self.controller.joint_angles(),
                         [self.robot_force_on_human, self.tool_force_on_human])
        return {'robot': robot_obs, 'human': human_obs}

    # ------------------------------------------------------------------ particles
    def in_tool(self, positions: np.ndarray) -> np.ndarray:
        """Which particles still count as held, whatever else holds (Drinking: inside the cup)."""
        return np.zeros(len(positions), dtype=bool)

    def far_from_tool(self, k: int, position: np.ndarray, distance: float = SPILL_DISTANCE) -> bool:
        """True when particle ``k``'s surface is farther than ``distance`` from the tool's
        (upstream ``get_closest_points(tool, distance=0.1)`` empty)."""
        m, d = self.sim.model, self.sim.data
        reach = distance + self.particles.radius
        gap = np.linalg.norm(d.geom_xpos[self.tool_geom_ids] - position, axis=1)
        if gap.min() <= reach:                       # a part's centre lies inside the part
            return False
        near = self.tool_geom_ids[gap - m.geom_rbound[self.tool_geom_ids] <= reach]
        geom = self.particles.geoms[k]
        return all(mujoco.mj_geomDistance(m, d, geom, g, distance, None) >= distance for g in near)

    def particle_events(self):
        """One step's particle bookkeeping (upstream ``get_food_rewards`` / ``get_water_rewards``):
        returns (reward, speeds of the particles eaten, -number that hit the person)."""
        # read before any particle is moved away: upstream's contact list is the last physics
        # step's, so a particle eaten while touching the face also counts as a hit
        active = set(int(self.particles.geoms[k]) for k in self.particles_active)
        touching = {g for g, _, _, _ in self.sim.contacts(active, self.human_geoms)} if active else set()
        self.sim.kinematics()
        positions = self.particles.positions()
        held = self.in_tool(positions)
        reward, hit, speeds, gone, inactive = 0.0, 0.0, [], set(), set()
        for k in self.particles_in_play:
            if held[k]:
                continue
            if np.linalg.norm(self.target_pos - positions[k]) < MOUTH_RADIUS:
                reward += self.MOUTH_REWARD
                self.task_success += 1
                speeds.append(self.particles.speed(k))
                gone.add(k)
                inactive.add(k)
                self.particles.park(k, self.np_random.uniform(1000, 2000, size=3))
            elif self.far_from_tool(k, positions[k]):
                reward -= self.SPILL_PENALTY
                gone.add(k)
        for k in self.particles_active:
            if int(self.particles.geoms[k]) in touching:
                hit -= 1
                inactive.add(k)
        self.particles_in_play = [k for k in self.particles_in_play if k not in gone]
        self.particles_active = [k for k in self.particles_active if k not in inactive]
        return reward, speeds, hit

    # ------------------------------------------------------------------ step
    def update_human_targets(self):
        if self.human_controllable:
            self.controller.apply_action(self._human_action, self.iteration)
        else:
            super().update_human_targets()

    def _split_action(self, action):
        """(robot's, person's, both in one array) from an array or upstream's dict."""
        n_robot, n_human = self.action_robot_len, self.action_human_len
        if isinstance(action, dict):
            robot, human = (np.asarray(action[k], dtype=np.float64).ravel() for k in ('robot', 'human'))
            if (len(robot), len(human)) != (n_robot, n_human):
                raise ValueError('Action length mismatch: got %d and %d, expected %d and %d'
                                 % (len(robot), len(human), n_robot, n_human))
            return robot, human, np.concatenate([robot, human])
        full = np.asarray(action).ravel()
        if len(full) != n_robot + n_human:
            raise ValueError('Action length mismatch: got %d, expected %d' % (len(full), n_robot + n_human))
        return full[:n_robot], full[n_robot:], full

    def task_reward_terms(self, action, particle_reward: float) -> dict:
        raise NotImplementedError

    def preferences(self, speeds, hit) -> float:
        end_effector_velocity = float(np.linalg.norm(self.sim.site_linear_velocity(self.ee_site)))
        return float(self.human_preferences(end_effector_velocity=end_effector_velocity,
                                            total_force_on_human=self.total_force_on_human,
                                            tool_force_at_target=self.tool_force_on_human,
                                            food_hit_human_reward=hit, food_mouth_velocities=speeds))

    def step(self, action):
        if self.sim is None:
            raise RuntimeError('call reset() before step()')
        if self.human_controllable:
            robot_action, self._human_action, action = self._split_action(action)
        else:
            robot_action = action = np.asarray(action)
        self.take_step(robot_action)
        self.update_targets()
        obs = self._get_obs()
        particle_reward, speeds, hit = self.particle_events()
        terms = self.task_reward_terms(action, particle_reward)
        terms['preferences'] = self.preferences(speeds, hit)
        reward = float(sum(terms.values()))
        info = {'total_force_on_human': self.total_force_on_human,
                'total_force_on_human_newtons': self.force_newtons,
                'task_success': int(self.task_success >= self.PARTICLE_COUNT * self.config('task_success_threshold')),
                'particles_in_play': len(self.particles_in_play),
                'action_robot_len': self.action_robot_len, 'action_human_len': self.action_human_len,
                'obs_robot_len': self.obs_robot_len, 'obs_human_len': self.obs_human_len,
                'reward_terms': terms}
        truncated = self.iteration >= self.EPISODE_STEPS
        self.render_human()
        return obs, reward, False, truncated, info

    def close(self):
        for human in getattr(self, '_humans', {}).values():
            human.close()
        if getattr(self, 'particles', None) is not None:
            self.particles.unbind()
        self.controller = None
        self._controllers = {}
        super().close()
