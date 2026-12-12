"""ArmManipulation on MuJoCo (card #71): the robot lifts the right arm of a person lying on the bed
back onto the body.

Port of upstream Assistive Gym's ``envs/arm_manipulation.py`` (``fb799c3``); the set-up it shares with
BedBathing is in ``envs/bed_task.py``. Kept from the reference:

* person: no tremor. After the settle on the bed (let go at x -0.25) the bed's friction drops from
  5 to 0.3, the right arm is set to shoulder x 60, shoulder y -60, elbow 0 degrees, stays live with
  weak motors (gain 0.05, 0.01 N m x strength) and falls for another 2 s at gravity -1. In the
  episode the person has the world's -9.81 (upstream sets no per-body gravity here);
* robot: **both arms** of the PR2 and the Baxter (14 actions, right arm first), one scooper in each.
  A robot with one arm has the same joints listed twice upstream: 14 actions of which only the last
  7 move the arm (the first 7 only cost reward), and one scooper that counts as both. Motor force
  20 N m. The Stretch is not supported: upstream's env fails on it at the first step;
* observation (31 + 14), in the robot base frame: right and left scooper position and orientation
  x, y, z, w (2 x 7), joint angles wrapped to [-pi, pi], the person's right shoulder, elbow and
  wrist, stomach and waist (5 x 3), the force on the left and right scooper (2);
* reward: how far the elbow is from the stomach and the wrist from the waist, how far the scoopers
  are from the elbow (left) and the wrist (right), the action's size and the human preferences
  (with the penalty for pressure: force over the number of tool points within 1 cm); success once
  the best arm distance reaches -0.7; episode end after 200 steps.
"""
import numpy as np
import mujoco
from gymnasium import spaces

from ..core.transforms import quat_from_euler, to_frame, wxyz_to_xyzw
from .agents.furniture import Bed
from .agents.jaco import Jaco
from .agents.tool import LeftScooper, Scooper
from .bed_task import BedTaskEnv
from .human_setups import human_gravcomp

ARM_LINKS = ('right_shoulder', 'right_elbow', 'right_wrist', 'stomach', 'waist')
# set after the settle, upstream's second setup_joints
ARM_START = {'j_right_shoulder_x': np.deg2rad(60), 'j_right_shoulder_y': np.deg2rad(-60), 'j_right_elbow': 0.0}
ARM_SETTLE_STEPS = 100
ARM_MOTOR_GAIN = 0.05
ARM_MOTOR_FORCE = 0.01                 # N m, x strength (reactive_force=0.01)
SETTLED_BED_FRICTION = 0.15            # bed 0.3 x human 0.5
ROBOT_MOTOR_FORCE = 20.0               # N m
EE_RIGHT_SINGLE = (-1.0, 0.4, 0.8)     # start positions of the end effectors, +-5 cm
EE_RIGHT = (-1.0, -0.3, 0.8)
EE_LEFT = (-1.0, 0.7, 0.8)
PRESSURE_DISTANCE = 0.01               # m: tool points counted for the pressure
PARKING_OFFSET = (-5.0, -5.0, 0.0)     # the robot waits here while the arm falls (upstream: not yet placed)


class ArmManipulationEnv(BedTaskEnv):
    """The task; ``envs/arm_manipulation_envs.py`` has one class per robot."""
    task_name = 'arm_manipulation'
    robot_class = Jaco
    robot_kwargs = {'arm': 'both'}
    tool_class = Scooper
    LYING_START_POS = (-0.25, 0.2, 0.95)
    NIGHTSTAND_POS = (-1.2, 0.7, 0.0)
    ARM_ALWAYS_LIVE = True
    HUMAN_IMPAIRMENTS = ('none', 'limits', 'weakness')
    # a start pose is rejected only if the robot or a scooper is in the person, upstream's test (and the
    # fork's for this task): not the 5 cm of the other tasks
    human_clearance = 0.0

    def __init__(self, **kwargs):
        if self.make_robot().mobile:
            raise ValueError('ArmManipulation does not support the Stretch: upstream gives it 8 controllable joints '
                             'for 5 actions and its env fails at the first step (see docs/mujoco-migration.md)')
        super().__init__(**kwargs)
        # upstream's controllable_joint_indices: right + left, the same joints twice on a robot with one arm
        self.single_arm = len(self.robot.hands) == 1
        self.action_robot_len = 14
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(14,), dtype=np.float32)
        self.tool_left = self.tool if self.single_arm else LeftScooper()
        self.tool_right_force = self.tool_left_force = 0.0
        self.tool_right_force_on_human = self.tool_left_force_on_human = 0.0

    @classmethod
    def observation_length(cls, robot) -> int:
        return 45

    # ------------------------------------------------------------------ model
    @classmethod
    def make_robot(cls):
        robot = super().make_robot()
        robot.motor_force_limit = ROBOT_MOTOR_FORCE
        return robot

    @classmethod
    def attach_tools(cls, spec: mujoco.MjSpec, robot):
        Scooper.attach_to_robot(spec, robot, cls.task_name, robot.hands[0])
        if len(robot.hands) == 2:
            LeftScooper.attach_to_robot(spec, robot, cls.task_name, robot.hands[1])

    def tools(self):
        left = getattr(self, 'tool_left', None)
        return (self.tool,) if left is None or left is self.tool else (self.tool, left)

    def _resolve_ids(self):
        super()._resolve_ids()
        self.bind_links(ARM_LINKS)
        self.tool_geoms = [g for t in self.tools() for g in t.geoms]
        if self.single_arm:           # each joint has two actions; the second one moves it
            robot = self.robot
            self.robot_qadr = np.concatenate([robot.qadr, robot.qadr])
            self.robot_obs_qadr = np.concatenate([robot.obs_qadr, robot.obs_qadr])
            self.robot_lower = np.concatenate([robot.lower, robot.lower])
            self.robot_upper = np.concatenate([robot.upper, robot.upper])
        arm_bodies = {self.sim.model.jnt_bodyid[j] for j in self.human.joint_ids}
        self.live_arm_bodies = sorted(int(b) for b in arm_bodies)

    def action_scale(self):
        scale = self.robot.action_scale
        return np.concatenate([scale, scale]) if self.single_arm else scale

    def servo_targets(self, q):
        return q[len(self.robot.qadr):] if self.single_arm else q

    def human_servo_settings(self, strength: float):
        return ARM_MOTOR_GAIN / self.robot.pybullet_timestep, ARM_MOTOR_FORCE * strength

    # ------------------------------------------------------------------ reset
    def joint_positions_after_settle(self) -> dict:
        return ARM_START

    def after_lying(self, draws: dict):
        """The right arm falls for 2 s at gravity -1 with the bed's friction at 0.3, the robot out of
        the way. ``draws['arm_settled']`` False skips it (a test replaying upstream's pose)."""
        m, d = self.sim.model, self.sim.data
        Bed.set_friction(m, SETTLED_BED_FRICTION)
        if not draws.get('arm_settle', True):
            return
        Bed.set_friction(m, SETTLED_BED_FRICTION, rolling=True)          # a settle, as the first one
        base_pos, base_quat = self.robot.initial_base_pose(self.task)
        self.robot.set_base_pos_orient(base_pos + np.array(PARKING_OFFSET), base_quat)
        # gravity -1 on the live arm only (the robot and the tools are weightless anyway)
        m.body_gravcomp[self.live_arm_bodies] = human_gravcomp('lying')
        self.set_servo_gains(self.human_actuators, *self.human_servo_settings(draws['strength']))
        self.set_servo_gains(self.robot_actuators, *self.robot_servo_settings())
        d.ctrl[self.robot_actuators] = d.qpos[m.jnt_qposadr[m.actuator_trnid[self.robot_actuators, 0]]]
        self.sim.forward()
        for _ in range(ARM_SETTLE_STEPS // self.n_substeps):
            self.sim.step()
        Bed.set_friction(m, SETTLED_BED_FRICTION)                        # the episode: no rolling friction
        m.body_gravcomp[self.live_arm_bodies] = 0.0

    def start_goals(self):
        right = np.array(EE_RIGHT_SINGLE if self.single_arm else EE_RIGHT) + self.np_random.uniform(-0.05, 0.05, size=3)
        left = np.array(EE_LEFT) + self.np_random.uniform(-0.05, 0.05, size=3)
        quat = quat_from_euler(self.robot.toc_ee_orient_rpy[self.task])
        wrist, waist, elbow, stomach = ((self.link_position(link), None)
                                        for link in ('right_wrist', 'waist', 'right_elbow', 'stomach'))
        if self.single_arm:
            return right, quat, [(right, quat), wrist, waist, elbow, stomach]
        return right, quat, [[(right, quat), wrist, waist], [(left, quat), elbow, stomach]]

    def start_servos(self, strength: float):
        # upstream gives the person no per-body gravity in this task: the live arm feels the world's
        self.sim.model.body_gravcomp[self.live_arm_bodies] = 0.0
        super().start_servos(strength)

    # ------------------------------------------------------------------ forces
    def get_total_force(self):
        """Upstream ``get_total_force``: (right and left tool force, right and left tool force on the
        person, total force on the person); zeros while the first observation is read."""
        if self.contacts_unread:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        right, left = self.tool, self.tool_left
        tool_right = float(sum(f for _, _, _, f in self.sim.contacts(right.geoms)))
        tool_left = float(sum(f for _, _, _, f in self.sim.contacts(left.geoms)))
        right_on = float(sum(f for _, _, _, f in self.sim.contacts(right.geoms, self.human_geoms)))
        left_on = float(sum(f for _, _, _, f in self.sim.contacts(left.geoms, self.human_geoms)))
        # one tool counted twice on a robot with one arm, as upstream
        total = self.robot_force_on_person() + right_on + left_on
        return tool_right, tool_left, right_on, left_on, total

    def tool_points(self, tool) -> int:
        """How many pairs of a tool part and a part of the person are within 1 cm (upstream
        ``len(tool.get_closest_points(human, distance=0.01))``)."""
        m, d = self.sim.model, self.sim.data
        human = np.asarray(self.human_geoms)
        count = 0
        for geom in tool.geoms:
            gap = np.linalg.norm(d.geom_xpos[human] - d.geom_xpos[geom], axis=1) - m.geom_rbound[human] - m.geom_rbound[geom]
            count += sum(mujoco.mj_geomDistance(m, d, geom, int(g), PRESSURE_DISTANCE, None) < PRESSURE_DISTANCE
                         for g in human[gap < PRESSURE_DISTANCE])
        return count

    # ------------------------------------------------------------------ observation and step
    def _get_obs(self):
        d = self.sim.data
        base_pos, base_quat = self.robot_base_frame()
        tools = []
        for tool in (self.tool, self.tool_left):
            pos, quat = to_frame(base_pos, base_quat, *self.sim.site_pose(tool.tip_site))
            tools += [pos, wxyz_to_xyzw(quat)]
        angles = (d.qpos[self.robot_obs_qadr] + np.pi) % (2 * np.pi) - np.pi
        links = [to_frame(base_pos, base_quat, self.link_position(link))[0] for link in ARM_LINKS]
        (self.tool_right_force, self.tool_left_force, self.tool_right_force_on_human, self.tool_left_force_on_human,
         self.total_force_on_human) = self.get_total_force()
        return np.concatenate(tools + [angles] + links + [[self.tool_left_force, self.tool_right_force]]).astype(np.float32)

    def reward_terms(self, action) -> dict:
        right_ee, left_ee = self.robot.ee_sites[0], self.robot.ee_sites[-1]
        velocity = float(np.linalg.norm(self.sim.site_linear_velocity(right_ee))
                         + np.linalg.norm(self.sim.site_linear_velocity(left_ee)))
        forces = (self.tool_right_force_on_human, self.tool_left_force_on_human)
        points = tuple(self.tool_points(t) if f > 0 else 0 for t, f in zip((self.tool, self.tool_left), forces))
        preferences = self.human_preferences(end_effector_velocity=velocity,
                                             arm_manipulation_tool_forces_on_human=forces,
                                             arm_manipulation_tool_points=points,
                                             arm_manipulation_total_force_on_human=self.total_force_on_human)
        right_tool = self.sim.site_pose(self.tool.tip_site)[0]
        left_tool = self.sim.site_pose(self.tool_left.tip_site)[0]
        shoulder, elbow, wrist, stomach, waist = (self.link_position(link) for link in ARM_LINKS)
        to_elbow = -float(np.linalg.norm(left_tool - elbow))
        to_wrist = -float(np.linalg.norm(right_tool - wrist))
        weight = self.config('distance_end_effector_weight')
        human = -float(np.linalg.norm(elbow - stomach) + np.linalg.norm(wrist - waist))
        return {'distance_human': self.config('distance_human_weight') * human,
                # a robot with one arm: the elbow term twice, no wrist term
                'distance_left': (2 * weight if self.single_arm else weight) * to_elbow,
                'distance_right': 0.0 if self.single_arm else weight * to_wrist,
                'action': self.config('action_weight') * -float(np.linalg.norm(action)),
                'preferences': float(preferences)}

    def arm_distance(self) -> float:
        """Upstream's success measure: minus the distances elbow - stomach and wrist - waist."""
        return -float(np.linalg.norm(self.link_position('right_elbow') - self.link_position('stomach'))
                      + np.linalg.norm(self.link_position('right_wrist') - self.link_position('waist')))

    def step(self, action):
        action = np.asarray(action)
        self.take_step(action)
        obs = self._get_obs()
        terms = self.reward_terms(action)
        reward = float(sum(terms.values()))
        distance = self.arm_distance()
        if self.task_success == 0 or distance > self.task_success:
            self.task_success = distance
        info = self.step_info(self.task_success >= self.config('task_success_threshold'), terms)
        info['best_arm_distance'] = float(self.task_success)
        truncated = self.iteration >= self.EPISODE_STEPS
        self.render_human()
        return obs, reward, False, truncated, info
