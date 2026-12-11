"""Dressing on MuJoCo: the robot pulls the sleeve of a hospital gown onto the seated person's left arm.

The task of upstream Assistive Gym's ``assistive_gym/envs/dressing.py`` (``fb799c3``, card #72)
rebuilt on a MuJoCo flex; upstream's cloth is Bullet's soft body, so this is not a physics port.
Kept from the reference:

* observation (24 values for the Jaco), in the robot base frame: end-effector position and
  orientation quaternion x, y, z, w (3 + 4), arm joint angles wrapped to [-pi, pi] (7), left
  shoulder, elbow and wrist positions (3 x 3), summed force of the cloth on the person (1);
* action: the arm's joint-target deltas (see ``AssistiveMujocoEnv.take_step``, ``envs/env.py``);
* reward: ``dressing_reward_weight * progress + action_weight * -|action| + human preferences``.
  *progress* (:func:`dressing_reward`): minus the distance from the hand to the sleeve while it
  is not on the arm; the distance travelled along the forearm once the forearm is in it; the
  forearm's length plus the distance from the elbow once the upper arm is in it. The preferences
  are the end effector's speed and the cloth's force on the person; success is a progress of
  ``task_success_threshold`` (0.4 m) at any step;
* which cloth forces count: those below the end effector less 5 cm and under 20 N each;
* the person: left arm live (10 joints), seated pose and impairments as ``setup_joints``, the
  body under -1 m/s^2; the robot and the gripper's hold on the cloth as upstream: motor gain
  0.01 with ``numSubSteps`` 8 (``BULLET_SUBSTEPS``), the anchor at the end effector's position
  and the world's orientation, so the cloth does not load the robot;
* reset: the end effector to (0.45, -0.3, 1.0) +- 5 cm at the person's left, the sleeve hung on
  it and left to settle for 1 s under half gravity; episode end after 200 steps (``truncated``).

Differences are listed in docs/mujoco-migration.md section 12; the sleeve is
``envs/agents/sleeve.py``.
"""
import numpy as np
import mujoco

from ..core.transforms import quat_from_euler, to_frame, wxyz_to_xyzw
from .agents.furniture import WHEELCHAIR_POS, Wheelchair
from .agents.human import HUMAN_TREMOR_FORCE, HUMAN_TREMOR_GAIN, Human
from .agents.jaco import Jaco
from .agents.sleeve import Sleeve
from .env import AssistiveMujocoEnv
from .human_creation import PREFIX as HUMAN_PREFIX, body_name
from .human_params import DRESSING_POSE, RIGHT_ARM_JOINTS, human_params
from .util import sleeve_on_arm

LEFT_ARM_JOINTS = tuple(j.replace('_right_', '_left_') for j in RIGHT_ARM_JOINTS)
HUMAN_GRAVITY = -1.0                  # upstream: human.set_gravity(0, 0, -1)
TARGET_EE_POS = (0.45, -0.3, 1.0)     # + U(-0.05, 0.05) per axis
GOAL_OFFSET = (0.0, 0.0, 0.1)         # the base search's goals above the shoulder, elbow and wrist
SETTLE_TIME = 1.0                     # s: upstream's 50 steps of 0.02 s
SETTLE_GRAVITY_SCALE = 0.5            # of the cloth, while it settles
FORCE_BELOW_GRIPPER = 0.05            # cloth forces count only this far below the end effector (m)
MAX_COUNTED_FORCE = 20.0              # N: upstream drops larger cloth forces


def dressing_reward(sleeve: dict) -> float:
    """Upstream ``reward_dressing`` from :func:`envs.util.sleeve_on_arm`'s values."""
    if sleeve['upperarm_in_sleeve']:
        reward = sleeve['forearm_length']
        if sleeve['distance_along_upperarm'] < sleeve['upperarm_length']:
            reward += sleeve['distance_along_upperarm']
        return reward
    if sleeve['forearm_in_sleeve'] and sleeve['distance_along_forearm'] < sleeve['forearm_length']:
        return sleeve['distance_along_forearm']
    return -sleeve['distance_to_hand']


def counted_cloth_forces(contacts, end_effector_z: float) -> np.ndarray:
    """The forces of ``contacts`` ((geom, point, force, distance)) that upstream's reward sees:
    below the end effector less :data:`FORCE_BELOW_GRIPPER`, and under :data:`MAX_COUNTED_FORCE`."""
    forces = [f for _, point, f, _ in contacts
              if point[2] < end_effector_z - FORCE_BELOW_GRIPPER and np.linalg.norm(f) < MAX_COUNTED_FORCE]
    return np.array(forces).reshape(-1, 3)


class DressingEnv(AssistiveMujocoEnv):
    """The task; ``envs/dressing_envs.py`` has one class per robot."""
    task_name = 'dressing'
    robot_class = Jaco
    tool_class = None                  # the robot holds the cloth itself
    sleeve_class = Sleeve
    TIME_STEP = 0.01                   # the flex passes through the arm at the port's 0.02 s
    N_SUBSTEPS = 10
    BULLET_SUBSTEPS = 8                # upstream: numSubSteps=8
    MOTOR_GAIN = 0.01                  # upstream: robot.motor_gains = human.motor_gains = 0.01

    def __init__(self, **kwargs):
        robot = self.make_robot()
        # upstream obs_robot_len: 17 + controlled joints, without the wheels of a mobile robot
        super().__init__(robot=robot, task=self.task_name, obs_robot_len=17 + len(robot.obs_joints), **kwargs)
        self.create_agents()
        self.sleeve = self.sleeve_class()
        self._clear_senses()

    def _clear_senses(self):
        self.sleeve_state = None
        self.cloth_forces = np.zeros((0, 3))
        self.cloth_force_sum = 0.0
        self.cloth_force_newtons = 0.0
        self.robot_force_on_human = 0.0
        self.robot_force_newtons = 0.0
        self.total_force_on_human = 0.0

    # ------------------------------------------------------------------ model
    @classmethod
    def make_human(cls) -> Human:
        return Human(LEFT_ARM_JOINTS, pose=DRESSING_POSE)

    @classmethod
    def robot_base_pose(cls, robot):
        """Upstream puts a wheelchair-mounted robot on the person's left here (yaw +pi/2); the
        Stretch's base yaw is the task's end-effector orientation, the first of a list."""
        offset = np.array(robot.toc_base_pos_offset[cls.task_name], dtype=np.float64)
        if robot.placement == 'wheelchair':
            return np.array(WHEELCHAIR_POS) + offset, quat_from_euler([0, 0, np.pi / 2.0])
        if robot.placement == 'mobile':
            return offset, quat_from_euler(robot.toc_ee_orient_rpy[cls.task_name][0])
        return robot.initial_base_pose(cls.task_name)

    @classmethod
    def build_model(cls, gender: str) -> mujoco.MjModel:
        return cls.build_assistive_env(gender)

    @classmethod
    def add_task_objects(cls, spec: mujoco.MjSpec):
        """The sleeve; it collides with the person, the wheelchair and the links of the arm that holds
        it, but not with the hand: the end effector's parent link and all on it. (A robot's
        ``gripper_bodies`` are the links its tool ignores, which on the Stretch are nearly all.) Not
        with the rest of the robot either: an arm without self-collision can pass through its own
        torso, and cloth squeezed in there flew apart (docs, section 12)."""
        robot = cls.make_robot()
        subtree = lambda body: [body] + list(body.find_all(mujoco.mjtObj.mjOBJ_BODY))
        first = robot.n(robot.obs_joints[0])
        shoulder = next(b for b in spec.bodies if any(j.name == first for j in b.joints))
        hands = set()
        for hand in robot.hands:
            wrist = next(b for b in spec.bodies if b.name == robot.n(hand.end_effector_body)).parent
            hands.update(b.name for b in subtree(wrist))
        scene = [b.name for b in spec.bodies if b.name.startswith((HUMAN_PREFIX, Wheelchair.prefix))]
        cls.sleeve_class().add_to_scene(spec, scene + [b.name for b in subtree(shoulder) if b.name not in hands])

    @classmethod
    def finalize_task_model(cls, model: mujoco.MjModel):
        for b in range(model.nbody):
            if model.body(b).name.startswith(HUMAN_PREFIX):
                model.body_gravcomp[b] = 1.0 - HUMAN_GRAVITY / cls.GRAVITY

    def _resolve_ids(self):
        super()._resolve_ids()
        m = self.sim.model
        # the dressed arm is the left one (Human.bind keeps the right arm's ids)
        self.shoulder_id, self.elbow_id, self.wrist_id = (
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name(link))
            for link in ('left_shoulder', 'left_elbow', 'left_wrist'))
        self.sleeve.bind(self.sim)

    # ------------------------------------------------------------------ reset
    def robot_servo_settings(self):
        """Upstream divides the Stretch's own gains by the 8 sub-steps, so only its forces grow."""
        rate, force = super().robot_servo_settings()
        if self.robot.action_duplication is not None:
            rate = rate / self.BULLET_SUBSTEPS
        return rate, force

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self._clear_senses()
        draws = self.reset_assistive_env(options)
        d = self.sim.data

        # initial robot pose (DressingEnv.reset -> init_robot_pose, arm='left', right_side=False)
        target_ee_pos = np.array(TARGET_EE_POS) + self.np_random.uniform(-0.05, 0.05, size=3)
        orientations = self.robot.toc_ee_orient_rpy[self.task]
        start_quat, shoulder_quat = quat_from_euler(orientations[0]), quat_from_euler(orientations[-1])
        shoulder, elbow, wrist = (d.xpos[b].copy() for b in (self.shoulder_id, self.elbow_id, self.wrist_id))
        offset = np.array(GOAL_OFFSET)
        goals = [(target_ee_pos, start_quat), (shoulder + offset, shoulder_quat), (elbow + offset, start_quat),
                 (wrist + offset, start_quat)]
        self.init_robot_pose(target_ee_pos, start_quat, goals, right_side=False)
        self.target_ee_pos = target_ee_pos
        self.hold_initial_pose()
        self.start_servos(draws['strength'])
        self._hang_sleeve(draws['strength'])
        self._sense()
        self.render_human()
        return self._get_obs(), self.reset_info(draws)

    def _hang_sleeve(self, strength: float):
        """Put the sleeve in the gripper and let it settle (upstream's 1 s under half gravity,
        with a tremor person's arm held at gain 0.05), then tie the anchor to the gripper."""
        self.start_ee_pos = self.sim.data.site_xpos[self.ee_site].copy()
        self.sleeve.place(self.start_ee_pos)
        self.sleeve.set_gravity_scale(SETTLE_GRAVITY_SCALE)
        if self.impairment == 'tremor':
            n = self.BULLET_SUBSTEPS
            self.set_servo_gains(self.human_actuators, HUMAN_TREMOR_GAIN / self.robot.pybullet_timestep * n,
                                 HUMAN_TREMOR_FORCE * n)
        for _ in range(int(round(SETTLE_TIME / self.control_dt))):
            self.sim.step()
        self.sleeve.set_gravity_scale(1.0)
        if self.impairment == 'tremor':
            self.set_servo_gains(self.human_actuators, *self.human_servo_settings(strength))
        self.sim.substep_hooks.append(self._follow_gripper)
        self._follow_gripper()
        self.sim.forward()

    def _follow_gripper(self):
        """Upstream ``update_targets``, after every physics step: the anchor takes the end
        effector's position (its orientation stays the world's)."""
        mujoco.mj_kinematics(self.sim.model, self.sim.data)
        self.sleeve.move_anchor(self.sim.data.site_xpos[self.ee_site])

    # ------------------------------------------------------------------ senses
    def _sense(self):
        """The sleeve's place on the arm and the forces on the person, for the current state."""
        d = self.sim.data
        params = human_params(self.gender)
        radius = params.hand_radius      # upstream: hand, elbow and shoulder radius are one value
        tri1, tri2 = self.sleeve.triangle_points()
        self.sleeve_state = sleeve_on_arm(tri1, tri2, d.xpos[self.shoulder_id], d.xpos[self.elbow_id],
                                          d.xpos[self.wrist_id], radius, radius, radius)
        contacts = self.sleeve.contacts(self.human_geoms)
        self.cloth_forces = counted_cloth_forces(contacts, d.site_xpos[self.ee_site][2])
        self.cloth_force_sum = float(np.linalg.norm(self.cloth_forces, axis=-1).sum())
        self.cloth_force_newtons = float(sum(np.linalg.norm(f) for _, _, f, _ in contacts))
        self.robot_force_newtons = float(sum(f for _, _, _, f in self.sim.contacts(self.robot_geoms, self.human_geoms)))
        # Bullet's reading under numSubSteps, as upstream's get_contact_points returns it
        self.robot_force_on_human = self.robot_force_newtons / self.BULLET_SUBSTEPS
        self.total_force_on_human = self.robot_force_on_human + self.cloth_force_sum

    def _get_obs(self):
        base_pos, base_quat = self.robot_base_frame()
        real = lambda p, q=None: to_frame(base_pos, base_quat, p, q)
        ee_pos, ee_quat = self.sim.site_pose(self.ee_site)
        ee_pos_real, ee_quat_real = real(ee_pos, ee_quat)
        joint_angles = (self.sim.data.qpos[self.robot_obs_qadr] + np.pi) % (2 * np.pi) - np.pi
        arm = [real(self.sim.data.xpos[b])[0] for b in (self.shoulder_id, self.elbow_id, self.wrist_id)]
        return np.concatenate([ee_pos_real, wxyz_to_xyzw(ee_quat_real), joint_angles, *arm,
                               [self.cloth_force_sum]]).astype(np.float32)

    # ------------------------------------------------------------------ step
    def reward_terms(self, action) -> dict:
        end_effector_velocity = float(np.linalg.norm(self.sim.site_linear_velocity(self.ee_site)))
        return {
            'dressing': self.config('dressing_reward_weight') * dressing_reward(self.sleeve_state),
            'action': self.config('action_weight') * -float(np.linalg.norm(action)),
            'preferences': float(self.human_preferences(end_effector_velocity=end_effector_velocity,
                                                        dressing_forces=self.cloth_forces)),
        }

    def step(self, action):
        action = np.asarray(action)
        self.take_step(action)
        self._sense()
        terms = self.reward_terms(action)
        reward = float(sum(terms.values()))
        self.task_success = max(self.task_success, dressing_reward(self.sleeve_state))
        obs = self._get_obs()
        info = {'total_force_on_human': self.total_force_on_human,
                'total_force_on_human_newtons': self.robot_force_newtons + self.cloth_force_newtons,
                'cloth_force_on_human_newtons': self.cloth_force_newtons,
                'task_success': int(self.task_success >= self.config('task_success_threshold')),
                'forearm_in_sleeve': self.sleeve_state['forearm_in_sleeve'],
                'upperarm_in_sleeve': self.sleeve_state['upperarm_in_sleeve'],
                'action_robot_len': self.action_robot_len, 'action_human_len': self.action_human_len,
                'obs_robot_len': self.obs_robot_len, 'obs_human_len': self.obs_human_len,
                'reward_terms': terms}
        truncated = self.iteration >= self.EPISODE_STEPS
        self.render_human()
        return obs, reward, False, truncated, info
