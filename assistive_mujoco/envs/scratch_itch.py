"""ScratchItch on MuJoCo: the robot scratches a random point on the seated person's right arm.

Port of upstream Assistive Gym's ``assistive_gym/envs/scratch_itch.py`` (``fb799c3``, card #85)
for a robot-only task (``ScratchItchJaco-v1``: the human is not controllable). Kept from the
reference:

* observation (30 values for the Jaco), in the robot base frame: tool position and
  orientation quaternion x, y, z, w of the tool's link 1 (``tool_tip``) (3 + 4), tool minus
  target (3), target (3), arm joint angles wrapped to [-pi, pi] (7), right shoulder, elbow
  and wrist positions (3 x 3), total contact force on the tool (1);
* action: 7 joint-target deltas (see ``AssistiveMujocoEnv.take_step``, ``envs/env.py``);
* reward: ``distance_weight * -|target - tool tip| + action_weight * -|action|
  + scratch_reward_weight * 5 (when the tool moves > 1 cm along the skin near the
  target with < 10 N) + human preferences``; weights from ``config.ini``;
* episode end after 200 steps through ``truncated``; never ``terminated``;
* human (upstream ``Human.setup_joints(use_static_joints=True, reactive_force=1,
  reactive_gain=0.01)``): the right arm's 10 joints are live with real masses and zero
  gravity (``gravcomp``), held at the seated pose by servos of gain 0.01 and force
  ``strength``; with a tremor the servos instead get gain 0.05 and force 1 and, every
  step, the seated pose plus the tremor offsets with alternating sign. Every other joint is
  static. ``limit_scale`` shrinks the arm, neck and head joint limits and the seated pose is
  clipped to them. With a tremor only (upstream adds a non-controllable human to its agents
  only then), after every physics substep a live joint past a limit is set back to it with
  velocity 0 (upstream ``enforce_joint_limits``); the other impairments have MuJoCo's soft
  limits alone, as upstream has Bullet's;
* reset: random gender and impairment, seated pose, end effector sent by IK to
  (-0.6, 0, 0.8) +- 5 cm, random target on the right upper arm or forearm. Of the IK
  restarts' solutions the reset prefers one without contact with the person, then one that
  reaches the target, then one that keeps the whole robot 5 cm from the person, then the
  closest to the target (``agents.robot.Robot.ik_random_restarts``). The moving arm and the tool
  always keep 5 cm and nothing touches the wheelchair; with no such solution the reset
  raises :class:`InitialPoseError`.

Differences are listed in docs/mujoco-migration.md. This module holds the task's logic only: the
set-up, reset steps and servos are in ``envs/env.py``, the robot, person, tool and wheelchair in
``envs/agents/``.
"""
from typing import Optional

import numpy as np
import mujoco

from ..core.transforms import quat_from_euler, to_frame, wxyz_to_xyzw, multiply_transforms
from .agents.jaco import Jaco
from .agents.tool import Scratcher
from .env import AssistiveMujocoEnv
from .human_params import human_params
from .util import point_on_capsule

TARGET_BODY = 'target'
SCRATCH_REWARD = 5.0
TARGET_CONTACT_RADIUS = 0.025          # contact within 2.5 cm of the target counts as "at the target"
SCRATCH_MIN_MOVE = 0.01                # the contact point must move more than 1 cm to count as a scratch
MAX_TARGET_FORCE = 10.0                # N


class ScratchItchEnv(AssistiveMujocoEnv):
    """The task; ``envs/scratch_itch_envs.py`` has one class per robot."""
    task_name = 'scratch_itch'
    robot_class = Jaco
    tool_class = Scratcher

    def __init__(self, **kwargs):
        robot = self.make_robot()
        # upstream obs_robot_len: 23 + controlled joints, without the wheels of a mobile robot
        super().__init__(robot=robot, task=self.task_name, obs_robot_len=23 + len(robot.obs_joints), **kwargs)
        self.create_agents()
        self.target_pos = np.zeros(3)
        self.prev_target_contact_pos = np.zeros(3)
        self.total_force_on_human = 0.0
        self.tool_force = 0.0
        self.tool_force_at_target = 0.0
        self.target_contact_pos = None

    # ------------------------------------------------------------------ model
    @classmethod
    def build_model(cls, gender: str) -> mujoco.MjModel:
        return cls.build_assistive_env(gender)

    @classmethod
    def add_task_objects(cls, spec: mujoco.MjSpec):
        target = spec.worldbody.add_body(name=TARGET_BODY, mocap=True)
        target.add_geom(name='target', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], rgba=[0, 1, 1, 1],
                        contype=0, conaffinity=0, group=1)

    def _resolve_ids(self):
        super()._resolve_ids()
        m = self.sim.model
        self.target_mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, TARGET_BODY)]

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        draws = self.reset_assistive_env(options)
        m, d = self.sim.model, self.sim.data

        # initial robot pose (ScratchItchEnv.reset -> init_robot_pose): IK from the wheelchair mount
        # (Jaco, Panda), TOC base search (PR2, Baxter, Sawyer) or a random base (Stretch)
        target_ee_pos = np.array([-0.6, 0, 0.8]) + self.np_random.uniform(-0.05, 0.05, size=3)
        target_ee_quat = quat_from_euler(self.robot.toc_ee_orient_rpy[self.task])
        arm = [d.xpos[b].copy() for b in (self.shoulder_id, self.elbow_id, self.wrist_id)]
        goals = [(np.asarray(target_ee_pos), np.asarray(target_ee_quat))] + [(p, None) for p in arm]
        self.init_robot_pose(target_ee_pos, target_ee_quat, goals)
        self.target_ee_pos = target_ee_pos
        mujoco.mj_kinematics(m, d)
        # clearance of the whole robot and tool, mount included (see Robot.ik_random_restarts)
        self.init_human_clearance = self.sim.min_distance(self.robot_geoms + self.tool_geoms, self.human_geoms, 1.0)
        self.hold_initial_pose()
        self.generate_target()
        self.start_servos(draws['strength'])
        self.prev_target_contact_pos = np.zeros(3)
        self.render_human()  # the state is final here; _get_obs only reads it
        obs = self._get_obs()
        return obs, self.reset_info(draws)

    # ------------------------------------------------------------------ target
    def generate_target(self):
        params = human_params(self.gender)
        # reference: male (0.279, 0.043) upper arm, (0.257, 0.033) forearm; female (0.264, 0.0355), (0.234, 0.027)
        limbs = [(self.shoulder_id, params.upperarm), (self.elbow_id, params.forearm)]
        self.limb, (length, radius) = limbs[self.np_random.integers(2)]
        self.target_on_arm = point_on_capsule(self.np_random, np.zeros(3), np.array([0, 0, -length]), radius)
        self.update_targets()

    def update_targets(self):
        # needs current positions: after IK (mj_kinematics) or after Simulator.step (mj_forward)
        arm_pos, arm_quat = self.sim.body_pose(self.limb)
        self.target_pos, _ = multiply_transforms(arm_pos, arm_quat, self.target_on_arm, [1, 0, 0, 0])
        self.sim.data.mocap_pos[self.target_mocap] = self.target_pos

    # ------------------------------------------------------------------ step
    def get_total_force(self):
        total_force_on_human = sum(f for _, _, _, f in self.sim.contacts(self.robot_geoms, self.human_geoms))
        tool_force = sum(f for _, _, _, f in self.sim.contacts(self.tool_geoms))
        tool_force_at_target = 0.0
        target_contact_pos = None
        for g_tool, _, pos, force in self.sim.contacts(self.tool_geoms, self.human_geoms):
            total_force_on_human += force
            if g_tool in self.tool_target_geoms and np.linalg.norm(pos - self.target_pos) < TARGET_CONTACT_RADIUS:
                tool_force_at_target += force
                target_contact_pos = pos
        return float(total_force_on_human), float(tool_force), float(tool_force_at_target), target_contact_pos

    def _get_obs(self):
        base_pos, base_quat = self.robot_base_frame()   # upstream convert_to_realworld's frame
        real = lambda p, q=None: to_frame(base_pos, base_quat, p, q)
        tool_pos, tool_quat = self.sim.site_pose(self.tool_tip_site)  # upstream tool.get_pos_orient(1)
        tool_pos_real, tool_quat_real = real(tool_pos, tool_quat)
        # controlled joints without the wheels (upstream drops them for a mobile robot)
        joint_angles = (self.sim.data.qpos[self.robot_obs_qadr] + np.pi) % (2 * np.pi) - np.pi
        shoulder_real = real(self.sim.data.xpos[self.shoulder_id])[0]
        elbow_real = real(self.sim.data.xpos[self.elbow_id])[0]
        wrist_real = real(self.sim.data.xpos[self.wrist_id])[0]
        target_real = real(self.target_pos)[0]
        self.total_force_on_human, self.tool_force, self.tool_force_at_target, self.target_contact_pos = self.get_total_force()
        return np.concatenate([tool_pos_real, wxyz_to_xyzw(tool_quat_real), tool_pos_real - target_real, target_real,
                               joint_angles, shoulder_real, elbow_real, wrist_real, [self.tool_force]]).astype(np.float32)

    def scratch_reward(self, target_contact_pos: Optional[np.ndarray], tool_force_at_target: float) -> float:
        """5 when the contact point near the target moved more than 1 cm since the last scratch,
        with less than 10 N; updates the last scratch point and the success counter."""
        if (target_contact_pos is not None and np.linalg.norm(target_contact_pos - self.prev_target_contact_pos) > SCRATCH_MIN_MOVE
                and tool_force_at_target < MAX_TARGET_FORCE):
            self.prev_target_contact_pos = np.array(target_contact_pos)
            self.task_success += 1
            return SCRATCH_REWARD
        return 0.0

    def reward_terms(self, action) -> dict:
        end_effector_velocity = float(np.linalg.norm(self.sim.site_linear_velocity(self.ee_site)))
        tool_tip = self.sim.data.site_xpos[self.tool_tip_site]
        return {
            'distance': self.config('distance_weight') * -float(np.linalg.norm(self.target_pos - tool_tip)),
            'action': self.config('action_weight') * -float(np.linalg.norm(action)),
            'scratch': self.config('scratch_reward_weight') * self.scratch_reward(self.target_contact_pos, self.tool_force_at_target),
            'preferences': float(self.human_preferences(end_effector_velocity=end_effector_velocity,
                                                        total_force_on_human=self.total_force_on_human,
                                                        tool_force_at_target=self.tool_force_at_target)),
        }

    def step(self, action):
        action = np.asarray(action)
        self.take_step(action)
        self.update_targets()
        obs = self._get_obs()
        terms = self.reward_terms(action)
        reward = float(sum(terms.values()))
        info = {'total_force_on_human': self.total_force_on_human,
                'task_success': int(self.task_success >= self.config('task_success_threshold')),
                'action_robot_len': self.action_robot_len, 'action_human_len': self.action_human_len,
                'obs_robot_len': self.obs_robot_len, 'obs_human_len': self.obs_human_len,
                'reward_terms': terms}
        truncated = self.iteration >= self.EPISODE_STEPS
        self.render_human()
        return obs, reward, False, truncated, info
