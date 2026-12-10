"""ScratchItch on MuJoCo: the robot scratches a random point on the seated person's right arm.

Port of upstream Assistive Gym's ``assistive_gym/envs/scratch_itch.py`` (``fb799c3``, card #85)
for a robot-only task (``ScratchItchJaco-v1``: the human is not controllable). Kept from the
reference:

* observation (30 values for the Jaco), in the robot base frame: tool position and
  orientation quaternion x, y, z, w of the tool's link 1 (``tool_tip``) (3 + 4), tool minus
  target (3), target (3), arm joint angles wrapped to [-pi, pi] (7), right shoulder, elbow
  and wrist positions (3 x 3), total contact force on the tool (1);
* action: 7 joint-target deltas (see ``AssistiveMujocoEnv.take_step``);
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
  closest to the target (:meth:`ScratchItchEnv._initial_pose`). The moving arm and the tool
  always keep 5 cm and nothing touches the wheelchair; with no such solution the reset
  raises :class:`InitialPoseError`.

Differences are listed in docs/mujoco-migration.md.
"""
import colorsys
from typing import Optional

import numpy as np
import mujoco

from ..core import contact, scene
from ..core.ik import SiteIK
from ..core.sim import geoms_of_bodies, subtree_body_ids
from ..core.transforms import quat_from_euler, to_frame, wxyz_to_xyzw, multiply_transforms
from ..human import human as human_mod
from ..human.params import RIGHT_ARM_JOINTS, human_params
from ..robots.jaco import Jaco
from ..tools import scratcher
from .base import AssistiveMujocoEnv

WHEELCHAIR_POS = (0.0, 0.0, 0.06)     # Furniture.init: wheelchair base position
TARGET_BODY = 'target'
SCRATCH_REWARD = 5.0
TARGET_CONTACT_RADIUS = 0.025          # contact within 2.5 cm of the target counts as "at the target"
SCRATCH_MIN_MOVE = 0.01                # the contact point must move more than 1 cm to count as a scratch
MAX_TARGET_FORCE = 10.0                # N
# Upstream human servos (agents/human.py, scratch_itch.py), as PyBullet position gains at the 0.02 s step
HUMAN_REACTIVE_GAIN = 0.01             # setup_joints(reactive_gain=0.01), force 1 * strength
HUMAN_TREMOR_GAIN = 0.05               # Human.motor_gains, used by take_step for a tremor human
HUMAN_TREMOR_FORCE = 1.0               # Human.motor_forces
HUMAN_REACTIVE_FORCE = 1.0             # reactive_force=1 for a non-controllable human (times strength)


class InitialPoseError(RuntimeError):
    """reset() found no initial arm pose that keeps the clearance from the person. The env is
    then half reset (no target, no servo targets): call reset() again before step()."""


def _point_on_capsule(rng, p1, p2, radius, theta_range=(0, np.pi * 2)):
    """``Util.point_on_capsule`` of the reference (same distribution and draw order)."""
    axis = p2 - p1
    length = rng.uniform(radius, np.linalg.norm(axis))
    axis = axis / np.linalg.norm(axis)
    m = np.argmax(np.abs(axis))
    y = np.zeros(3)
    y[(m + 1) % 3] = 1
    ortho = np.cross(axis, y)
    ortho = ortho / np.linalg.norm(ortho)
    normal = np.cross(axis, ortho)
    theta = rng.uniform(theta_range[0], theta_range[1])
    return p1 + length * axis + radius * np.cos(theta) * ortho + radius * np.sin(theta) * normal


class ScratchItchEnv(AssistiveMujocoEnv):
    task_name = 'scratch_itch'
    robot_class = Jaco
    furniture = 'wheelchair'
    human_clearance = 0.05             # reference human_init_clearance (card #44)
    # The reference allows 1000 restarts (x 3 outer attempts) of PyBullet's C++ IK. Here a
    # reachable target needs 1-12 restarts (card #67 log), so 100 bounds the reset time when
    # the target is out of reach.
    ik_max_restarts = 100
    ik_success_threshold = 0.01

    def __init__(self, **kwargs):
        robot = self.robot_class()
        super().__init__(robot=robot, task=self.task_name, obs_robot_len=23 + len(robot.arm_joints), **kwargs)
        self.target_pos = np.zeros(3)
        self.prev_target_contact_pos = np.zeros(3)
        self.total_force_on_human = 0.0
        self.tool_force = 0.0
        self.tool_force_at_target = 0.0
        self.target_contact_pos = None
        self.gender = None
        self.impairment = None
        self._posers = {}
        self.poser = None
        self.human_target_angles = np.zeros(len(RIGHT_ARM_JOINTS))
        self.tremors = np.zeros(len(RIGHT_ARM_JOINTS))

    # ------------------------------------------------------------------ model
    @classmethod
    def robot_base_pose(cls, robot):
        # ScratchItchEnv.reset: base at wheelchair position + toc_base_pos_offset, yaw -pi/2
        pos = np.array(WHEELCHAIR_POS) + np.array(robot.toc_base_pos_offset[cls.task_name])
        return pos, quat_from_euler([0, 0, -np.pi / 2.0])

    @classmethod
    def build_model(cls, gender: str) -> mujoco.MjModel:
        robot = cls.robot_class()
        spec = scene.new_world(cls.TIME_STEP, (0, 0, cls.GRAVITY), name='scratch_itch_%s_%s' % (robot.name, gender))
        scene.add_floor(spec)
        spec.worldbody.add_light(pos=[0, -1, 3], dir=[0, 0.3, -1], diffuse=[0.8, 0.8, 0.8])
        scene.attach_asset(spec, 'wheelchair/wheelchair.xml', 'furniture/', WHEELCHAIR_POS)
        human_mod.add_human(spec, gender, RIGHT_ARM_JOINTS)
        base_pos, base_quat = cls.robot_base_pose(robot)
        robot.add_to_scene(spec, cls.task_name, base_pos, base_quat)
        scratcher.attach_to_robot(spec, robot, cls.task_name)
        target = spec.worldbody.add_body(name=TARGET_BODY, mocap=True)
        target.add_geom(name='target', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], rgba=[0, 1, 1, 1],
                        contype=0, conaffinity=0, group=1)
        model = spec.compile()
        contact.apply(model)   # solref, solimp, friction (card #81)
        return model

    def _resolve_ids(self):
        m = self.sim.model
        r = self.robot
        name2id = lambda t, n: mujoco.mj_name2id(m, t, n)
        B, J, S, G = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_SITE, mujoco.mjtObj.mjOBJ_GEOM
        joint_ids = [name2id(J, r.n(j)) for j in r.arm_joints]
        self.robot_joint_ids = joint_ids
        self.robot_actuators = np.array([name2id(mujoco.mjtObj.mjOBJ_ACTUATOR, r.n('servo_' + j)) for j in r.arm_joints])
        human_joint_ids = [name2id(J, human_mod.PREFIX + j) for j in RIGHT_ARM_JOINTS]
        self.human_joint_ids = human_joint_ids
        self.human_qadr = np.array([m.jnt_qposadr[j] for j in human_joint_ids])
        self.human_dofadr = np.array([m.jnt_dofadr[j] for j in human_joint_ids])
        self.human_actuators = np.array([name2id(mujoco.mjtObj.mjOBJ_ACTUATOR, human_mod.servo_name(j))
                                         for j in RIGHT_ARM_JOINTS])
        self.servo_ids = np.concatenate([self.robot_actuators, self.human_actuators])
        self.servo_dofs = np.array([m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in self.servo_ids])
        self.servo_rate = np.zeros(m.nu)
        self._servo_unit = None
        if self.gender not in self._posers:
            self._posers[self.gender] = human_mod.SeatedPoser(self.gender, m, RIGHT_ARM_JOINTS)
        self.poser = self._posers[self.gender]
        self.robot_qadr = np.array([m.jnt_qposadr[j] for j in joint_ids])
        self.robot_dofadr = np.array([m.jnt_dofadr[j] for j in joint_ids])
        self.robot_lower = np.array([m.jnt_range[j][0] for j in joint_ids])
        self.robot_upper = np.array([m.jnt_range[j][1] for j in joint_ids])
        self.robot_base_id = name2id(B, r.n(r.base_body))
        self.ee_site = name2id(S, r.n(r.end_effector_site))
        self.tool_body = name2id(B, scratcher.BODY)
        self.tool_tip_site = name2id(S, scratcher.TIP_SITE)
        self.tool_target_geoms = {name2id(G, g) for g in scratcher.TARGET_GEOMS}
        tool_bodies = subtree_body_ids(m, self.tool_body)
        robot_bodies = [b for b in subtree_body_ids(m, self.robot_base_id) if b not in tool_bodies]
        self.tool_geoms = geoms_of_bodies(m, tool_bodies)
        self.robot_geoms = geoms_of_bodies(m, robot_bodies)
        mount = {name2id(B, r.n(b)) for b in r.mount_bodies}
        self.robot_mount_geoms = [g for g in self.robot_geoms if m.geom_bodyid[g] in mount]
        self.robot_moving_geoms = [g for g in self.robot_geoms if m.geom_bodyid[g] not in mount]
        human_root = name2id(B, human_mod.PREFIX + 'chest')
        self.human_bodies = subtree_body_ids(m, human_root)
        self.human_geoms = geoms_of_bodies(m, self.human_bodies)
        self.human_visual_geoms = geoms_of_bodies(m, self.human_bodies, collision_only=False)
        self.furniture_geoms = geoms_of_bodies(m, subtree_body_ids(m, name2id(B, 'furniture/wheelchair')))
        self.floor_geom = name2id(G, 'floor')
        self.shoulder_id = name2id(B, human_mod.body_name('right_shoulder'))
        self.elbow_id = name2id(B, human_mod.body_name('right_elbow'))
        self.wrist_id = name2id(B, human_mod.body_name('right_wrist'))
        self.target_mocap = m.body_mocapid[name2id(B, TARGET_BODY)]
        if self.ik is not None:
            self.ik.close()  # the previous reset's solver (possibly on the other gender's simulator)
        self.ik = SiteIK(m, self.sim.data, self.ee_site, joint_ids)

    # ------------------------------------------------------------------ reset
    def _sample_human(self):
        """Draws of build_assistive_env / Human.init / create_human, in the reference's order."""
        rng = self.np_random
        floor_friction = rng.uniform(0.025, 0.5)
        gender = rng.choice(['male', 'female'])
        impairment = rng.choice(['none', 'limits', 'weakness', 'tremor'])
        limit_scale = 1.0 if impairment != 'limits' else rng.uniform(0.5, 1.0)
        strength = 1.0 if impairment != 'weakness' else rng.uniform(0.25, 1.0)
        n_human_joints = 10  # human.right_arm_joints in the reference
        tremors = np.zeros(n_human_joints) if impairment != 'tremor' else rng.uniform(np.deg2rad(-10), np.deg2rad(10), size=n_human_joints)
        value = rng.uniform(0.4, 0.8)  # skin colour: HSV value of (0.8, 0.6, 0.4)
        return dict(floor_friction=float(floor_friction), gender=str(gender), impairment=str(impairment),
                    limit_scale=float(limit_scale), strength=float(strength), tremors=tremors, skin_value=float(value))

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
        # the moving arm keeps >= human_clearance here, so this is the whole robot's clearance up to it
        return self.sim.min_distance(self.robot_mount_geoms, self.human_geoms, self.human_clearance)

    def _initial_pose(self, target_pos, target_quat):
        """Upstream's ``ik_random_restarts`` with the fork's clearance (card #85 review, finding 1).

        Every IK restart's solution that :meth:`_initial_pose_clearance` allows is ranked by,
        in order: no contact with the person (upstream counts an IK success only without any
        contact), target reached, the whole robot's clearance from the person up to 5 cm (with
        contact: the smallest penetration), closeness to the target. The search stops at the
        first solution that reaches the target with the whole robot 5 cm away. With upstream's
        seated pose clipped by ``limit_scale`` below 90/128 (the elbow cannot bend to 90
        degrees) the right hand rests next to the Jaco's link 1 and link 2; link 2 turns about
        joint 2, whose axis is horizontal, so many arm poses move it away, but on some seeds
        none that reaches the target keeps it 5 cm away, and on a few the hand is inside link 1
        (which only turns about the vertical joint-1 axis) at every joint-1 angle of a 5 degree
        grid (card #85 run 3 probe). Those resets
        start closer, and ``info['human_clearance']`` reports the whole robot's clearance.

        Returns (reached, q or None, restarts used); the model holds q's kinematics (or the
        entry pose when q is None)."""
        q_entry = self.sim.data.qpos[self.robot_qadr].copy()
        best_key, best_q, best_reached, used = None, None, False, 0
        for used, q, reached, err in self.ik.solutions(self.np_random, target_pos, target_quat,
                                                       max_restarts=self.ik_max_restarts,
                                                       success_threshold=self.ik_success_threshold):
            clearance = self._initial_pose_clearance(q)
            if clearance is None:
                continue
            key = (clearance > 0.0, reached, min(clearance, self.human_clearance), -err)
            if best_key is None or key > best_key:
                best_key, best_q, best_reached = key, q.copy(), reached
            if reached and clearance >= self.human_clearance:
                break
        self.sim.data.qpos[self.robot_qadr] = q_entry if best_q is None else best_q
        mujoco.mj_kinematics(self.sim.model, self.sim.data)
        return best_reached, best_q, used

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        draws = self._sample_human()
        if options and 'human_draws' in options:
            # parity tests replay a reference reset's human draws (the RNGs differ); the draws
            # above are still made so the rest of the reset uses the same random stream
            draws.update(options['human_draws'])
            draws['tremors'] = np.asarray(draws['tremors'], dtype=np.float64)
        self.gender, self.impairment = draws['gender'], draws['impairment']
        self.human_draws = draws
        self.sim = self._simulator(self.gender)
        self._resolve_ids()
        self.sim.reset()
        m, d = self.sim.model, self.sim.data
        m.geom_friction[self.floor_geom, 0] = draws['floor_friction']
        h, s, _ = colorsys.rgb_to_hsv(0.8, 0.6, 0.4)
        rgb = colorsys.hsv_to_rgb(h, s, draws['skin_value'])
        for g in self.human_visual_geoms:
            m.geom_rgba[g, :3] = rgb

        # seated human (Human.init + setup_joints): limits scaled, pose clipped, right arm live
        self.human_target_angles = self.poser.apply(draws['limit_scale'])
        d.qpos[self.human_qadr] = self.human_target_angles
        # upstream enforce_joint_limits after every physics substep: live joints past a (scaled)
        # limit are set back to it with velocity 0 (card #85 run 4). Upstream does this only for
        # a human in env.agents, and a non-controllable human is added there only with a tremor
        # (env.py:130; the loop is env.py:225-229). Every other impairment keeps the soft limits
        # alone (card #85 run 5; run 4 clamped every impairment).
        if self.impairment == 'tremor':
            self.sim.set_joint_clamp(self.human_joint_ids)
        d.ctrl[self.human_actuators] = self.human_target_angles
        self.tremors = draws['tremors']
        mujoco.mj_kinematics(m, d)

        # initial robot pose (ScratchItchEnv.reset -> init_robot_pose -> ik_random_restarts)
        target_ee_pos = np.array([-0.6, 0, 0.8]) + self.np_random.uniform(-0.05, 0.05, size=3)
        target_ee_quat = quat_from_euler(self.robot.toc_ee_orient_rpy[self.task])
        self.ik_success, q, self.ik_restarts = self._initial_pose(target_ee_pos, target_ee_quat)
        if q is None:
            # Every restart's solution touched the wheelchair or brought the moving arm or the
            # tool within human_clearance of the person. Not expected: on the 125 targets of
            # seeds 0-999 the arm cannot reach, 98-100 of 100 restart solutions pass this test
            # (card #67 run 4).
            raise InitialPoseError('reset: no initial arm pose out of %d IK restarts keeps %.2f m from the '
                                   'person and clear of the wheelchair (target %s)'
                                   % (self.ik_max_restarts, self.human_clearance, np.round(target_ee_pos, 4)))
        self.target_ee_pos = target_ee_pos
        d.qpos[self.robot_qadr] = q
        mujoco.mj_kinematics(m, d)
        # clearance of the whole robot and tool, mount included (see _initial_pose)
        self.init_human_clearance = self.sim.min_distance(self.robot_geoms + self.tool_geoms, self.human_geoms, 1.0)
        d.qvel[:] = 0
        d.ctrl[self.robot_actuators] = q  # servos hold the initial pose
        self.generate_target()
        if self.servo_rule == 'coupled':
            # the servo rows are part of the state's constraint solve: set them before forward()
            self._set_episode_servos(draws['strength'])
        self.sim.forward()
        if self.servo_rule != 'coupled':
            self._set_episode_servos(draws['strength'])   # card #85's order, kept for its numbers
        self.refresh_servo_damping()
        self.prev_target_contact_pos = np.zeros(3)
        self.render_human()  # the state is final here; _get_obs only reads it
        obs = self._get_obs()
        return obs, {'gender': self.gender, 'impairment': self.impairment, 'limit_scale': float(draws['limit_scale']),
                     'strength': float(draws['strength']), 'human_clearance': float(self.init_human_clearance),
                     'ik_success': bool(self.ik_success),
                     'ik_restarts': int(self.ik_restarts)}

    def _set_episode_servos(self, strength):
        """Robot servos as upstream's Robot (gain 0.05, force 1); human servos as setup_joints, or a
        tremor human's as take_step drives them (gain 0.05, force 1, targets in update_human_targets)."""
        self.set_servo_gains(self.robot_actuators, self.robot.servo_rate, self.robot.motor_force_limit)
        if self.impairment == 'tremor':
            self.set_servo_gains(self.human_actuators, HUMAN_TREMOR_GAIN / self.robot.pybullet_timestep,
                                 HUMAN_TREMOR_FORCE)
        else:
            self.set_servo_gains(self.human_actuators, HUMAN_REACTIVE_GAIN / self.robot.pybullet_timestep,
                                 HUMAN_REACTIVE_FORCE * strength)

    def update_human_targets(self):
        """Upstream take_step for a tremor human: the seated pose plus the tremor offsets, with
        the sign alternating every step (+ on even steps; ``iteration`` is already advanced)."""
        if self.impairment == 'tremor':
            sign = 1.0 if self.iteration % 2 == 0 else -1.0
            self.sim.data.ctrl[self.human_actuators] = self.human_target_angles + self.tremors * sign

    def generate_target(self):
        params = human_params(self.gender)
        # reference: male (0.279, 0.043) upper arm, (0.257, 0.033) forearm; female (0.264, 0.0355), (0.234, 0.027)
        limbs = [(self.shoulder_id, params.upperarm), (self.elbow_id, params.forearm)]
        self.limb, (length, radius) = limbs[self.np_random.integers(2)]
        self.target_on_arm = _point_on_capsule(self.np_random, np.zeros(3), np.array([0, 0, -length]), radius)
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
        base_pos, base_quat = self.sim.body_pose(self.robot_base_id)
        real = lambda p, q=None: to_frame(base_pos, base_quat, p, q)
        tool_pos, tool_quat = self.sim.site_pose(self.tool_tip_site)  # upstream tool.get_pos_orient(1)
        tool_pos_real, tool_quat_real = real(tool_pos, tool_quat)
        joint_angles = (self.robot_joint_angles() + np.pi) % (2 * np.pi) - np.pi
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


    def close(self):
        for poser in self._posers.values():
            poser.close()
        self._posers = {}
        self.poser = None
        super().close()


class ScratchItchJacoEnv(ScratchItchEnv):
    robot_class = Jaco
