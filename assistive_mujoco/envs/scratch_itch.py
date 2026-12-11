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
from . import human_scene as human_mod
from .agents import tool as scratcher
from .agents.baxter import Baxter
from .agents.jaco import Jaco
from .agents.panda import Panda
from .agents.pr2 import PR2
from .agents.sawyer import Sawyer
from .agents.stretch import Stretch
from .env import AssistiveMujocoEnv
from .human_params import RIGHT_ARM_JOINTS, human_params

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
# wheelchair_jaco.urdf's arm mount (visual only); upstream loads wheelchair.urdf, without it, for a robot
# that is not wheelchair-mounted (Furniture.init)
WHEELCHAIR_MOUNT_GEOMS = ('furniture/wheelchair_mount_post', 'furniture/wheelchair_mount_bar')
# upstream Robot.position_robot_toc as init_robot_pose calls it (card #68)
TOC_BASE_ORIGIN = np.array([-0.85, -0.4, 0.0])
TOC_ATTEMPTS = 50                      # attempts=50
TOC_EXTRA_ATTEMPTS = 50                # upstream loops until a base pose is valid; the port stops here
TOC_RANDOM_POSITION = 0.5              # m, right_side=True: x in [-0.5, 0], y in [-0.5, 0.5]
TOC_RANDOM_ROTATION = 30.0             # degrees of yaw
TOC_IK_THRESHOLD = 0.03                # ik_random_restarts(success_threshold=0.03)
TOC_IK_ITERATIONS = 100                # max_ik_iterations=100, max_ik_random_restarts=1
# Joint-limited weighting of JLWKI (Robot.joint_limited_weighting)
JLW_PHI, JLW_LAMBDA, JLW_MIN = 0.5, 0.05, 0.001
UNLIMITED = 1e10                       # Agent.update_joint_limits: continuous joints get +-1e10


class InitialPoseError(RuntimeError):
    """reset() found no initial arm pose that keeps the clearance from the person. The env is
    then half reset (no target, no servo targets): call reset() again before step()."""


def joint_limited_weighting(q, lower, upper) -> np.ndarray:
    """Upstream ``Robot.joint_limited_weighting``: the diagonal weights of JLWKI."""
    q, lower, upper = (np.asarray(x, dtype=np.float64) for x in (q, lower, upper))
    qr = 0.5 * (upper - lower)
    w = 1.0 - np.power(JLW_PHI, (qr - np.abs(qr - q + lower)) / (JLW_LAMBDA * qr) + 1)
    return np.maximum(w, JLW_MIN)


def jlwki(jac: np.ndarray, weights: np.ndarray, order: int = 6) -> float:
    """Upstream's joint-limited-weighted kinematic isotropy: ``det(J W J^T)^(1/a) / (tr(J W J^T) / a)``
    with ``a = 6`` (a 6 x n Jacobian)."""
    a = jac @ np.diag(weights) @ jac.T
    det = max(np.linalg.det(a), 0.0)
    return float(np.power(det, 1.0 / order) / (np.trace(a) / order))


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
    # base searches (TOC) or random base draws before InitialPoseError: the fork's card #44
    # init_pose_max_samples (upstream: 3, then it keeps the last sample)
    init_pose_max_samples = 20
    # keyword arguments of robot_class: {'arm': 'right'} gives the PR2's or the Baxter's right arm (card
    # #68 review, finding 1). The registered envs keep upstream's left arm; no right-arm env is registered
    # (upstream's ScratchItch attaches the tool to the left arm, scratch_itch.py:112, right=False).
    robot_kwargs: dict = {}

    @classmethod
    def make_robot(cls):
        return cls.robot_class(**cls.robot_kwargs)

    def __init__(self, **kwargs):
        robot = self.make_robot()
        # upstream obs_robot_len: 23 + controlled joints, without the wheels of a mobile robot
        super().__init__(robot=robot, task=self.task_name, obs_robot_len=23 + len(robot.obs_joints), **kwargs)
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
        """The robot's base pose (PyBullet's base frame: the base link's centre of mass) in the
        compiled model. Wheelchair-mounted robots keep it: ScratchItchEnv.reset puts the base at the
        wheelchair position + toc_base_pos_offset, yaw -pi/2. The others are placed at every reset
        (:meth:`_toc_initial_pose`, :meth:`_mobile_initial_pose`); this is only where they start."""
        offset = np.array(robot.toc_base_pos_offset[cls.task_name], dtype=np.float64)
        if robot.placement == 'wheelchair':
            return np.array(WHEELCHAIR_POS) + offset, quat_from_euler([0, 0, -np.pi / 2.0])
        if robot.placement == 'mobile':
            return offset, quat_from_euler(robot.toc_ee_orient_rpy[cls.task_name])
        return TOC_BASE_ORIGIN + offset, quat_from_euler([0, 0, 0])

    @classmethod
    def build_model(cls, gender: str) -> mujoco.MjModel:
        robot = cls.make_robot()
        spec = scene.new_world(cls.TIME_STEP, (0, 0, cls.GRAVITY), name='scratch_itch_%s_%s' % (robot.name, gender))
        scene.add_floor(spec)
        spec.worldbody.add_light(pos=[0, -1, 3], dir=[0, 0.3, -1], diffuse=[0.8, 0.8, 0.8])
        scene.attach_asset(spec, 'wheelchair/wheelchair.xml', 'furniture/', WHEELCHAIR_POS)
        if not robot.wheelchair_mounted:
            for name in WHEELCHAIR_MOUNT_GEOMS:
                spec.delete(spec.geom(name))
        human_mod.add_human(spec, gender, RIGHT_ARM_JOINTS)
        base_pos, base_quat = cls.robot_base_pose(robot)
        robot.add_to_scene(spec, cls.task_name, base_pos, base_quat)
        scratcher.attach_to_robot(spec, robot, cls.task_name)
        target = spec.worldbody.add_body(name=TARGET_BODY, mocap=True)
        target.add_geom(name='target', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], rgba=[0, 1, 1, 1],
                        contype=0, conaffinity=0, group=1)
        model = spec.compile()
        robot.finalize(model)  # the Stretch's mass overrides
        contact.apply(model)   # solref, solimp, friction (card #81)
        if robot.mobile:
            cls._mobile_contact_settings(model, robot)
        return model

    @staticmethod
    def _mobile_contact_settings(model: mujoco.MjModel, robot):
        """The Stretch's base slides on its caster (upstream friction 0 on the base link) and its
        wheels have Bullet's default 0.5, which Bullet multiplies with the floor's friction. MuJoCo
        takes the larger of a pair's two values unless one geom has a higher priority, so the base
        and wheel geoms get priority 1 and their own friction: 0 on the base, 0.5 x the floor's
        draw on the wheels (set per reset, :meth:`reset`). Their contacts with the person or the
        wheelchair (none expected) then use these values too, as Bullet's products would give 0
        for the base.

        The base's frictionless contact is ``condim=1`` (normal force only; the priority makes
        the pair use it), not friction 0 in a 3-D cone: with the scene's pyramidal cone a
        zero-friction pyramid has four identical edges, and the solver then fed energy into
        the free wheels and the base yaw: in 200 zero-action steps the robot tipped over on all
        6 seeds tried, drifting up to 11.6 m, one seed unstable; with ``condim=1`` the base
        moves under 7 mm and tilts under 0.3 degrees (card #68, ``tools/card68_checks.py
        --only stretch_contact``)."""
        for bname in robot.base_friction_bodies + robot.wheel_bodies:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, robot.n(bname))
            for g in geoms_of_bodies(model, [bid]):
                model.geom_priority[g] = 1
                if bname in robot.base_friction_bodies:
                    model.geom_friction[g] = 0.0
                    model.geom_condim[g] = 1

    def _resolve_ids(self):
        m = self.sim.model
        r = self.robot
        name2id = lambda t, n: mujoco.mj_name2id(m, t, n)
        B, J, S, G = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_SITE, mujoco.mjtObj.mjOBJ_GEOM
        joint_ids = [name2id(J, r.n(j)) for j in r.arm_joints]   # one per action
        self.robot_joint_ids = joint_ids
        # one servo per driven joint (the Stretch: 5 actions, 8 servos)
        self.robot_actuators = np.array([name2id(mujoco.mjtObj.mjOBJ_ACTUATOR, r.n('servo_' + j)) for j in r.servo_joints])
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
        # continuous joints (PR2 rolls, Stretch wheels) have no limits: upstream's +-1e10 / +-inf
        self.robot_lower = np.array([m.jnt_range[j][0] if m.jnt_limited[j] else -np.inf for j in joint_ids])
        self.robot_upper = np.array([m.jnt_range[j][1] if m.jnt_limited[j] else np.inf for j in joint_ids])
        self.robot_obs_qadr = np.array([m.jnt_qposadr[name2id(J, r.n(j))] for j in r.obs_joints])
        self.robot_base_id = name2id(B, r.n(r.base_body))
        self.base_frame_site = None if r.base_frame_site is None else name2id(S, r.n(r.base_frame_site))
        # the base_frame site in the root body (PyBullet's base frame; identity for the Jaco)
        if self.base_frame_site is None:
            self.base_frame_offset = (np.zeros(3), np.array([1.0, 0, 0, 0]))
        else:
            self.base_frame_offset = (m.site_pos[self.base_frame_site].copy(), m.site_quat[self.base_frame_site].copy())
        self.base_free_qadr = None
        if r.mobile:
            self.base_free_qadr = m.jnt_qposadr[name2id(J, r.n('base_free'))]
            self.lift_qadr = m.jnt_qposadr[name2id(J, r.n(r.lift_joint))]
            self.wheel_geoms = geoms_of_bodies(m, [name2id(B, r.n(b)) for b in r.wheel_bodies])
        self.ee_site = name2id(S, r.n(r.end_effector_site))
        self.tool_body = name2id(B, scratcher.BODY)
        self.tool_tip_site = name2id(S, scratcher.TIP_SITE)
        self.tool_target_geoms = {name2id(G, g) for g in scratcher.TARGET_GEOMS}
        tool_bodies = subtree_body_ids(m, self.tool_body)
        robot_bodies = [b for b in subtree_body_ids(m, self.robot_base_id) if b not in tool_bodies]
        self.tool_geoms = geoms_of_bodies(m, tool_bodies)
        self.robot_geoms = geoms_of_bodies(m, robot_bodies)
        self._robot_geom_set = set(self.robot_geoms)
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
        self.ik = None if r.placement == 'mobile' else SiteIK(m, self.sim.data, self.ee_site, joint_ids)
        if r.placement == 'toc':
            self.ee_dofs = np.array([m.jnt_dofadr[j] for j in joint_ids])
            self.jlw_lower = np.where(np.isfinite(self.robot_lower), self.robot_lower, -UNLIMITED)
            self.jlw_upper = np.where(np.isfinite(self.robot_upper), self.robot_upper, UNLIMITED)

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
        if self._robot_self_penetration():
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
        if self.robot.mobile:   # Bullet: wheel 0.5 x floor (see _mobile_contact_settings)
            m.geom_friction[self.wheel_geoms, 0] = self.robot.wheel_friction * draws['floor_friction']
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

        # initial robot pose (ScratchItchEnv.reset -> init_robot_pose): IK from the wheelchair mount
        # (Jaco, Panda), TOC base search (PR2, Baxter, Sawyer) or a random base (Stretch)
        target_ee_pos = np.array([-0.6, 0, 0.8]) + self.np_random.uniform(-0.05, 0.05, size=3)
        target_ee_quat = quat_from_euler(self.robot.toc_ee_orient_rpy[self.task])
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
            self._toc_initial_pose(target_ee_pos, target_ee_quat)
        else:
            self._mobile_initial_pose()
        self.target_ee_pos = target_ee_pos
        mujoco.mj_kinematics(m, d)
        # clearance of the whole robot and tool, mount included (see _initial_pose)
        self.init_human_clearance = self.sim.min_distance(self.robot_geoms + self.tool_geoms, self.human_geoms, 1.0)
        d.qvel[:] = 0
        # servos hold the initial pose (each driven joint's own angle)
        d.ctrl[self.robot_actuators] = d.qpos[self.sim.model.jnt_qposadr[self.sim.model.actuator_trnid[self.robot_actuators, 0]]]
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
        base_pos, base_quat = self.robot_base_frame()
        return obs, {'gender': self.gender, 'impairment': self.impairment, 'limit_scale': float(draws['limit_scale']),
                     'strength': float(draws['strength']), 'human_clearance': float(self.init_human_clearance),
                     # None for the mobile Stretch: no IK runs at its reset (see mobile_reach)
                     'ik_success': None if self.ik_success is None else bool(self.ik_success),
                     'ik_restarts': int(self.ik_restarts),
                     'init_pose_samples': int(self.init_pose_samples),
                     'toc_goals_reached': self.toc_goals_reached,
                     'robot_base_pos': base_pos, 'robot_base_quat': wxyz_to_xyzw(base_quat)}

    # ------------------------------------------------------------------ robot base and placements
    def robot_base_frame(self):
        """PyBullet's robot base pose (the base link's centre-of-mass frame; ``base_frame`` site),
        (w, x, y, z). The observation frame of ``convert_to_realworld``."""
        if self.base_frame_site is None:
            return self.sim.body_pose(self.robot_base_id)
        return self.sim.site_pose(self.base_frame_site)

    def set_robot_base(self, base_pos, base_quat):
        """``Agent.set_base_pos_orient``: put PyBullet's base frame at (base_pos, base_quat) (w, x,
        y, z). A fixed base moves the root body in the model (it is welded to the world); a mobile
        base sets the free joint, with zero velocity. Updates the kinematics."""
        pos, quat = self.robot.root_pose(base_pos, base_quat, offset=self.base_frame_offset)
        m, d = self.sim.model, self.sim.data
        if self.base_free_qadr is None:
            m.body_pos[self.robot_base_id] = pos
            m.body_quat[self.robot_base_id] = quat
        else:
            d.qpos[self.base_free_qadr:self.base_free_qadr + 3] = pos
            d.qpos[self.base_free_qadr + 3:self.base_free_qadr + 7] = quat
            d.qvel[m.jnt_dofadr[m.body_jntadr[self.robot_base_id]]:][:6] = 0
        mujoco.mj_kinematics(m, d)

    def _robot_self_penetration(self) -> bool:
        """Whether two robot geoms that collide under upstream's self-collision rule (Sawyer, Panda:
        ``URDF_USE_SELF_COLLISION`` and their filters) overlap. Upstream does not test this. On the
        Sawyer the TOC search's IK solution put the forearm and wrist 2-16 cm into the pedestal on
        10 of 20 reset seeds; MuJoCo's contacts then pushed the arm out at up to 5.3 rad/s in five
        zero-action steps, and one seed went unstable (card #68, ``tools/card68_checks.py --only
        self_penetration``). The fork rejects such a pose like one touching the person.
        Robots without self-collision (and the Jaco, whose port keeps #67's rule): never. Needs
        the kinematics of the pose; overwrites the contact list (``reset`` recomputes it)."""
        if not getattr(self.robot, 'self_collision', False):
            return False
        m, d = self.sim.model, self.sim.data
        mujoco.mj_collision(m, d)
        robot = self._robot_geom_set
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist < 0 and int(c.geom1) in robot and int(c.geom2) in robot:
                return True
        return False

    def _init_pose_clear(self) -> bool:
        """The clearance test of an initial pose for the robots placed by a base search or a random
        base (the fork's card #44 rule as the Jaco's): the whole robot and the tool keep
        ``human_clearance`` from the person, and nothing touches the wheelchair. Upstream tests only
        contact (``get_closest_points(distance=0)``) and keeps the last sample when all fail."""
        return self._initial_pose_clearance(None) is not None

    def _toc_jlwki(self) -> float:
        """JLWKI of the pose the model holds (the IK solver leaves its kinematics and com positions):
        Jacobian of the end effector (upstream: at the end-effector link's centre of mass, which is
        its frame on every robot here) over the arm joints."""
        jacp, jacr = np.zeros((3, self.sim.model.nv)), np.zeros((3, self.sim.model.nv))
        mujoco.mj_jacSite(self.sim.model, self.sim.data, jacp, jacr, self.ee_site)
        jac = np.vstack([jacp[:, self.ee_dofs], jacr[:, self.ee_dofs]])
        q = self.sim.data.qpos[self.robot_qadr]
        return jlwki(jac, joint_limited_weighting(q, self.jlw_lower, self.jlw_upper))

    def _toc_search(self, goals):
        """Upstream ``Robot.position_robot_toc`` for one arm (``init_robot_pose``'s arguments:
        attempts 50, one IK solve of 100 iterations per goal, success threshold 0.03, right_side,
        base yaw 0 +- 30 degrees). Each attempt draws a base pose around the task's offset, solves
        IK for the start goal (the end-effector pose) and then the three arm joints of the person
        (position only); a base pose counts only if the start goal is reached, and the best has the
        most goals reached, then the largest summed JLWKI. Upstream keeps drawing until one base pose
        counts; the port stops after TOC_EXTRA_ATTEMPTS more. Returns (base_pos, base_quat, q_start,
        goals reached, attempts) or None. The fork also drops a base pose whose start pose makes the
        robot penetrate itself (:meth:`_robot_self_penetration`)."""
        rng = self.np_random
        offset = np.array(self.robot.toc_base_pos_offset[self.task], dtype=np.float64)
        best, attempts = None, 0
        while attempts < TOC_ATTEMPTS or (best is None and attempts < TOC_ATTEMPTS + TOC_EXTRA_ATTEMPTS):
            attempts += 1
            random_pos = np.array([rng.uniform(-TOC_RANDOM_POSITION, 0), rng.uniform(-TOC_RANDOM_POSITION, TOC_RANDOM_POSITION), 0])
            yaw = np.deg2rad(rng.uniform(-TOC_RANDOM_ROTATION, TOC_RANDOM_ROTATION))
            base_pos, base_quat = TOC_BASE_ORIGIN + offset + random_pos, quat_from_euler([0, 0, yaw])
            self.set_robot_base(base_pos, base_quat)
            reached, manipulability, q_start = 0, 0.0, None
            for j, (goal_pos, goal_quat) in enumerate(goals):
                q0 = self.ik.sample_lower + (self.ik.sample_upper - self.ik.sample_lower) * rng.random(len(self.robot_qadr))
                q, pos_err, rot_err = self.ik.solve(goal_pos, goal_quat, q0, max_iters=TOC_IK_ITERATIONS)
                if j == 0 and pos_err < TOC_IK_THRESHOLD and rot_err < TOC_IK_THRESHOLD and self._robot_self_penetration():
                    reached = -1   # the fork's rule: a start pose inside the robot itself does not count
                    break
                if pos_err < TOC_IK_THRESHOLD and rot_err < TOC_IK_THRESHOLD:
                    reached += 1
                    manipulability += self._toc_jlwki()
                    if j == 0:
                        q_start = q.copy()
                elif j == 0:
                    reached = -1   # the start pose cannot be reached from this base
                    break
            if reached > 0 and (best is None or (reached, manipulability) > (best[3], best[4])):
                best = (base_pos, base_quat, q_start, reached, manipulability)
        if best is None:
            return None
        return best[0], best[1], best[2], best[3], attempts

    def _toc_initial_pose(self, target_ee_pos, target_ee_quat):
        """``init_robot_pose`` for the PR2, Baxter and Sawyer: the TOC base search, then the clearance
        test; up to ``init_pose_max_samples`` searches (the fork's card #44 rule; upstream 3 and then
        keeps the last), else :class:`InitialPoseError`."""
        m, d = self.sim.model, self.sim.data
        human = [self.sim.data.xpos[b].copy() for b in (self.shoulder_id, self.elbow_id, self.wrist_id)]
        goals = [(np.asarray(target_ee_pos), np.asarray(target_ee_quat))] + [(p, None) for p in human]
        for sample in range(1, self.init_pose_max_samples + 1):
            found = self._toc_search(goals)
            if found is None:
                continue
            base_pos, base_quat, q, reached, attempts = found
            self.set_robot_base(base_pos, base_quat)
            d.qpos[self.robot_qadr] = q
            mujoco.mj_kinematics(m, d)
            if self._init_pose_clear():
                self.init_pose_samples, self.toc_goals_reached = sample, int(reached)
                self.ik_success, self.ik_restarts = True, attempts
                return
        raise InitialPoseError('reset: none of %d TOC base searches gives a pose that keeps %.2f m from the person '
                               'and clear of the wheelchair' % (self.init_pose_max_samples, self.human_clearance))

    def _mobile_initial_pose(self):
        """``init_robot_pose`` for the mobile Stretch: base at the task's offset +- 0.1 m (x, y), yaw
        from ``toc_ee_orient_rpy`` +- 30 degrees, lift from ``randomize_init_joint_angles``; every
        other driven joint at 0. Up to ``init_pose_max_samples`` draws until the clearance test
        passes (upstream: 3, then keeps the last), else :class:`InitialPoseError`."""
        m, d = self.sim.model, self.sim.data
        rng = self.np_random
        lift = self.robot.lift_joint
        lift_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, self.robot.n(lift))
        for sample in range(1, self.init_pose_max_samples + 1):
            pos = np.array(self.robot.toc_base_pos_offset[self.task], dtype=np.float64)
            pos[:2] += rng.uniform(-0.1, 0.1, size=2)
            rpy = np.array(self.robot.toc_ee_orient_rpy[self.task], dtype=np.float64)
            rpy[2] += rng.uniform(-np.deg2rad(30), np.deg2rad(30))
            self.set_robot_base(pos, quat_from_euler(rpy))
            d.qpos[self.robot_qadr] = 0.0
            d.qpos[self.lift_qadr] = np.clip(self.robot.init_lift(rng, self.task), *m.jnt_range[lift_id])
            servo_qadr = m.jnt_qposadr[m.actuator_trnid[self.robot_actuators, 0]]
            d.qpos[servo_qadr] = np.repeat(d.qpos[self.robot_qadr], self.robot.duplication)
            mujoco.mj_kinematics(m, d)
            if self._init_pose_clear():
                # no IK runs for a mobile robot (upstream init_robot_pose, mobile branch), so reset's
                # info reports ik_success None; mobile_reach checks the reach apart (card #68 review,
                # finding 2)
                self.init_pose_samples = sample
                self.ik_success, self.ik_restarts = None, 0
                return
        raise InitialPoseError('reset: none of %d random Stretch base poses keeps %.2f m from the person and clear '
                               'of the wheelchair' % (self.init_pose_max_samples, self.human_clearance))

    REACH_STARTS = 5   # mobile_reach: the current pose and 4 random ones

    def mobile_reach(self, goal_pos, base_free: bool = True, max_iters: int = 200, damping: float = 1e-2,
                     max_step: float = 0.1, seed: int = 0):
        """A reach check for the mobile Stretch, not part of reset: upstream runs no IK for a mobile
        robot (``init_robot_pose`` draws a random base and lift), and neither does
        :meth:`_mobile_initial_pose` (card #68 review, finding 2). Position-only damped least squares
        of the end effector to ``goal_pos`` from the current state, on a copy of the data (the env's
        state does not change). Variables: the lift, the arm extension (one value on the 4 telescoping
        joints, as the action duplication drives them), the wrist yaw and, with ``base_free``, the
        base's planar pose (x, y and yaw about the vertical, which the differential drive reaches given
        time and room; nothing here checks the path). Joint limits are kept; the base's height, roll and
        pitch stay. :attr:`REACH_STARTS` starts: the current pose, then random joint values in their
        limits (base at the current pose). Returns the smallest position error (m)."""
        if not self.robot.mobile:
            raise ValueError('mobile_reach is for a mobile robot')
        m, r = self.sim.model, self.robot
        J = mujoco.mjtObj.mjOBJ_JOINT
        groups, start = [], 0
        for jname, dup in zip(r.arm_joints, r.duplication):
            joints = r.servo_joints[start:start + dup]
            start += dup
            if jname not in r.wheel_joints:
                groups.append([mujoco.mj_name2id(m, J, r.n(j)) for j in joints])
        qadr = [np.array([m.jnt_qposadr[j] for j in g]) for g in groups]
        dadr = [np.array([m.jnt_dofadr[j] for j in g]) for g in groups]
        lower = np.array([m.jnt_range[g[0]][0] for g in groups])
        upper = np.array([m.jnt_range[g[0]][1] for g in groups])
        free_dof = m.jnt_dofadr[mujoco.mj_name2id(m, J, r.n('base_free'))]
        fq = self.base_free_qadr
        goal = np.asarray(goal_pos, dtype=np.float64)
        rng = np.random.default_rng(seed)
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        d = mujoco.MjData(m)
        best = np.inf
        for k in range(self.REACH_STARTS):
            d.qpos[:] = self.sim.data.qpos
            if k > 0:
                for a, x in zip(qadr, lower + (upper - lower) * rng.random(len(groups))):
                    d.qpos[a] = x
            for _ in range(max_iters):
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                e = goal - d.site_xpos[self.ee_site]
                if np.linalg.norm(e) < 1e-4:
                    break
                mujoco.mj_jacSite(m, d, jacp, jacr, self.ee_site)
                cols = [jacp[:, a].sum(axis=1) for a in dadr]
                if base_free:
                    R = np.zeros(9)
                    mujoco.mju_quat2Mat(R, d.qpos[fq + 3:fq + 7])
                    # x, y translation (world frame dofs) and yaw about the world vertical (the free
                    # joint's rotation dofs are in the body frame: their combination R^T e_z)
                    cols += [jacp[:, free_dof], jacp[:, free_dof + 1], jacp[:, free_dof + 3:free_dof + 6] @ R.reshape(3, 3)[2]]
                Jm = np.stack(cols, axis=1)
                dz = Jm.T @ np.linalg.solve(Jm @ Jm.T + damping ** 2 * np.eye(3), e)
                n = np.abs(dz).max()
                if n > max_step:
                    dz *= max_step / n
                for i, a in enumerate(qadr):
                    d.qpos[a] = np.clip(d.qpos[a[0]] + dz[i], lower[i], upper[i])
                if base_free:
                    g = len(groups)
                    d.qpos[fq:fq + 2] += dz[g:g + 2]
                    turn = np.zeros(4)
                    mujoco.mju_axisAngle2Quat(turn, np.array([0.0, 0.0, 1.0]), dz[g + 2])
                    q = np.zeros(4)
                    mujoco.mju_mulQuat(q, turn, d.qpos[fq + 3:fq + 7].copy())
                    d.qpos[fq + 3:fq + 7] = q
            mujoco.mj_kinematics(m, d)
            best = min(best, float(np.linalg.norm(goal - d.site_xpos[self.ee_site])))
        return best

    def _servo_gravity_feedforward(self):
        """For a robot with gravity (the Stretch): each servo also carries the gravity load on its
        joint at the initial pose, as a constant term inside its force limit. Bullet's position
        motor is a velocity constraint, which supplies whatever force (up to the limit) holds the
        joint; a MuJoCo position servo would sag by load / kp instead (0.4 m for the lift). The load
        is the joint's generalised gravity force at zero velocity minus the compensated part (the
        tool, which has zero gravity as upstream's): the weight above the lift, about 0 for the
        wheels, the horizontal arm and the vertical wrist axis."""
        m, d = self.sim.model, self.sim.data
        mujoco.mj_forward(m, d)
        dofs = m.jnt_dofadr[m.actuator_trnid[self.robot_actuators, 0]]
        m.actuator_biasprm[self.robot_actuators, 0] = d.qfrc_bias[dofs] - d.qfrc_gravcomp[dofs]

    def _set_episode_servos(self, strength):
        """Servos: robot as upstream's Robot (gain 0.05, force 1; the Stretch's own lists); human as
        setup_joints, or a tremor human as take_step drives it (gain 0.05, force 1, targets in
        update_human_targets). A robot with gravity (the Stretch) gets card #68's gravity feedforward
        under the ``independent`` rule only: a ``coupled`` servo is a velocity constraint that supplies
        the holding force itself, up to its limit, as Bullet's motor does."""
        self.set_servo_gains(self.robot_actuators, self.robot.servo_rate, self.robot.servo_force_limit)
        if not self.robot.gravcomp and self.servo_rule != 'coupled':
            self._servo_gravity_feedforward()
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


    def close(self):
        for poser in self._posers.values():
            poser.close()
        self._posers = {}
        self.poser = None
        super().close()


class ScratchItchJacoEnv(ScratchItchEnv):
    robot_class = Jaco


class ScratchItchPR2Env(ScratchItchEnv):
    robot_class = PR2


class ScratchItchBaxterEnv(ScratchItchEnv):
    robot_class = Baxter


class ScratchItchSawyerEnv(ScratchItchEnv):
    robot_class = Sawyer


class ScratchItchStretchEnv(ScratchItchEnv):
    robot_class = Stretch


class ScratchItchPandaEnv(ScratchItchEnv):
    robot_class = Panda
