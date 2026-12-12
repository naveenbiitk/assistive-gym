"""Hello Robot Stretch (``assistive_gym/envs/agents/stretch.py``, upstream ``fb799c3``), the mobile
robot of ScratchItch (``Stretch('wheel_left')``). Card #68.

Upstream, kept here:

* free base on two wheels, with gravity (``ScratchItchEnv.reset`` zeroes the gravity of a robot that
  is not mobile only); masses overridden in ``Stretch.init``: every link with a mass gets 0.1 kg,
  the base and both wheels 10 kg (32.5 kg in all); Bullet rescales the inertia with the mass
  (card #68 check), and so does :meth:`Stretch.finalize`. The base link's friction is 0
  (``set_friction(self.base, 0)``): it slides on its caster;
* 5 actions: right wheel, left wheel, lift, arm extension, wrist yaw (PyBullet joints 0, 1, 3, 5,
  9), with ``action_multiplier`` [3, 3, 2, 1, 2]. The URDF models the telescoping arm as 4 prismatic
  joints (5-8); upstream's ``take_step`` builds the 5 targets from the 5 measured joints and then
  repeats the arm's target 4 times (``action_duplication`` [1, 1, 1, 4, 1]), giving 8 targets for
  ``all_controllable_joints`` [0, 1, 3, 5, 6, 7, 8, 9] with gains [0.1, 0.1, 0.01, 0.025 x 5] and
  forces [10, 10, 20, 10 x 5]. The port does the same explicitly (``servo_joint_names``,
  ``action_duplication``): the action space has 5 values and there are 8 servos (the "8 vs 5" shape
  bug of ``ArmManipulationStretch-v1`` in the fork, card #30, came from mixing the two lengths);
* observation: the controlled joints without the wheels (lift, arm_l3, wrist yaw);
* initial pose (``init_robot_pose``, mobile branch): base at the task's offset +-0.1 m in x and y,
  yaw pi/2 +-30 degrees, lift at 0.75 +-0.1 m (``randomize_init_joint_angles``); every other joint at
  0 except the gripper (0.1 rad).

The tool joint and end effector are joint 15 (``link_grasp_center``); upstream disables tool
contacts with links 0-35, i.e. every link but the base.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import mujoco

from .robot import Robot

ARM_SEGMENTS = ['joint_arm_l3', 'joint_arm_l2', 'joint_arm_l1', 'joint_arm_l0']
# every link of stretch_uncalibrated.urdf but base_link (PyBullet links 0-35)
LINKS = ['link_right_wheel', 'link_left_wheel', 'link_mast', 'link_lift', 'link_arm_l4', 'link_arm_l3', 'link_arm_l2',
         'link_arm_l1', 'link_arm_l0', 'link_wrist_yaw', 'link_gripper', 'link_gripper_finger_left',
         'link_gripper_fingertip_left', 'link_gripper_finger_right', 'link_gripper_fingertip_right', 'link_grasp_center',
         'link_aruco_top_wrist', 'link_aruco_inner_wrist', 'link_aruco_shoulder', 'link_head', 'link_head_pan',
         'link_head_tilt', 'camera_bottom_screw_frame', 'camera_link', 'camera_depth_frame', 'camera_depth_optical_frame',
         'camera_infra1_frame', 'camera_infra1_optical_frame', 'camera_infra2_frame', 'camera_infra2_optical_frame',
         'camera_color_frame', 'camera_color_optical_frame', 'respeaker_base', 'link_aruco_right_base',
         'link_aruco_left_base', 'laser']
LINK_MASS = 0.1          # Stretch.init: every link with a mass
HEAVY_MASS = 10.0        # Stretch.init: base (-1) and links 0, 1 (the wheels)
HEAVY_BODIES = ('base_link', 'link_right_wheel', 'link_left_wheel')


@dataclass
class Stretch(Robot):
    name: str = 'stretch'
    asset: str = 'stretch/stretch.xml'
    base_body: str = 'base_link'
    tool_body: str = 'link_grasp_center'
    end_effector_body: str = 'link_grasp_center'
    arm_joints: List[str] = field(default_factory=lambda: [
        'joint_right_wheel', 'joint_left_wheel', 'joint_lift', 'joint_arm_l3', 'joint_wrist_yaw'])
    wheel_joints: List[str] = field(default_factory=lambda: ['joint_right_wheel', 'joint_left_wheel'])
    servo_joint_names: List[str] = field(default_factory=lambda: (
        ['joint_right_wheel', 'joint_left_wheel', 'joint_lift'] + ARM_SEGMENTS + ['joint_wrist_yaw']))
    action_duplication: List[int] = field(default_factory=lambda: [1, 1, 1, 4, 1])
    action_multiplier: List[float] = field(default_factory=lambda: [3, 3, 2, 1, 2])
    pybullet_position_gain: List[float] = field(default_factory=lambda: [0.1] * 2 + [0.01] + [0.025] * 5)
    motor_force_limit: List[float] = field(default_factory=lambda: [10] * 2 + [20] + [10] * 5)
    gripper_joints: List[str] = field(default_factory=lambda: ['joint_gripper_finger_left', 'joint_gripper_finger_right'])
    gripper_pos: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [0.1, 0.1], 'feeding': [0, 0], 'drinking': [0.2, 0.2], 'bed_bathing': [0.1, 0.1],
        'dressing': [0, 0], 'arm_manipulation': [0.1, 0.1]})
    gripper_bodies: List[str] = field(default_factory=lambda: list(LINKS))
    tool_pos_offset: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [0, 0, 0], 'feeding': [0.1, 0, -0.02], 'drinking': [0, 0, -0.05], 'bed_bathing': [0, 0, 0],
        'arm_manipulation': [0.11, 0, -0.07]})
    tool_orient_offset: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [0, 0, 0], 'feeding': [np.pi / 2.0 - 0.1, 0, -np.pi / 2.0], 'drinking': [np.pi / 2.0, 0, 0],
        'bed_bathing': [0, 0, 0], 'arm_manipulation': [np.pi / 2.0, 0, 0]})
    toc_base_pos_offset: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [-1.0, -0.1, 0.09], 'feeding': [-0.9, -0.3, 0.09], 'drinking': [-0.9, -0.3, 0.09],
        'bed_bathing': [-1.1, -0.1, 0.09], 'dressing': [0.75, -0.4, 0.09], 'arm_manipulation': [-1.3, 0.1, 0.09]})
    toc_ee_orient_rpy: Dict[str, list] = field(default_factory=lambda: {
        'scratch_itch': [0, 0, np.pi / 2.0], 'feeding': [0, 0, np.pi / 2.0], 'drinking': [0, 0, np.pi / 2.0],
        'bed_bathing': [0, 0, np.pi / 2.0], 'dressing': [[0, 0, -np.pi / 2.0]], 'arm_manipulation': [0, 0, np.pi / 2.0]})
    placement: str = 'mobile'
    mobile: bool = True
    gravcomp: bool = False
    lift_joint: str = 'joint_lift'
    base_friction_bodies: List[str] = field(default_factory=lambda: ['base_link'])
    wheel_bodies: List[str] = field(default_factory=lambda: ['link_right_wheel', 'link_left_wheel'])
    wheel_friction: float = 0.5     # Bullet's default lateral friction, multiplied with the floor's

    def init_lift(self, rng: np.random.Generator, task: str) -> float:
        """Stretch.randomize_init_joint_angles: lift at 0.75 (0.95 for bed bathing, dressing) +- 0.1 m."""
        return (0.95 if task in ('bed_bathing', 'dressing') else 0.75) + rng.uniform(-0.1, 0.1)

    def finalize(self, model: mujoco.MjModel):
        """Upstream's mass overrides, with each body's inertia scaled by the mass ratio (Bullet
        recomputes the inertia from the collision shape for the new mass, which scales it the same way)."""
        for b in range(model.nbody):
            name = model.body(b).name
            if not name.startswith(self.prefix):
                continue
            local = name[len(self.prefix):]
            if local in HEAVY_BODIES:
                new = HEAVY_MASS
            elif model.body_mass[b] > 0:
                new = LINK_MASS
            else:
                continue
            ratio = new / model.body_mass[b]
            model.body_mass[b] = new
            model.body_inertia[b] *= ratio
        mujoco.mj_setConst(model, mujoco.MjData(model))

    REACH_STARTS = 5   # mobile_reach: the current pose and 4 random ones

    def mobile_reach(self, goal_pos, base_free: bool = True, max_iters: int = 200, damping: float = 1e-2,
                     max_step: float = 0.1, seed: int = 0, *, starts: Optional[int] = None):
        """A reach check for the mobile Stretch, not part of reset: upstream runs no IK for a mobile
        robot (``init_robot_pose`` draws a random base and lift), and neither does
        :meth:`mobile_initial_pose` (card #68 review, finding 2). Position-only damped least squares
        of the end effector to ``goal_pos`` from the current state, on a copy of the data (the env's
        state does not change). Variables: the lift, the arm extension (one value on the 4 telescoping
        joints, as the action duplication drives them), the wrist yaw and, with ``base_free``, the
        base's planar pose (x, y and yaw about the vertical, which the differential drive reaches given
        time and room; nothing here checks the path). Joint limits are kept; the base's height, roll and
        pitch stay. ``starts`` (default :attr:`REACH_STARTS`) starts: the current pose, then random joint values
        in their limits (base at the current pose). A subclass of the env may override ``REACH_STARTS`` at class level:
        ``env.mobile_reach`` then lends that value to this robot for the call, so it is read here as ``self.REACH_STARTS``
        and an override of this method needs no ``starts`` parameter (card #118, Codex rounds 5 and 6). Returns the smallest
        position error (m)."""
        m = self.sim.model
        J = mujoco.mjtObj.mjOBJ_JOINT
        groups, start = [], 0
        for jname, dup in zip(self.arm_joints, self.duplication):
            joints = self.servo_joints[start:start + dup]
            start += dup
            if jname not in self.wheel_joints:
                groups.append([mujoco.mj_name2id(m, J, self.n(j)) for j in joints])
        qadr = [np.array([m.jnt_qposadr[j] for j in g]) for g in groups]
        dadr = [np.array([m.jnt_dofadr[j] for j in g]) for g in groups]
        lower = np.array([m.jnt_range[g[0]][0] for g in groups])
        upper = np.array([m.jnt_range[g[0]][1] for g in groups])
        free_dof = m.jnt_dofadr[mujoco.mj_name2id(m, J, self.n('base_free'))]
        fq = self.base_free_qadr
        goal = np.asarray(goal_pos, dtype=np.float64)
        rng = np.random.default_rng(seed)
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        d = mujoco.MjData(m)
        best = np.inf
        for k in range(self.REACH_STARTS if starts is None else starts):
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
