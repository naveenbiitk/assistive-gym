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
from typing import Dict, List

import numpy as np
import mujoco

from .robot import URDFRobot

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
class Stretch(URDFRobot):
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
