"""PR2 (``assistive_gym/envs/agents/pr2.py``, upstream ``fb799c3``), left arm, fixed base placed by
upstream's TOC base search (``Robot.position_robot_toc``). Card #68.

Upstream loads ``PR2/pr2_no_torso_lift_tall.urdf`` with ``URDF_USE_INERTIA_FROM_FILE`` (the only
robot whose URDF inertia Bullet reads) and without self-collision. PyBullet joint indices of the
left arm 64, 65, 66, 68, 69, 71, 72 are the joints below; the end effector and tool joint 76 is
``l_gripper_tool_frame``; the gripper joints 79-82 open to 0.25 rad for ScratchItch;
``left_gripper_collision_indices`` 71-85 are the bodies in :attr:`PR2.gripper_bodies`.
``l_forearm_roll_joint`` and ``l_wrist_roll_joint`` are continuous (upstream's limits +-1e10).

The right arm (``PR2(arm='right')``, card #68 review): joints 42-44, 46, 47, 49, 50, end effector and
tool joint 54 (``r_gripper_tool_frame``, sites ``right_tool_mount`` and ``right_end_effector``), gripper
joints 57-60 and ``right_gripper_collision_indices`` 49-63, with the same gripper opening and tool offsets.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .robot import URDFRobot

RIGHT_ARM = ['r_shoulder_pan_joint', 'r_shoulder_lift_joint', 'r_upper_arm_roll_joint', 'r_elbow_flex_joint',
             'r_forearm_roll_joint', 'r_wrist_flex_joint', 'r_wrist_roll_joint']
LEFT_ARM = ['l_shoulder_pan_joint', 'l_shoulder_lift_joint', 'l_upper_arm_roll_joint', 'l_elbow_flex_joint',
            'l_forearm_roll_joint', 'l_wrist_flex_joint', 'l_wrist_roll_joint']


@dataclass
class PR2(URDFRobot):
    name: str = 'pr2'
    asset: str = 'pr2/pr2.xml'
    base_body: str = 'base_footprint'
    tool_body: str = 'l_gripper_tool_frame'
    end_effector_body: str = 'l_gripper_tool_frame'
    arm_joints: List[str] = field(default_factory=lambda: list(LEFT_ARM))
    gripper_joints: List[str] = field(default_factory=lambda: [
        'l_gripper_l_finger_joint', 'l_gripper_l_finger_tip_joint', 'l_gripper_r_finger_joint', 'l_gripper_r_finger_tip_joint'])
    gripper_pos: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [0.25] * 4, 'feeding': [0.03] * 4, 'drinking': [0.45] * 4, 'bed_bathing': [0.2] * 4,
        'dressing': [0] * 4, 'arm_manipulation': [0.15] * 4})
    gripper_bodies: List[str] = field(default_factory=lambda: [
        'l_wrist_flex_link', 'l_wrist_roll_link', 'l_gripper_palm_link', 'l_gripper_led_frame',
        'l_gripper_motor_accelerometer_link', 'l_gripper_tool_frame', 'l_gripper_motor_slider_link',
        'l_gripper_motor_screw_link', 'l_gripper_l_finger_link', 'l_gripper_l_finger_tip_link', 'l_gripper_r_finger_link',
        'l_gripper_r_finger_tip_link', 'l_gripper_l_finger_tip_frame', 'l_forearm_cam_frame', 'l_forearm_cam_optical_frame'])
    # PR2.reset_joints: both arms posed (the left arm is then moved by the base search)
    reset_pose: Dict[str, float] = field(default_factory=lambda: dict(
        list(zip(RIGHT_ARM, [-1.75, 1.25, -1.5, -0.5, -1, 0, -1])) + list(zip(LEFT_ARM, [1.75, 1.25, 1.5, -0.5, 1, 0, 1]))))
    tool_pos_offset: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [0, 0, 0], 'feeding': [0, -0.03, -0.11], 'drinking': [-0.01, 0, -0.05], 'bed_bathing': [0, 0, 0],
        'arm_manipulation': [0.125, 0, -0.075]})
    tool_orient_offset: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [0, 0, 0], 'feeding': [-0.2, 0, 0], 'drinking': [np.pi / 2.0, 0, 0], 'bed_bathing': [0, 0, 0],
        'arm_manipulation': [np.pi / 2.0, 0, 0]})
    toc_base_pos_offset: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [0.1, 0, 0], 'feeding': [0.1, 0.2, 0], 'drinking': [0.2, 0.2, 0], 'bed_bathing': [-0.1, 0, 0],
        'dressing': [1.7, 0.7, 0], 'arm_manipulation': [-0.3, 0.7, 0]})
    toc_ee_orient_rpy: Dict[str, list] = field(default_factory=lambda: {
        'scratch_itch': [0, 0, 0], 'feeding': [np.pi / 2.0, 0, 0], 'drinking': [0, 0, 0], 'bed_bathing': [0, 0, 0],
        'dressing': [[0, 0, np.pi], [0, 0, np.pi * 3 / 2.0]], 'arm_manipulation': [0, 0, 0]})
    placement: str = 'toc'
    right_arm: Optional[Dict[str, object]] = field(default_factory=lambda: dict(
        arm_joints=list(RIGHT_ARM),
        gripper_joints=['r_gripper_l_finger_joint', 'r_gripper_l_finger_tip_joint', 'r_gripper_r_finger_joint',
                        'r_gripper_r_finger_tip_joint'],
        gripper_bodies=[
            'r_wrist_flex_link', 'r_wrist_roll_link', 'r_gripper_palm_link', 'r_gripper_led_frame',
            'r_gripper_motor_accelerometer_link', 'r_gripper_tool_frame', 'r_gripper_motor_slider_link',
            'r_gripper_motor_screw_link', 'r_gripper_l_finger_link', 'r_gripper_l_finger_tip_link', 'r_gripper_r_finger_link',
            'r_gripper_r_finger_tip_link', 'r_gripper_l_finger_tip_frame', 'r_forearm_cam_frame', 'r_forearm_cam_optical_frame'],
        tool_body='r_gripper_tool_frame', end_effector_body='r_gripper_tool_frame',
        tool_mount_site='right_tool_mount', end_effector_site='right_end_effector'))
