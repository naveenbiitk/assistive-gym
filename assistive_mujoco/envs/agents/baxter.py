"""Baxter (``assistive_gym/envs/agents/baxter.py``, upstream ``fb799c3``), left arm, fixed base placed
by upstream's TOC base search. Card #68.

Upstream loads ``baxter/baxter_custom.urdf`` without self-collision. Left arm PyBullet joints 34-38,
40, 41; tool joint 47 (``left_gripper_base``, whose centre-of-mass frame is rotated: the tool is
attached there, site ``tool_mount``), end effector 48 (``left_gripper``); gripper joints 49, 51 open
to +-0.015 m; ``left_gripper_collision_indices`` 47, 49-52. Upstream sets ``half_range=True`` for
its IK's null space, which the port's IK has no use for.

The right arm (``Baxter(arm='right')``, card #68 review): joints 12-16, 18, 19, tool joint 25
(``right_gripper_base``, site ``right_tool_mount``), end effector 26 (``right_gripper``, site
``right_end_effector``), gripper joints 27, 29 and ``right_gripper_collision_indices`` 25, 27-30, with the
same gripper opening and tool offsets.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .robot import URDFRobot

RIGHT_ARM = ['right_s0', 'right_s1', 'right_e0', 'right_e1', 'right_w0', 'right_w1', 'right_w2']
LEFT_ARM = ['left_s0', 'left_s1', 'left_e0', 'left_e1', 'left_w0', 'left_w1', 'left_w2']

# shared by Baxter and Sawyer (Rethink grippers): agents/baxter.py and agents/sawyer.py have the same values
RETHINK_GRIPPER_POS = {'scratch_itch': [0.015, -0.015], 'feeding': [0, 0], 'drinking': [0.025, -0.025],
                       'bed_bathing': [0.0125, -0.0125], 'dressing': [0, 0], 'arm_manipulation': [0.01, -0.01]}
RETHINK_TOOL_POS_OFFSET = {'scratch_itch': [0, 0.125, 0], 'feeding': [-0.1, 0.12, -0.02], 'drinking': [0.05, 0.125, 0],
                           'bed_bathing': [0, 0.1175, 0], 'arm_manipulation': [0.075, 0.235, 0]}
RETHINK_TOOL_ORIENT_OFFSET = {'scratch_itch': [0, 0, np.pi / 2.0], 'feeding': [np.pi / 2.0 - 0.1, 0, np.pi / 2.0],
                              'drinking': [0, 0, np.pi / 2.0], 'bed_bathing': [np.pi / 2.0, 0, np.pi / 2.0],
                              'arm_manipulation': [0, 0, np.pi / 2.0]}
RETHINK_TOC_EE_ORIENT_RPY = {'scratch_itch': [0, np.pi / 2.0, 0], 'feeding': [np.pi / 2.0, 0, np.pi / 2.0],
                             'drinking': [0, -np.pi / 2.0, np.pi], 'bed_bathing': [0, np.pi / 2.0, 0],
                             'dressing': [[0, -np.pi / 2.0, 0], [np.pi / 2.0, -np.pi / 2.0, 0]],
                             'arm_manipulation': [0, -np.pi / 2.0, np.pi]}


@dataclass
class Baxter(URDFRobot):
    name: str = 'baxter'
    asset: str = 'baxter/baxter.xml'
    base_body: str = 'base'
    tool_body: str = 'left_gripper_base'
    end_effector_body: str = 'left_gripper'
    arm_joints: List[str] = field(default_factory=lambda: list(LEFT_ARM))
    gripper_joints: List[str] = field(default_factory=lambda: ['l_gripper_l_finger_joint', 'l_gripper_r_finger_joint'])
    gripper_pos: Dict[str, List[float]] = field(default_factory=lambda: dict(RETHINK_GRIPPER_POS))
    gripper_bodies: List[str] = field(default_factory=lambda: [
        'left_gripper_base', 'l_gripper_l_finger', 'l_gripper_l_finger_tip', 'l_gripper_r_finger', 'l_gripper_r_finger_tip'])
    # Baxter.reset_joints: both arms posed
    reset_pose: Dict[str, float] = field(default_factory=lambda: dict(
        list(zip(RIGHT_ARM, [-0.75, 1, -0.5, 0.5, -1, -0.5, 0])) + list(zip(LEFT_ARM, [0.75, 1, 0.5, 0.5, 1, -0.5, 0]))))
    tool_pos_offset: Dict[str, List[float]] = field(default_factory=lambda: dict(RETHINK_TOOL_POS_OFFSET))
    tool_orient_offset: Dict[str, List[float]] = field(default_factory=lambda: dict(RETHINK_TOOL_ORIENT_OFFSET))
    toc_base_pos_offset: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [0, 0, 0.925], 'feeding': [0, 0.2, 0.925], 'drinking': [0, 0.2, 0.925],
        'bed_bathing': [-0.2, 0, 0.925], 'dressing': [1.7, 0.7, 0.925], 'arm_manipulation': [-0.3, 0.6, 0.925]})
    toc_ee_orient_rpy: Dict[str, list] = field(default_factory=lambda: dict(RETHINK_TOC_EE_ORIENT_RPY))
    placement: str = 'toc'
    right_arm: Optional[Dict[str, object]] = field(default_factory=lambda: dict(
        arm_joints=list(RIGHT_ARM),
        gripper_joints=['r_gripper_l_finger_joint', 'r_gripper_r_finger_joint'],
        gripper_bodies=['right_gripper_base', 'r_gripper_l_finger', 'r_gripper_l_finger_tip', 'r_gripper_r_finger',
                        'r_gripper_r_finger_tip'],
        tool_body='right_gripper_base', end_effector_body='right_gripper',
        tool_mount_site='right_tool_mount', end_effector_site='right_end_effector'))
