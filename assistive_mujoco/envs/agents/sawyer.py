"""Sawyer (``assistive_gym/envs/agents/sawyer.py``, upstream ``fb799c3``), one arm, fixed base placed by
upstream's TOC base search. Card #68.

Upstream loads ``sawyer/sawyer.urdf`` with ``URDF_USE_SELF_COLLISION`` and then switches off the
pairs among links 3-23 and between links 0-2 and 0-8 (``Sawyer.init``); :attr:`Sawyer.self_collision_filter`
lists those pairs by link name (MuJoCo, like Bullet, never collides a link with its parent). Arm
joints 3, 8-11, 13, 16 (``right_j0``-``right_j6``); tool joint 18 (``right_gripper_base``, rotated
centre-of-mass frame: site ``tool_mount``), end effector 19 (``right_gripper``); gripper joints 20,
22 open to +-0.015 m; ``head_pan`` (4) is not controlled and stays at 0. The base link's centre of
mass is 0.1 m behind and 0.07 m above its frame, so the base offsets below place that point.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from .robot import URDFRobot
from .baxter import (RETHINK_GRIPPER_POS, RETHINK_TOC_EE_ORIENT_RPY, RETHINK_TOOL_ORIENT_OFFSET,
                     RETHINK_TOOL_POS_OFFSET)

# PyBullet link index -> name (child link of joint i), for the self-collision filter of Sawyer.init
LINKS = ['torso', 'pedestal', 'right_arm_base_link', 'right_l0', 'head', 'screen', 'head_camera', 'right_torso_itb',
         'right_l1', 'right_l2', 'right_l3', 'right_l4', 'right_arm_itb', 'right_l5', 'right_hand_camera', 'right_wrist',
         'right_l6', 'right_hand', 'right_gripper_base', 'right_gripper', 'r_gripper_l_finger', 'r_gripper_l_finger_tip',
         'r_gripper_r_finger', 'r_gripper_r_finger_tip']


def _upstream_filter() -> List[Tuple[Sequence[str], Sequence[str]]]:
    # for i in range(3, 24): for j in range(3, 24): off;  for i in range(0, 3): for j in range(0, 9): off
    return [(LINKS[3:24], LINKS[3:24]), (LINKS[0:3], LINKS[0:9])]


@dataclass
class Sawyer(URDFRobot):
    name: str = 'sawyer'
    asset: str = 'sawyer/sawyer.xml'
    base_body: str = 'base'
    tool_body: str = 'right_gripper_base'
    end_effector_body: str = 'right_gripper'
    arm_joints: List[str] = field(default_factory=lambda: ['right_j%d' % i for i in range(7)])
    gripper_joints: List[str] = field(default_factory=lambda: ['r_gripper_l_finger_joint', 'r_gripper_r_finger_joint'])
    gripper_pos: Dict[str, List[float]] = field(default_factory=lambda: dict(RETHINK_GRIPPER_POS))
    gripper_bodies: List[str] = field(default_factory=lambda: [
        'right_gripper_base', 'r_gripper_l_finger', 'r_gripper_l_finger_tip', 'r_gripper_r_finger', 'r_gripper_r_finger_tip'])
    tool_pos_offset: Dict[str, List[float]] = field(default_factory=lambda: dict(RETHINK_TOOL_POS_OFFSET))
    tool_orient_offset: Dict[str, List[float]] = field(default_factory=lambda: dict(RETHINK_TOOL_ORIENT_OFFSET))
    toc_base_pos_offset: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [-0.1, 0, 0.975], 'feeding': [-0.1, 0.2, 0.975], 'drinking': [-0.1, 0.2, 0.975],
        'bed_bathing': [-0.2, 0, 0.975], 'dressing': [1.8, 0.7, 0.975], 'arm_manipulation': [-0.3, 0.6, 0.975]})
    toc_ee_orient_rpy: Dict[str, list] = field(default_factory=lambda: dict(RETHINK_TOC_EE_ORIENT_RPY))
    placement: str = 'toc'
    self_collision: bool = True
    self_collision_filter: List[Tuple[Sequence[str], Sequence[str]]] = field(default_factory=_upstream_filter)
