"""Franka Panda (``assistive_gym/envs/agents/panda.py``, upstream ``fb799c3``), mounted on the wheelchair
like the Jaco: fixed base, initial arm pose by IK (``ik_random_restarts``). Card #68.

Upstream loads ``panda/panda.urdf`` with ``URDF_USE_SELF_COLLISION`` (Bullet, like MuJoCo, skips a
link and its parent). Arm joints 0-6, end effector and tool joint 11 (``panda_fingercenter``),
gripper joints 9, 10 open to 0.02 m; ``right_gripper_collision_indices`` 7-11. ``panda_joint4``'s
range is [-3.07, -0.07] rad, so 0 is outside it. The URDF's inertia tensors are 1 kg m^2 on
every link (placeholders); the asset has the collision shapes' (``assets/build.py``), as Bullet does.
"""
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .robot import URDFRobot


@dataclass
class Panda(URDFRobot):
    name: str = 'panda'
    asset: str = 'panda/panda.xml'
    base_body: str = 'panda_link0'
    tool_body: str = 'panda_fingercenter'
    end_effector_body: str = 'panda_fingercenter'
    arm_joints: List[str] = field(default_factory=lambda: ['panda_joint%d' % i for i in range(1, 8)])
    gripper_joints: List[str] = field(default_factory=lambda: ['panda_finger_joint1', 'panda_finger_joint2'])
    gripper_pos: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [0.02] * 2, 'feeding': [0.001] * 2, 'drinking': [0.035] * 2, 'bed_bathing': [0.02] * 2,
        'dressing': [0.001] * 2, 'arm_manipulation': [0.02] * 2})
    gripper_bodies: List[str] = field(default_factory=lambda: [
        'panda_link8', 'panda_hand', 'panda_leftfinger', 'panda_rightfinger', 'panda_fingercenter'])
    tool_pos_offset: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [0, 0, 0], 'feeding': [-0.11, 0.0175, 0], 'drinking': [0.05, 0, 0.01], 'bed_bathing': [0, 0, 0],
        'arm_manipulation': [0.075, 0, 0.12]})
    tool_orient_offset: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [0, -np.pi / 2.0, 0], 'feeding': [-0.1, -np.pi / 2.0, np.pi], 'drinking': [0, -np.pi / 2.0, np.pi / 2.0],
        'bed_bathing': [0, -np.pi / 2.0, 0], 'arm_manipulation': [np.pi / 2.0, -np.pi / 2.0, 0]})
    toc_base_pos_offset: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [-0.4, -0.35, 0.2], 'feeding': [-0.4, -0.35, 0.2], 'drinking': [-0.4, -0.35, 0.2],
        'bed_bathing': [-0.05, 1.05, 0.67], 'dressing': [0.35, -0.35, 0.2], 'arm_manipulation': [-0.25, 1.15, 0.67]})
    toc_ee_orient_rpy: Dict[str, list] = field(default_factory=lambda: {
        'scratch_itch': [0, np.pi / 2.0, 0], 'feeding': [-np.pi / 2.0, 0, -np.pi / 2.0], 'drinking': [0, np.pi / 2.0, 0],
        'bed_bathing': [0, np.pi / 2.0, 0], 'dressing': [[0, -np.pi / 2.0, 0]], 'arm_manipulation': [0, np.pi / 2.0, 0]})
    placement: str = 'wheelchair'
    wheelchair_mounted: bool = True
    self_collision: bool = True
    # as the Jaco's mount_bodies: the base, the link turning about the vertical joint-1 axis and the
    # link after the horizontal joint 2, next to a seated person's right hand
    mount_bodies: List[str] = field(default_factory=lambda: ['panda_link0', 'panda_link1', 'panda_link2'])
