"""The capsule human in a scene: attach it and freeze a pose.

Reference link names (``Human.right_shoulder`` = link 5 and so on) map to body names
through :data:`assistive_mujoco.human.params.LINK_ALIASES`; the body frame equals the
reference link frame.
"""
from typing import Dict, Optional

import mujoco

from ..core.scene import attach_asset, freeze_joints
from .params import LINK_ALIASES, SITTING_POSE, human_params

PREFIX = 'human/'
GENDERS = ('male', 'female')


def asset_for(gender: str) -> str:
    if gender not in GENDERS:
        raise ValueError("gender must be 'male' or 'female', got %r" % (gender,))
    return 'human/human_%s.xml' % gender


def body_name(link: str) -> str:
    """Body name in the scene for a reference link name, e.g. 'right_shoulder' -> 'human/right_upperarm'."""
    return PREFIX + LINK_ALIASES[link]


def add_frozen_human(spec: mujoco.MjSpec, gender: str, pose: Optional[Dict[str, float]] = None):
    """Attach the human and freeze every joint at ``pose`` (radians; joints not named are 0).
    The reference makes the human static the same way: pose set, every link massless."""
    pose = SITTING_POSE if pose is None else pose
    attach_asset(spec, asset_for(gender), PREFIX)
    names = human_params(gender).joint_names()
    freeze_joints(spec, {PREFIX + k: v for k, v in pose.items()}, [PREFIX + j for j in names])
