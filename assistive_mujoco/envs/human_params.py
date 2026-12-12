"""Body dimensions and joint table of the capsule human.

Numbers are copied from ``assistive_gym/envs/human_creation.py`` (the PyBullet
reference, 50th-percentile male and female) and from ``assistive_gym/envs/agents/human.py``.

Link numbering. PyBullet numbers the links of the reference human 0..41, one link
per joint; 23 of them are massless helpers that only stack several hinge joints
at one point. MuJoCo lets one body carry several joints, so the port keeps the
18 links that have a shape (plus the chest, which is the base) and puts the
helper joints on them. ``pybullet_link`` on each body is the reference link whose
frame it reproduces, so task code can keep using the reference's names
(``right_shoulder`` is link 5, ``right_elbow`` link 7, ``right_wrist`` link 9).
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

Vec3 = Tuple[float, float, float]


@dataclass(frozen=True)
class GeomDef:
    name: str
    kind: str                      # 'capsule', 'sphere' or 'mesh'
    radius: float = 0.0
    length: float = 0.0            # cylinder part of a capsule (PyBullet "length"/"height")
    pos: Vec3 = (0.0, 0.0, 0.0)
    euler: Vec3 = (0.0, 0.0, 0.0)  # fixed-axis xyz, radians (PyBullet getQuaternionFromEuler)
    mesh: Optional[str] = None     # collision mesh name
    visual_mesh: Optional[str] = None
    scale: float = 1.0
    collide: bool = True


@dataclass(frozen=True)
class JointDef:
    name: str                      # attribute name in the reference, e.g. 'j_right_elbow'
    pybullet_index: int
    axis: Vec3
    lower_deg: float
    upper_deg: float
    anchor: Vec3 = (0.0, 0.0, 0.0)  # in the body frame
    scaled_by_limit_scale: bool = True


@dataclass(frozen=True)
class BodyDef:
    name: str
    parent: Optional[str]
    pos: Vec3                      # frame origin in the parent frame at the zero pose
    mass_fraction: float
    pybullet_link: int             # -1 is the base (chest)
    joints: Tuple[JointDef, ...] = ()
    geoms: Tuple[GeomDef, ...] = ()


@dataclass(frozen=True)
class HumanParams:
    gender: str
    mass: float
    base_height: float             # chest height when seated in the wheelchair (Human.init)
    upperarm: Tuple[float, float]  # (length, radius): used to place the scratch target
    forearm: Tuple[float, float]
    hand_radius: float
    bodies: Tuple[BodyDef, ...] = field(default_factory=tuple)

    def body(self, name: str) -> BodyDef:
        for b in self.bodies:
            if b.name == name:
                return b
        raise KeyError(name)

    def joint_names(self) -> List[str]:
        return [j.name for b in self.bodies for j in b.joints]


# Reference names for links (Human.right_shoulder etc.) -> body names here
LINK_ALIASES: Dict[str, str] = {
    'right_pecs': 'right_pecs', 'right_shoulder': 'right_upperarm', 'right_elbow': 'right_forearm',
    'right_wrist': 'right_hand', 'left_pecs': 'left_pecs', 'left_shoulder': 'left_upperarm',
    'left_elbow': 'left_forearm', 'left_wrist': 'left_hand', 'neck': 'neck', 'head': 'head',
    'stomach': 'waist', 'waist': 'hips', 'right_hip': 'right_thigh', 'right_knee': 'right_shin',
    'right_ankle': 'right_foot', 'left_hip': 'left_thigh', 'left_knee': 'left_shin', 'left_ankle': 'left_foot',
}

_HALF_PI = float(np.pi / 2.0)
_X, _Y, _Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)


def _dims(gender: str, rs: float, hs: float) -> dict:
    """Raw numbers of human_creation.create_human for one gender."""
    if gender == 'male':
        return dict(
            chest=(0.127 * rs, 0.056), shoulders=(0.106 * rs, 0.253 / 8, 0.253 / 2.5 - 0.253 / 16),
            neck=(0.06 * rs, 0.124 * hs, (0.2565 - 0.1415 - 0.025) * hs),
            upperarm=(0.043 * rs, 0.279 * hs), forearm=(0.033 * rs, 0.257 * hs), hand=0.043 * rs,
            waist=(0.1205 * rs, 0.049), hips=(0.1335 * rs, 0.094, -0.08125 * hs),
            thigh=(0.08 * rs, 0.424 * hs), shin=(0.05 * rs, 0.403 * hs),
            foot=(0.05 * rs, 0.215 * hs, (0.0, -0.1, -0.025 * rs)),
            elbow_visual=(0.043 + 0.033) / 2 * rs,
            head_mesh='head_male', head_pos=(0.09, 0.08, -0.07 + 0.01),
            shoulders_p=(0, 0, 0.1415 / 2 * hs), neck_p=(0, 0, 0.1515 * hs),
            head_p=(0, 0, (0.399 - 0.1415 - 0.1205) * hs),
            upperarm_p=(0.106 * rs + 0.073, 0, 0), forearm_p=(0, 0, -0.279 * hs),
            hand_p=(0, 0, -(0.033 * rs + 0.257 * hs)), waist_p=(0, 0, -0.156 * hs),
            hips_p=(0, 0, -0.08125 * hs), thigh_p=(0.08 * rs + 0.009, 0, -0.08125 * hs),
            shin_p=(0, 0, -0.424 * hs), foot_p=(0, 0, -0.403 * hs - 0.025), base_height=0.89,
        )
    if gender == 'female':
        return dict(
            chest=(0.127 * rs, 0.01), shoulders=(0.092 * rs, 0.225 / 8, 0.225 / 2.5 - 0.225 / 16),
            neck=(0.05 * rs, 0.121 * hs, (0.2565 - 0.1415 - 0.025) * hs),
            upperarm=(0.0355 * rs, 0.264 * hs), forearm=(0.027 * rs, 0.234 * hs), hand=0.0355 * rs,
            waist=(0.11 * rs, 0.009), hips=(0.127 * rs, 0.117, -0.15 / 2 * hs),
            thigh=(0.0775 * rs, 0.391 * hs), shin=(0.045 * rs, 0.367 * hs),
            foot=(0.045 * rs, 0.195 * hs, (0.0, -0.09, -0.0225 * rs)),
            elbow_visual=(0.0355 + 0.027) / 2 * rs,
            head_mesh='head_female', head_pos=(-0.089, -0.09, -0.07),
            shoulders_p=(0, 0, 0.132 / 2 * hs), neck_p=(0, 0, 0.132 * hs), head_p=(0, 0, 0.12 * hs),
            upperarm_p=(0.092 * rs + 0.067, 0, 0), forearm_p=(0, 0, -0.264 * hs),
            hand_p=(0, 0, -(0.027 * rs + 0.234 * hs)), waist_p=(0, 0, -0.15 * hs),
            hips_p=(0, 0, -0.15 / 2 * hs), thigh_p=(0.0775 * rs + 0.0145, 0, -0.15 / 2 * hs),
            shin_p=(0, 0, -0.391 * hs), foot_p=(0, 0, -0.367 * hs - 0.045 / 2), base_height=0.86,
        )
    raise ValueError("gender must be 'male' or 'female', got %r" % (gender,))


def human_params(gender: str, mass: Optional[float] = None, radius_scale: float = 1.0,
                 height_scale: float = 1.0) -> HumanParams:
    """The capsule human of the reference, as data. Default sizes are the reference's
    (config.ini: male 78.4 kg, female 62.5 kg, scales 1.0)."""
    d = _dims(gender, radius_scale, height_scale)
    m = mass if mass is not None else (78.4 if gender == 'male' else 62.5)
    neg = lambda v: (-v[0], v[1], v[2])
    twice = lambda v: (2 * v[0], 2 * v[1], 2 * v[2])
    minus = lambda v: (-v[0], -v[1], -v[2])

    def J(name, idx, axis, lo, hi, anchor=(0.0, 0.0, 0.0), scaled=True):
        return JointDef(name, idx, axis, lo, hi, anchor, scaled)

    def arm(side: str, first: int) -> List[BodyDef]:
        s = -1.0 if side == 'right' else 1.0
        r_sh, l_sh, off_sh = d['shoulders']
        r_ua, l_ua = d['upperarm']
        r_fa, l_fa = d['forearm']
        pecs_lim = [(-10, 10), (-10, 30), (-35, 35)] if side == 'right' else [(-10, 10), (-30, 10), (-35, 35)]
        arm_lim = ([(5, 198), (-188, 61), (-90, 90), (-128, 0), (-90, 90), (-81, 90), (-27, 47)] if side == 'right'
                   else [(-198, -5), (-188, 61), (-90, 90), (-128, 0), (-90, 90), (-81, 90), (-47, 27)])
        p = side
        f = first
        return [
            # reference links f, f+1, f+2: the first joint sits one "shoulders_p" below the other two
            BodyDef(p + '_pecs', 'chest', twice(d['shoulders_p']), 0.05, f + 2, joints=(
                J('j_%s_pecs_x' % p, f, _X, *pecs_lim[0], anchor=minus(d['shoulders_p'])),
                J('j_%s_pecs_y' % p, f + 1, _Y, *pecs_lim[1]),
                J('j_%s_pecs_z' % p, f + 2, _Z, *pecs_lim[2])),
                geoms=(GeomDef(p + '_shoulders', 'capsule', r_sh, l_sh, (s * off_sh, 0, 0), (0, _HALF_PI, 0)),)),
            # NOTE the reference calls the first shoulder joint "_x" although its axis is y
            BodyDef(p + '_upperarm', p + '_pecs', (s * d['upperarm_p'][0], 0, 0), 0.033, f + 5, joints=(
                J('j_%s_shoulder_x' % p, f + 3, _Y, *arm_lim[0]),
                J('j_%s_shoulder_y' % p, f + 4, _X, *arm_lim[1]),
                J('j_%s_shoulder_z' % p, f + 5, _Z, *arm_lim[2])),
                geoms=(GeomDef(p + '_upperarm', 'capsule', r_ua, l_ua, (0, 0, -l_ua / 2.0)),)),
            BodyDef(p + '_forearm', p + '_upperarm', d['forearm_p'], 0.019, f + 7, joints=(
                J('j_%s_elbow' % p, f + 6, _X, *arm_lim[3]),
                J('j_%s_forearm' % p, f + 7, _Z, *arm_lim[4])),
                geoms=(GeomDef(p + '_forearm', 'capsule', r_fa, l_fa, (0, 0, -l_fa / 2.0)),
                       GeomDef(p + '_elbow_visual', 'sphere', d['elbow_visual'], pos=(0, 0.01, 0), collide=False))),
            BodyDef(p + '_hand', p + '_forearm', d['hand_p'], 0.0065, f + 9, joints=(
                J('j_%s_wrist_x' % p, f + 8, _X, *arm_lim[5]),
                J('j_%s_wrist_y' % p, f + 9, _Y, *arm_lim[6])),
                geoms=(GeomDef(p + '_hand', 'sphere', d['hand'], pos=(0, 0, -d['hand'])),)),
        ]

    def leg(side: str, first: int) -> List[BodyDef]:
        s = -1.0 if side == 'right' else 1.0
        r_th, l_th = d['thigh']
        r_sh, l_sh = d['shin']
        r_ft, l_ft, p_ft = d['foot']
        lim = ([(-127, 30), (-40, 45), (-45, 40), (0, 130), (-35, 38), (-23, 24), (-43, 35)] if side == 'right'
               else [(-127, 30), (-45, 40), (-40, 45), (0, 130), (-35, 38), (-24, 23), (-35, 43)])
        p, f = side, first
        tp = d['thigh_p']
        return [
            BodyDef(p + '_thigh', 'hips', (s * tp[0], tp[1], tp[2]), 0.105, f + 2, joints=(
                J('j_%s_hip_x' % p, f, _X, *lim[0], scaled=False),
                J('j_%s_hip_y' % p, f + 1, _Y, *lim[1], scaled=False),
                J('j_%s_hip_z' % p, f + 2, _Z, *lim[2], scaled=False)),
                geoms=(GeomDef(p + '_thigh', 'capsule', r_th, l_th, (0, 0, -l_th / 2.0)),)),
            BodyDef(p + '_shin', p + '_thigh', d['shin_p'], 0.0475, f + 3, joints=(
                J('j_%s_knee' % p, f + 3, _X, *lim[3], scaled=False),),
                geoms=(GeomDef(p + '_shin', 'capsule', r_sh, l_sh, (0, 0, -l_sh / 2.0)),)),
            BodyDef(p + '_foot', p + '_shin', d['foot_p'], 0.014, f + 6, joints=(
                J('j_%s_ankle_x' % p, f + 4, _X, *lim[4], scaled=False),
                J('j_%s_ankle_y' % p, f + 5, _Y, *lim[5], scaled=False),
                J('j_%s_ankle_z' % p, f + 6, _Z, *lim[6], scaled=False)),
                geoms=(GeomDef(p + '_foot', 'capsule', r_ft, l_ft, p_ft, (_HALF_PI, 0, 0)),)),
        ]

    r_ch, l_ch = d['chest']
    r_nk, l_nk, z_nk = d['neck']
    r_w, l_w = d['waist']
    r_h, l_h, z_h = d['hips']
    bodies: List[BodyDef] = [
        BodyDef('chest', None, (0, 0, 0), 0.1, -1,
                geoms=(GeomDef('chest', 'capsule', r_ch, l_ch, euler=(0, _HALF_PI, 0)),)),
    ]
    bodies += arm('right', 0)
    bodies += arm('left', 10)
    bodies += [
        BodyDef('neck', 'chest', d['neck_p'], 0.01, 20, joints=(J('j_neck', 20, _X, -10, 20),),
                geoms=(GeomDef('neck', 'capsule', r_nk, l_nk, (0, 0, z_nk)),)),
        BodyDef('head', 'neck', d['head_p'], 0.07, 23, joints=(
            J('j_head_x', 21, _X, -50, 50), J('j_head_y', 22, _Y, -34, 34), J('j_head_z', 23, _Z, -70, 70)),
            geoms=(GeomDef('head', 'mesh', pos=d['head_pos'], euler=(_HALF_PI, 0, 0), mesh=d['head_mesh'] + '_collision',
                           visual_mesh=d['head_mesh'], scale=0.89),)),
        # reference link 24: fixed to the chest
        BodyDef('waist', 'chest', d['waist_p'], 0.0, 24,
                geoms=(GeomDef('waist', 'capsule', r_w, l_w, euler=(0, _HALF_PI, 0)),)),
        BodyDef('hips', 'waist', d['hips_p'], 0.14, 27, joints=(
            J('j_waist_x', 25, _X, -75, 30, scaled=False), J('j_waist_y', 26, _Y, -30, 30, scaled=False),
            J('j_waist_z', 27, _Z, -30, 30, scaled=False)),
            geoms=(GeomDef('hips', 'capsule', r_h, l_h, (0, 0, z_h), (0, _HALF_PI, 0)),)),
    ]
    bodies += leg('right', 28)
    bodies += leg('left', 35)
    # The reference gives link 24 (waist) no mass and link 27 (hips) 0.14 m; the 0.13 m entry
    # sits on helper link 26. Put it on the waist capsule so the total stays m.
    bodies = [b if b.name != 'waist' else BodyDef(b.name, b.parent, b.pos, 0.13, b.pybullet_link, b.joints, b.geoms)
              for b in bodies]
    l_ua, r_ua = d['upperarm'][1], d['upperarm'][0]
    l_fa, r_fa = d['forearm'][1], d['forearm'][0]
    return HumanParams(gender=gender, mass=m, base_height=d['base_height'], upperarm=(l_ua, r_ua),
                       forearm=(l_fa, r_fa), hand_radius=d['hand'], bodies=tuple(bodies))


# Seated pose of the ScratchItch task, as upstream's ScratchItchEnv.reset gives it to
# Human.setup_joints (scratch_itch.py ``joints_positions``, in degrees there); every other
# joint 0. setup_joints clips each value to the joint's limits, which limit_scale shrinks
# (see ``human_creation.SeatedPoser``). The fork used rounded radians (0.5, -1.57, 1.4).
SITTING_POSE: Dict[str, float] = {
    'j_right_shoulder_x': float(np.deg2rad(30)), 'j_right_elbow': float(np.deg2rad(-90)),
    'j_left_elbow': float(np.deg2rad(-90)), 'j_right_hip_x': float(np.deg2rad(-90)),
    'j_right_knee': float(np.deg2rad(80)), 'j_left_hip_x': float(np.deg2rad(-90)),
    'j_left_knee': float(np.deg2rad(80)),
}

# DressingEnv's ``joints_positions`` (dressing.py): the left arm held out, elbow bent.
DRESSING_POSE: Dict[str, float] = {
    'j_right_elbow': float(np.deg2rad(-90)), 'j_left_shoulder_x': float(np.deg2rad(-45)),
    'j_left_elbow': float(np.deg2rad(-90)), 'j_right_hip_x': float(np.deg2rad(-90)),
    'j_right_knee': float(np.deg2rad(80)), 'j_left_hip_x': float(np.deg2rad(-90)),
    'j_left_knee': float(np.deg2rad(80)),
}

# Upstream human.right_arm_joints (indices 0..9): the joints a non-controllable ScratchItch
# human keeps (Human.setup_joints makes every other joint static).
RIGHT_ARM_JOINTS: Tuple[str, ...] = (
    'j_right_pecs_x', 'j_right_pecs_y', 'j_right_pecs_z', 'j_right_shoulder_x', 'j_right_shoulder_y',
    'j_right_shoulder_z', 'j_right_elbow', 'j_right_forearm', 'j_right_wrist_x', 'j_right_wrist_y')
