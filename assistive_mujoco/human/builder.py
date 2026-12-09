"""Build the capsule human as an MjSpec from :mod:`assistive_mujoco.human.params`.

The spec has all 40 hinge joints of the reference (the reference's link 24 is a
fixed joint and has no counterpart here), at the zero pose. A task that wants a
static human freezes a pose with :func:`assistive_mujoco.core.scene.freeze_joints`,
which is what the PyBullet reference does with mass-0 links.

Masses: each body gets ``mass_fraction * mass`` with its centre of mass at the
body origin, as in the reference (``linkInertialFramePositions`` are all zero).
Inertia is approximated from the bounding box of the body's collision geoms;
the reference lets Bullet compute it from the shape. A frozen human does not use
either; the full human model card (#69) revisits this.
"""
from typing import Dict, List, Optional

import numpy as np
import mujoco

from ..core.transforms import quat_from_euler
from .params import HumanParams, human_params

DEFAULT_SKIN_RGBA = (0.8, 0.6, 0.4, 1.0)


def _geom_half_extents(g) -> np.ndarray:
    """Half extents of a capsule or sphere geom, in the body frame (axis-aligned box approximation)."""
    if g.kind == 'sphere':
        local = np.array([g.radius] * 3)
    elif g.kind == 'capsule':
        local = np.array([g.radius, g.radius, g.radius + g.length / 2.0])
    else:  # mesh: rough head size
        local = np.array([0.08, 0.1, 0.1])
    q = quat_from_euler(g.euler)
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, q)
    return np.abs(rot.reshape(3, 3)) @ local + np.abs(np.asarray(g.pos))


def build_human_spec(params: HumanParams, head_collision_files: List[str], head_visual_file: Optional[str],
                     limit_scale: float = 1.0, rgba=DEFAULT_SKIN_RGBA) -> mujoco.MjSpec:
    """MjSpec of the human with joints. ``head_collision_files`` are the convex parts of the
    reference's VHACD head mesh (paths relative to the spec's meshdir)."""
    spec = mujoco.MjSpec()
    spec.modelname = 'human_%s' % params.gender
    spec.compiler.degree = False
    head_scale = None
    bodies: Dict[str, mujoco.MjsBody] = {}
    for b in params.bodies:
        parent = spec.worldbody if b.parent is None else bodies[b.parent]
        body = parent.add_body(name=b.name, pos=list(b.pos))
        if b.parent is None:
            # Human.init places the chest at (0, 0.03, base_height), upright, in the wheelchair
            body.pos = [0.0, 0.03, params.base_height]
        bodies[b.name] = body
        mass = b.mass_fraction * params.mass
        ext = np.max([_geom_half_extents(g) for g in b.geoms if g.collide], axis=0)
        body.explicitinertial = True
        body.mass = mass
        body.ipos = [0.0, 0.0, 0.0]
        body.inertia = [mass / 3.0 * (ext[1] ** 2 + ext[2] ** 2), mass / 3.0 * (ext[0] ** 2 + ext[2] ** 2),
                        mass / 3.0 * (ext[0] ** 2 + ext[1] ** 2)]
        for j in b.joints:
            scale = limit_scale if j.scaled_by_limit_scale else 1.0
            body.add_joint(name=j.name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=list(j.axis), pos=list(j.anchor),
                           range=[np.deg2rad(j.lower_deg) * scale, np.deg2rad(j.upper_deg) * scale],
                           limited=mujoco.mjtLimited.mjLIMITED_TRUE)
        for g in b.geoms:
            quat = quat_from_euler(g.euler)
            common = dict(pos=list(g.pos), quat=list(quat), rgba=list(rgba))
            if not g.collide:
                common.update(contype=0, conaffinity=0, group=1)
            if g.kind == 'capsule':
                body.add_geom(name=g.name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[g.radius, g.length / 2.0, 0], **common)
            elif g.kind == 'sphere':
                body.add_geom(name=g.name, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[g.radius, 0, 0], **common)
            elif g.kind == 'mesh':
                head_scale = g.scale
                for k, fname in enumerate(head_collision_files):
                    mname = '%s_%d' % (g.mesh, k)
                    spec.add_mesh(name=mname, file=fname, scale=[g.scale] * 3)
                    body.add_geom(name='%s_%d' % (g.name, k), type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname,
                                  group=3, **common)
                if head_visual_file is not None:
                    spec.add_mesh(name=g.visual_mesh, file=head_visual_file, scale=[g.scale] * 3)
                    body.add_geom(name=g.name + '_visual', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=g.visual_mesh,
                                  contype=0, conaffinity=0, group=1, pos=list(g.pos), quat=list(quat), rgba=list(rgba))
            else:
                raise ValueError(g.kind)
    assert head_scale is not None, 'params define no head mesh'
    return spec


def default_human_spec(gender: str, head_collision_files: List[str], head_visual_file: Optional[str]) -> mujoco.MjSpec:
    return build_human_spec(human_params(gender), head_collision_files, head_visual_file)
