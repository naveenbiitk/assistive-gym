"""Build the capsule human as an MjSpec from :mod:`assistive_mujoco.human.params`.

The spec has all 41 hinge joints of the reference (the reference's link 24 is a
fixed joint and has no counterpart here), at the zero pose. A task that wants a
static human freezes a pose with :func:`assistive_mujoco.core.scene.freeze_joints`,
which is what the PyBullet reference does with mass-0 links.

Masses: each body gets ``mass_fraction * mass`` of the reference (card #85: the real
masses, held against gravity by ``gravcomp`` in the task, never mass 0). Centre of mass
and inertia are those of the body's collision shapes as uniform solids (MuJoCo computes
them from the geoms; :func:`set_inertia_from_geometry`), scaled to that mass. The
reference instead puts the centre of mass at the link frame and uses the inertia of the
shapes' bounding box about that point (Bullet's ``btCompoundShape`` approximation), which
is not a physical body; both are listed in docs/mujoco-migration.md.
"""
from typing import Dict, List, Optional

import numpy as np
import mujoco

from ..core.transforms import quat_from_euler
from .human_params import HumanParams, human_params

DEFAULT_SKIN_RGBA = (0.8, 0.6, 0.4, 1.0)


def set_inertia_from_geometry(spec: mujoco.MjSpec, masses: Dict[str, float]):
    """Give each named body of ``spec`` the given mass, with the centre of mass and inertia
    of its collision geoms as uniform solids (visual geoms do not count).

    MuJoCo computes the geometry part (a compile with unit density on the collision geoms);
    the result is written as an explicit inertial, so the mass is exact in the file."""
    probe = spec.copy()
    for b in probe.bodies:
        b.explicitinertial = False
    for g in probe.geoms:
        g.density = 1000.0 if (g.contype or g.conaffinity) else 0.0
    probe.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_TRUE
    model = probe.compile()
    for name, mass in masses.items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise KeyError(name)
        body = spec.body(name)
        scale = mass / model.body_mass[bid]
        body.explicitinertial = True
        body.mass = mass
        body.ipos = model.body_ipos[bid].copy()
        body.iquat = model.body_iquat[bid].copy()
        body.inertia = model.body_inertia[bid] * scale


def build_human_spec(params: HumanParams, head_collision_files: List[str], head_visual_file: Optional[str],
                     limit_scale: float = 1.0, rgba=DEFAULT_SKIN_RGBA, meshdir: Optional[str] = None) -> mujoco.MjSpec:
    """MjSpec of the human with joints. ``head_collision_files`` are the convex parts of the
    reference's VHACD head mesh (paths relative to ``meshdir``, which the inertia computation
    needs to read the head meshes)."""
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
    if meshdir is not None:
        spec.meshdir = meshdir
    set_inertia_from_geometry(spec, {b.name: b.mass_fraction * params.mass for b in params.bodies})
    return spec


def default_human_spec(gender: str, head_collision_files: List[str], head_visual_file: Optional[str],
                       meshdir: Optional[str] = None) -> mujoco.MjSpec:
    return build_human_spec(human_params(gender), head_collision_files, head_visual_file, meshdir=meshdir)
