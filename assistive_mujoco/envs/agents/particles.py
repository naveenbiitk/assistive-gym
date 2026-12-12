"""Food and water (card #70): small free spheres, upstream's ``create_spheres`` bodies.

Upstream (``envs/env.py`` ``create_spheres``, ``feeding.py``, ``drinking.py``) makes 8 food or 64 water
spheres of radius 5 mm and 1 g, each its own multibody with a collision sphere, under world
gravity, colliding with everything and with one another. Upstream keeps no object for them beyond
the list; here one :class:`Particles` agent owns all of a scene's spheres.

Contacts: the particle geoms have priority 1, so a contact of a particle with any other geom uses
the particle's ``solref``, ``solimp``, friction and ``condim`` (:meth:`Particles.finalize`, after
``core.contact.apply``). ``solref`` is MuJoCo's stiffest stable value, 2 physics time steps.

Food is a free body with upstream's friction (0.25 against the spoon, the person and the other
pieces). **A drop of water keeps that friction but does not turn** (``rotates=False``): three
translation joints instead of a free joint. A turning sphere can roll where one that cannot has to
overcome friction, so this is a departure (card #70). ``frictionless=True`` (``condim`` 1) is faster
still, but water then leaves the cup far more readily when it is moved fast; no task uses it.
``tools/particle_checks.py --only speed,paired --water rolling|slide|frictionless`` measures all three.

Why turning drops are slow, measured (card #70 review 1, hub ``experiments/files/2026-12-12-card70-review1/cost/``,
Jaco Drinking): 64 turning drops make 391 degrees of freedom against 199, with 210 contacts against 202, and
MuJoCo's Newton solver takes 13.0 ms per physics step in its constraint stage against 2.4 ms (3.1 against 13.6 env
steps/s). Sparse or dense Jacobian, islands, tolerance and damping on the spin change nothing (dense is far worse);
the projected Gauss-Seidel solver with 20 iterations (``MouthTaskEnv.SOLVER = 'pgs'``) brings it to 11 env
steps/s. It does not make the drops behave like the translation-only ones: with the Stretch, turning drops leave the
cup far more often than sliding ones with every solver tried (Newton or PGS), so water stays as it is. To use turning
drops: ``PARTICLES_ROTATE = True`` with ``SOLVER = 'pgs'``, ``SOLVER_ITERATIONS = 20`` on the env class.
"""
from contextlib import contextmanager
from typing import Optional, Sequence

import numpy as np
import mujoco

from ...core import contact
from .agent import Agent

RADIUS = 0.005           # m (feeding.py food_radius, drinking.py water_radius)
MASS = 0.001             # kg
INERTIA = 1e-8           # kg m^2, 2/5 m r^2 (Bullet's value for the sphere)
COLORS = {  # feeding.py's four food colours, drinking.py's water blue
    'food': ((60 / 256., 186 / 256., 84 / 256., 1), (244 / 256., 194 / 256., 13 / 256., 1),
             (219 / 256., 50 / 256., 54 / 256., 1), (72 / 256., 133 / 256., 237 / 256., 1)),
    'water': ((0.25, 0.5, 1.0, 1),),
}


class Particles(Agent):
    prefix = 'particle/'

    def __init__(self, count: int, kind: str, radius: float = RADIUS, mass: float = MASS,
                 rotates: bool = True, frictionless: bool = False):
        if kind not in COLORS:
            raise ValueError('particle kind must be one of %s' % (sorted(COLORS),))
        self.count, self.kind = int(count), kind
        self.radius, self.mass = float(radius), float(mass)
        self.rotates, self.frictionless = bool(rotates), bool(frictionless)

    def add_to_scene(self, spec: mujoco.MjSpec):
        colors = COLORS[self.kind]
        for k in range(self.count):
            body = spec.worldbody.add_body(name=self.n(str(k)), mass=self.mass, ipos=[0, 0, 0],
                                           inertia=[INERTIA * self.mass / MASS] * 3)
            body.explicitinertial = True
            body.pos = [0.02 * k, 5.0, 3.0]       # out of everything's way until reset places them
            if self.rotates:
                body.add_freejoint(name=self.n(str(k)))
            else:                      # translation only: qpos is the offset from body.pos
                for axis, direction in zip('xyz', np.eye(3)):
                    body.add_joint(name=self.n('%d_%s' % (k, axis)), type=mujoco.mjtJoint.mjJNT_SLIDE,
                                   axis=list(direction))
            body.add_geom(name=self.n(str(k)), type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[self.radius, 0, 0],
                          rgba=list(colors[k % len(colors)]))

    def finalize(self, model: mujoco.MjModel):
        """Particle contact settings in a compiled scene (call after ``core.contact.apply``)."""
        geoms = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, self.n(str(k))) for k in range(self.count)]
        for g in geoms:
            model.geom_priority[g] = 1
            model.geom_solref[g] = (2.0 * model.opt.timestep, 1.0)
            model.geom_solimp[g] = contact.SOLIMP
            model.geom_friction[g] = contact.FRICTION
            model.geom_condim[g] = 1 if self.frictionless else 3

    @contextmanager
    def stiffness(self, timestep: float):
        """Within the block the particles' contacts are as stiff as a physics step of ``timestep``
        allows (``solref`` 2 steps)."""
        solref = self.sim.model.geom_solref
        before = solref[self.geoms].copy()
        solref[self.geoms, 0] = 2.0 * timestep
        try:
            yield
        finally:
            solref[self.geoms] = before

    def bind(self, sim):
        super().bind(sim)
        m = sim.model
        J, B, G = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM
        names = [str(k) for k in range(self.count)]
        self.bodies = np.array([self.name2id(B, k) for k in names], dtype=int)
        self.geoms = np.array([self.name2id(G, k) for k in names], dtype=int)
        joints = [self.name2id(J, k if self.rotates else k + '_x') for k in names]
        self.qadr = np.array([m.jnt_qposadr[j] for j in joints], dtype=int)    # position: qadr .. qadr + 2
        self.dofadr = np.array([m.jnt_dofadr[j] for j in joints], dtype=int)   # velocity: dofadr .. + 2
        # what qpos is measured from: the body's place for slide joints, the world for a free joint
        self.origin = np.zeros((self.count, 3)) if self.rotates else m.body_pos[self.bodies].copy()
        self.ndof = 6 if self.rotates else 3

    def reset(self):
        """Give every particle its collisions and gravity back (:meth:`park` takes them away)."""
        m = self.sim.model
        m.geom_contype[self.geoms] = 1
        m.geom_conaffinity[self.geoms] = 1
        m.body_gravcomp[self.bodies] = 0.0

    def place(self, positions: Sequence, indices=None, velocities: Optional[Sequence] = None,
              angular_velocities: Optional[Sequence] = None):
        """Put the particles (all, or ``indices``) at ``positions``, at rest or, with ``velocities``
        (world frame, m/s) and ``angular_velocities`` (world frame, rad/s; ignored by drops that do not
        turn), moving. Orientation is the identity. The caller runs ``mj_kinematics`` or a forward pass
        afterwards."""
        d = self.sim.data
        idx = np.arange(self.count) if indices is None else np.asarray(indices, dtype=int)
        for n, (k, pos) in enumerate(zip(idx, np.asarray(positions, dtype=np.float64))):
            q, v = self.qadr[k], self.dofadr[k]
            d.qpos[q:q + 3] = pos - self.origin[k]
            d.qvel[v:v + self.ndof] = 0.0
            if velocities is not None:
                d.qvel[v:v + 3] = velocities[n]
            if self.rotates:
                d.qpos[q + 3:q + 7] = (1.0, 0.0, 0.0, 0.0)       # world frame = body frame: spin as given
                if angular_velocities is not None:
                    d.qvel[v + 3:v + 6] = angular_velocities[n]

    def park(self, k: int, pos):
        """Take particle ``k`` out of the scene, as upstream does with a particle that reached the
        mouth (``set_base_pos_orient`` 1-2 km away). It also loses its collisions and its weight: in
        Bullet it keeps falling there beside the 30 m floor box, while MuJoCo's floor plane is
        infinite and would catch it."""
        m = self.sim.model
        m.geom_contype[self.geoms[k]] = 0
        m.geom_conaffinity[self.geoms[k]] = 0
        m.body_gravcomp[self.bodies[k]] = 1.0
        self.place([pos], [k])

    def positions(self) -> np.ndarray:
        """Centre of every particle (count x 3), from ``qpos``."""
        d = self.sim.data
        return d.qpos[self.qadr[:, None] + np.arange(3)] + self.origin

    def speed(self, k: int) -> float:
        v = self.dofadr[k]
        return float(np.linalg.norm(self.sim.data.qvel[v:v + 3]))
