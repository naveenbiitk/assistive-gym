"""The sleeve of the hospital gown (Dressing, card #72), a MuJoCo flex.

Upstream (``dressing.py``) loads the whole gown (``clothing/hospitalgown_reduced.obj``, 3966
vertices, 0.16 kg) as a Bullet soft body, anchors four of its vertices to a massless sphere that
follows the end effector, and watches two triangles of vertices on the left sleeve. The port
models that sleeve alone, as a truncated cone about the size of the gown's left sleeve:

* its vertices are point masses (three slide joints each), joined by edges of fixed length (the
  flex's edge equality) and by weak spring-damper tendons across every second vertex, which stand
  in for the fabric's bending stiffness and keep the openings from falling flat;
* the *armhole* (the wide end, towards the elbow at the start) is held at its top by a mocap body:
  upstream's sphere, which moves with the end effector (``Sleeve.HOLD_OFFSET`` from it) and keeps
  the world's orientation.
  The *cuff* (the narrow end) trails behind. The three held vertices are tied to that body, not
  part of it (``Sleeve.HOLD_MASS``): a grip that gives, so cloth caught against the person pulls
  it off the anchor instead of pressing with the force of an immovable body;
* two triangles of vertices on the middle ring say where the sleeve is on the arm
  (:func:`envs.util.sleeve_on_arm`), as upstream's two triangles do;
* it collides with the person and the wheelchair, not with the robot or itself.

The geometry is generated here, not in ``envs/assets``: it is a few numbers, and the tests read
them. A flex is not a geom, so contacts are read with :meth:`core.sim.Simulator.flex_contacts`.
"""
from typing import Iterable, Optional

import numpy as np
import mujoco

from .agent import Agent

CLOTH_CONTACT_BIT = 4      # the flex collides with geoms that carry this contype bit (2: robot self-collision)


def tube_mesh(n_around: int, n_along: int, length: float, base_radius: float, cuff_radius: float):
    """Vertices and triangles of a truncated cone along -y: ring 0 (the armhole, radius
    ``base_radius``) at y = 0, ring ``n_along - 1`` (the cuff) at y = -``length``. Vertex
    ``i * n_around + j`` is the j-th of ring i, counted from the top (+z); odd rings are turned
    by half a step, so the triangles are near equilateral."""
    vertices = []
    for i in range(n_along):
        s = i / (n_along - 1)
        radius = base_radius + (cuff_radius - base_radius) * s
        for j in range(n_around):
            a = 2 * np.pi * (j + 0.5 * (i % 2)) / n_around
            vertices.append([radius * np.sin(a), -s * length, radius * np.cos(a)])
    triangles = []
    for i in range(n_along - 1):
        for j in range(n_around):
            a, b = i * n_around + j, i * n_around + (j + 1) % n_around
            c, d = a + n_around, b + n_around
            triangles += [[a, b, c], [b, d, c]] if i % 2 == 0 else [[a, b, d], [a, d, c]]
    return np.array(vertices), np.array(triangles)


class Sleeve(Agent):
    prefix = 'cloth/'
    NAME = 'sleeve'

    N_AROUND, N_ALONG = 12, 9
    # m: the gown's left sleeve at upstream's scale is about 0.22 long, 0.07 in radius over its narrow
    # part and 0.11 to 0.13 where it opens into the shoulder
    LENGTH, BASE_RADIUS, CUFF_RADIUS = 0.22, 0.11, 0.075
    # kg/m^2: upstream's gown, 0.16 kg over its mesh's 1.099 m^2 at upstream's scale 1.4
    AREA_DENSITY = 0.16 / 1.099
    RADIUS = 0.005                     # half the collision thickness of the fabric (m)
    FRICTION = 0.39                    # upstream clothParams kDF
    SOLREF = (0.02, 1.0)               # contacts: the fastest a 0.01 s step allows
    EDGE_SOLREF = (0.02, 1.0)
    # impedance of the edge constraints: with MuJoCo's default 0.9 they stretch more, at 0.995 the
    # sleeve presses much harder on the person; success counts differ by about their noise (migration
    # doc, section 12)
    EDGE_SOLIMP = (0.98, 0.99, 0.001, 0.5, 2.0)
    BEND_STIFFNESS, BEND_DAMPING = 0.5, 0.004     # N/m, N s/m of each bending tendon
    RGBA = (139 / 256.0, 195 / 256.0, 74 / 256.0, 0.8)             # upstream's gown colour
    HELD = (11, 0, 1)                  # armhole vertices in the gripper: the top and its two neighbours
    # Where they are held, from the gripper's end effector (world axes, m). Upstream's gown is anchored at
    # the end effector, and its sleeve is centred 0.076 m towards the hand's end (40 resets): hence y.
    # z is a design choice: upstream's force rule ignores contacts above the end effector less 5 cm, and
    # held at the end effector's height the sleeve's contacts with the arm were above that. 0.065 m is the
    # depth of upstream's highest sleeve point; the port's sleeve centre ends about 5 cm below upstream's.
    HOLD_OFFSET = (0.0, -0.075, -0.065)
    # The held vertices are points of their own (this mass, kg), each tied to the anchor by a connect
    # constraint: held back against the person, one gives way, with about 1.3 N per mm by MuJoCo's
    # formula, not measured (it scales a constraint's stiffness with the mass it moves). Upstream's
    # anchor is rigid; None gives that (the vertices are then part of the anchor body). A contact
    # beside such an immovable vertex has no give either, and random actions then put much larger
    # cloth forces on the person (migration doc, section 12).
    HOLD_MASS = 0.005
    RING = 4                           # the ring of the two triangles
    TRIANGLES = ((0, 4, 8), (2, 6, 10))
    REFERENCE = (0.0, 0.0, 3.0)        # where the compiled model has it, clear of everything; reset moves it

    def __init__(self):
        self.vertices, self.elements = tube_mesh(self.N_AROUND, self.N_ALONG, self.LENGTH,
                                                 self.BASE_RADIUS, self.CUFF_RADIUS)
        self.held = tuple(self.HELD)          # ring 0: vertex index = index around
        self.free = np.array([k for k in range(len(self.vertices)) if k not in self.held])
        self.triangle_vertices = tuple(np.array([self.RING * self.N_AROUND + j for j in t]) for t in self.TRIANGLES)

    # ------------------------------------------------------------------ model
    @property
    def top(self) -> np.ndarray:
        """The point of the sleeve (its own frame) that goes to the end effector: the armhole's top."""
        return self.vertices[0]

    def area(self) -> float:
        tri = self.vertices[self.elements]
        return float(0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum())

    @property
    def mass(self) -> float:
        return self.AREA_DENSITY * self.area()

    def bending_pairs(self):
        """Vertex pairs with a bending tendon: two apart around a ring, two rings apart along."""
        n, rings = self.N_AROUND, self.N_ALONG
        pairs = []
        for i in range(rings):
            for j in range(n):
                pairs.append((i * n + j, i * n + (j + 2) % n))
                if i + 2 < rings:
                    pairs.append((i * n + j, (i + 2) * n + j))
        return pairs

    def add_to_scene(self, spec: mujoco.MjSpec, colliding_bodies: Iterable[str]):
        """Add the vertices, the anchor, the flex and its constraints; give the geoms of
        ``colliding_bodies`` the bit the flex collides with (geom-geom contacts do not change)."""
        world = spec.worldbody
        positions = self.vertices - self.top + self.REFERENCE
        anchor = world.add_body(name=self.n('anchor'), mocap=True, pos=list(self.REFERENCE))
        names = []
        vertex_mass = self.mass / len(positions)
        for k, pos in enumerate(positions):
            if k in self.held and self.HOLD_MASS is None:
                names.append(anchor.name)
                continue
            body = world.add_body(name=self.n('v%d' % k), pos=list(pos))
            body.explicitinertial = True
            body.mass = self.HOLD_MASS if k in self.held else vertex_mass
            body.inertia = [1e-8] * 3
            for axis, letter in zip(np.eye(3), 'xyz'):
                body.add_joint(name=self.n('v%d%s' % (k, letter)), type=mujoco.mjtJoint.mjJNT_SLIDE, axis=list(axis))
            names.append(body.name)

        flex = spec.add_flex(name=self.n(self.NAME), dim=2, radius=self.RADIUS, vertbody=names,
                             elem=self.elements.ravel().tolist())
        offsets = np.zeros_like(positions)          # of each vertex in its body: only pinned ones have one
        for k in self.held:
            if self.HOLD_MASS is None:
                offsets[k] = positions[k] - self.REFERENCE
            else:
                hold = spec.add_equality(name=self.n('hold%d' % k), type=mujoco.mjtEq.mjEQ_CONNECT,
                                         objtype=mujoco.mjtObj.mjOBJ_BODY, name1=names[k], name2=anchor.name)
                hold.solref = list(self.EDGE_SOLREF)
                hold.solimp = list(self.EDGE_SOLIMP)
        flex.vert = offsets.ravel().tolist()
        flex.selfcollide = int(mujoco.mjtFlexSelf.mjFLEXSELF_NONE)
        flex.contype, flex.conaffinity = 0, CLOTH_CONTACT_BIT
        flex.priority = 1                            # the contact takes the fabric's values
        flex.condim = 3
        flex.friction = [self.FRICTION, 0.005, 0.0001]
        flex.solref = list(self.SOLREF)
        flex.rgba = list(self.RGBA)

        edges = spec.add_equality(name=self.n('edges'), type=mujoco.mjtEq.mjEQ_FLEX, objtype=mujoco.mjtObj.mjOBJ_FLEX,
                                  name1=flex.name)
        edges.solref = list(self.EDGE_SOLREF)
        edges.solimp = list(self.EDGE_SOLIMP)

        sites = {}

        def site(k):
            if k not in sites:
                body = spec.body(names[k])
                sites[k] = body.add_site(name=self.n('s%d' % k), pos=list(offsets[k]), group=4).name
            return sites[k]

        for q, (a, b) in enumerate(self.bending_pairs()):
            rest = float(np.linalg.norm(positions[a] - positions[b]))
            tendon = spec.add_tendon(name=self.n('bend%d' % q), stiffness=[self.BEND_STIFFNESS, 0, 0],
                                     damping=[self.BEND_DAMPING, 0, 0], springlength=[rest, rest], group=4)
            tendon.wrap_site(site(a))
            tendon.wrap_site(site(b))

        colliding = set(colliding_bodies)
        for body in spec.bodies:
            if body.name in colliding:
                for geom in body.geoms:
                    if geom.contype or geom.conaffinity:
                        geom.contype |= CLOTH_CONTACT_BIT

    # ------------------------------------------------------------------ state
    def bind(self, sim):
        super().bind(sim)
        m = sim.model
        self.flex_id = self.name2id(mujoco.mjtObj.mjOBJ_FLEX, self.NAME)
        self.anchor_body = self.name2id(mujoco.mjtObj.mjOBJ_BODY, 'anchor')
        self.anchor_mocap = int(m.body_mocapid[self.anchor_body])
        # the vertices with joints of their own: all but pinned ones
        self.moving = self.free if self.HOLD_MASS is None else np.arange(len(self.vertices))
        self.bodies = np.array([self.name2id(mujoco.mjtObj.mjOBJ_BODY, 'v%d' % k) for k in self.moving])
        joints = np.array([[self.name2id(mujoco.mjtObj.mjOBJ_JOINT, 'v%d%s' % (k, c)) for c in 'xyz'] for k in self.moving])
        self.qadr, self.dofadr = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        adr, num = int(m.flex_vertadr[self.flex_id]), int(m.flex_vertnum[self.flex_id])
        self.vertex_slice = slice(adr, adr + num)

    def place(self, gripper: np.ndarray):
        """Put the undeformed sleeve at rest with the top of its armhole at :attr:`HOLD_OFFSET`
        from ``gripper``, the end effector's position."""
        d = self.sim.data
        held_point = gripper + np.array(self.HOLD_OFFSET)
        positions = self.vertices - self.top + held_point
        d.mocap_pos[self.anchor_mocap] = held_point
        d.qpos[self.qadr] = positions[self.moving] - (self.vertices[self.moving] - self.top + self.REFERENCE)
        d.qvel[self.dofadr] = 0.0

    def move_anchor(self, gripper: np.ndarray):
        """Take the anchor to its place by a gripper whose end effector is at ``gripper``."""
        self.sim.data.mocap_pos[self.anchor_mocap] = gripper + np.array(self.HOLD_OFFSET)

    def set_gravity_scale(self, scale: float):
        """The fraction of gravity the fabric feels (upstream lets the cloth settle under half)."""
        self.sim.model.body_gravcomp[self.bodies] = 1.0 - scale

    def positions(self) -> np.ndarray:
        """All vertices, in world coordinates (the state's last ``forward`` or kinematics)."""
        return self.sim.data.flexvert_xpos[self.vertex_slice].copy()

    def triangle_points(self):
        p = self.sim.data.flexvert_xpos[self.vertex_slice]
        return p[self.triangle_vertices[0]].copy(), p[self.triangle_vertices[1]].copy()

    def contacts(self, geoms: Optional[Iterable[int]]):
        """(geom, point, force on the geom, distance) of the sleeve's contacts with ``geoms``."""
        return list(self.sim.flex_contacts(self.flex_id, geoms))
