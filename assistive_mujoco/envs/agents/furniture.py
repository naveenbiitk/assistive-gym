"""Furniture (upstream ``envs/agents/furniture.py``): the wheelchair and the bed.

Each is one static generated asset (``envs/assets/build.py``) placed where upstream's
``Furniture.init`` puts it.
"""
import mujoco

from ...core import scene
from ...core.sim import geoms_of_bodies, subtree_body_ids
from .agent import Agent

WHEELCHAIR_POS = (0.0, 0.0, 0.06)        # Furniture.init('wheelchair'): base position
# wheelchair_jaco.urdf's arm mount (visual only); upstream loads wheelchair.urdf, without it, for a robot
# that is not wheelchair-mounted (Furniture.init)
WHEELCHAIR_MOUNT_GEOMS = ('furniture/wheelchair_mount_post', 'furniture/wheelchair_mount_bar')
BED_POS = (-0.1, 0.0, 0.0)               # Furniture.init('bed')
BED_FRICTION = 2.5                       # bed 5 x human 0.5 in Bullet (bed_bathing.py:116)


class Furniture(Agent):
    prefix = 'furniture/'
    ASSET: str     # generated MJCF under envs/assets
    BODY: str      # its root body, without the prefix
    POS: tuple     # where upstream places it

    @classmethod
    def add_to_scene(cls, spec: mujoco.MjSpec):
        scene.attach_asset(spec, cls.ASSET, cls.prefix, cls.POS)

    def bind(self, sim):
        super().bind(sim)
        m = sim.model
        self.geoms = geoms_of_bodies(m, subtree_body_ids(m, self.name2id(mujoco.mjtObj.mjOBJ_BODY, self.BODY)))


class Wheelchair(Furniture):
    ASSET = 'wheelchair/wheelchair.xml'
    BODY = 'wheelchair'
    POS = WHEELCHAIR_POS

    @classmethod
    def add_to_scene(cls, spec: mujoco.MjSpec, arm_mount: bool = True):
        """``arm_mount`` False drops the (visual) mount of a wheelchair-mounted robot arm."""
        super().add_to_scene(spec)
        if not arm_mount:
            for name in WHEELCHAIR_MOUNT_GEOMS:
                spec.delete(spec.geom(name))


class Bed(Furniture):
    ASSET = 'bed/bed.xml'
    BODY = 'bed'
    POS = BED_POS

    @staticmethod
    def set_friction(model: mujoco.MjModel):
        """Upstream's bed friction, on the bed's collision geoms (after ``core.contact.apply``)."""
        for g in range(model.ngeom):
            name = model.geom(g).name
            if name.startswith('furniture/bed_collision'):
                model.geom_friction[g, 0] = BED_FRICTION
