"""Furniture (upstream ``envs/agents/furniture.py``): the wheelchair, the bed, and Feeding's table
and bowl (card #70).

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
TABLE_POS = (0.25, -1.0, 0.0)            # Furniture.init('table')
TABLE_FRICTION = 0.5                     # table_tall.urdf lateral_friction 1.0 x 0.5 of the other body
BOWL_POS = (-0.15, -0.65, 0.75)          # Furniture.init('bowl'), before its +-5 cm draw in x and y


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
    def set_friction(model: mujoco.MjModel, friction: float = BED_FRICTION, rolling: bool = False):
        """Upstream's bed friction on the bed's collision geoms (after ``core.contact.apply``).
        ``priority`` 1: the bed's values hold for its pairs, also when they are smaller than the person's
        (ArmManipulation lowers the bed to 0.3 x 0.5 after the settle).

        Upstream's ``set_friction`` sets sliding, spinning and rolling friction alike. Sliding and spinning
        are always set here (``condim`` 4; card #123: with the sliding part alone the person slid about on
        the bed, and in ArmManipulation the arm slid off, where upstream's stays). ``rolling`` adds the
        rolling part (``condim`` 6), for the settles only: in an episode it held a trembling arm to a tenth
        of upstream's swing (card #71)."""
        for g in range(model.ngeom):
            if model.geom(g).name.startswith('furniture/bed_collision'):
                model.geom_condim[g] = 6 if rolling else 4
                model.geom_friction[g] = friction
                model.geom_priority[g] = 1


class Nightstand(Furniture):
    """The stand of a wheelchair-mounted arm in the bed tasks (upstream ``Furniture.init('nightstand')``);
    each reset moves it next to the robot's base."""
    ASSET = 'nightstand/nightstand.xml'
    BODY = 'nightstand'
    POS = (-0.9, 0.7, 0.0)
    SOLREF = (0.1, 1.0)          # contact time constant (s) and damping ratio, see set_contacts

    @classmethod
    def set_contacts(cls, model: mujoco.MjModel):
        """A soft contact (after ``core.contact.apply``; ``priority`` 1, so it holds for the robot's pairs).
        Upstream puts the nightstand after the arm is placed, and it can overlap the arm (ArmManipulation's
        Jaco by 12 to 13 cm on seeds 0-2); Bullet eases the arm out. With the port's default contact the
        Jaco's second joint ends the first step 0.24 to 0.26 rad from upstream's; with this one the port
        follows upstream's recorded joints within 0.07 rad (card #71,
        ``tools/check_card71_parity.py motion``)."""
        geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, cls.prefix + 'nightstand_collision')
        model.geom_solref[geom] = cls.SOLREF
        model.geom_priority[geom] = 1


class Table(Furniture):
    ASSET = 'table/table.xml'
    BODY = 'table'
    POS = TABLE_POS

    @classmethod
    def set_friction(cls, model: mujoco.MjModel):
        """Upstream's table friction (after ``core.contact.apply``)."""
        model.geom_friction[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, cls.prefix + 'table_top'), 0] = TABLE_FRICTION


class Bowl(Furniture):
    """The bowl on the table: unlike the other furniture a free body (0.1 kg), as upstream's."""
    ASSET = 'bowl/bowl.xml'
    BODY = 'bowl'
    POS = BOWL_POS
    JOINT = 'bowl_free'

    @classmethod
    def add_to_scene(cls, spec: mujoco.MjSpec):
        super().add_to_scene(spec)
        spec.body(cls.prefix + cls.BODY).add_freejoint(name=cls.prefix + cls.JOINT)

    def bind(self, sim):
        super().bind(sim)
        self.qadr = int(sim.model.jnt_qposadr[self.name2id(mujoco.mjtObj.mjOBJ_JOINT, self.JOINT)])

    def place(self, pos):
        """Upright at ``pos``, at rest (upstream loads it there)."""
        d = self.sim.data
        d.qpos[self.qadr:self.qadr + 3] = pos
        d.qpos[self.qadr + 3:self.qadr + 7] = (1.0, 0.0, 0.0, 0.0)
