"""Every tool (upstream ``envs/agents/tool.py``): the back scratcher of ScratchItch
(``assistive_gym/envs/assets/scratcher/tool_scratch.urdf``), the spoon of Feeding and the cup of
Drinking (card #70, ``dinnerware/`` meshes, 1 kg), the wiper of BedBathing (``bed_bathing/wiper.urdf``)
and the one or two scoopers of ArmManipulation (card #71, ``arm_manipulation/`` meshes, 1 kg).

Upstream (``agents/tool.py``) loads the tool as a separate body (three links of 0.1 kg),
holds it in the gripper with a fixed constraint limited to 500 N, and gives it zero
per-body gravity. Here it is a child body of the end effector (exactly rigid, no
constraint drift) with the same 0.3 kg and ``gravcomp = 1``.
"""
import mujoco

from ...core.scene import attach_asset, exclude_contacts
from ...core.sim import geoms_of_bodies, subtree_body_ids
from .agent import Agent


class Tool(Agent):
    """A tool welded to the robot's tool link. A subclass names its asset and parts."""
    prefix = 'tool/'
    ASSET: str               # generated MJCF under envs/assets
    BODY: str                # the tool's root body in the scene (PyBullet base)
    TIP_SITE: str            # the point upstream observes and rewards (tool.get_pos_orient(1))
    TARGET_GEOMS: tuple      # geoms whose contacts count at the task's target

    @classmethod
    def attach_to_robot(cls, spec: mujoco.MjSpec, robot, task: str, hand=None):
        """Weld the tool to the robot's tool link (upstream ``Tool.init``): at the task's offsets from the
        link's centre-of-mass frame (PyBullet's constraint parent frame; site ``tool_mount`` of the
        card #68 robots, rotated on the Baxter and Sawyer; the Jaco's link 8 frame is its own). No
        contact with upstream's gripper collision links; zero gravity on the tool for every robot.
        ``hand``: which arm's tool link, of a robot with two arms (:class:`agents.robot.Hand`)."""
        hand = robot if hand is None else hand
        parent = spec.body(robot.n(hand.tool_body))
        pos, quat = robot.tool_pose_in_body(task, hand)
        attach_asset(spec, cls.ASSET, cls.prefix, pos, quat, parent=parent)
        exclude_contacts(spec, [cls.BODY], [robot.n(b) for b in hand.gripper_bodies])
        spec.body(cls.BODY).gravcomp = 1.0   # upstream: tool.set_gravity(0, 0, 0)

    def bind(self, sim):
        super().bind(sim)
        m = sim.model
        self.body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.BODY)
        self.tip_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, self.TIP_SITE)
        self.target_geoms = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in self.TARGET_GEOMS}
        self.bodies = subtree_body_ids(m, self.body)
        self.geoms = geoms_of_bodies(m, self.bodies)


class Scratcher(Tool):
    ASSET = 'scratcher/scratcher.xml'
    BODY = Tool.prefix + 'scratcher'                 # PyBullet base (the handle)
    TIP_SITE = Tool.prefix + 'tool_tip'             # PyBullet link 1 (tool_tip): upstream's observed tool pose and reward point
    # The reference counts a contact as "at the target" only for links 0 and 1 (shaft and tip), not the handle
    TARGET_GEOMS = (Tool.prefix + 'scratcher_shaft', Tool.prefix + 'scratcher_tip')


class Spoon(Tool):
    """Feeding's spoon. ``tip_site`` is the mesh frame, PyBullet's base frame (upstream observes and
    rewards ``tool.get_base_pos_orient``); every collision part counts as the tool."""
    ASSET = 'spoon/spoon.xml'
    BODY = Tool.prefix + 'spoon'
    TIP_SITE = Tool.prefix + 'tool_base'
    TARGET_GEOMS = ()


class Cup(Tool):
    """Drinking's cup (see :class:`Spoon`)."""
    ASSET = 'cup/cup.xml'
    BODY = Tool.prefix + 'cup'
    TIP_SITE = Tool.prefix + 'tool_base'
    TARGET_GEOMS = ()


class Wiper(Tool):
    """BedBathing's wiper: handle, "tool" and "cloth" boxes. ``tip_site`` is the cloth's frame, which
    upstream observes (``tool.get_pos_orient(1)``); only the cloth cleans and counts as the target."""
    ASSET = 'wiper/wiper.xml'
    BODY = Tool.prefix + 'wiper'
    TIP_SITE = Tool.prefix + 'tool_cloth'
    TARGET_GEOMS = (Tool.prefix + 'wiper_cloth',)


class Scooper(Tool):
    """ArmManipulation's scooper, the right arm's (upstream ``tool_right``; the only one of a robot
    with one arm). ``tip_site`` is the mesh frame, PyBullet's base frame."""
    ASSET = 'scooper/scooper.xml'
    BODY = Tool.prefix + 'scooper'
    TIP_SITE = Tool.prefix + 'tool_base'
    TARGET_GEOMS = ()


class LeftScooper(Scooper):
    """The left arm's scooper of a robot with two arms (upstream ``tool_left``)."""
    prefix = 'tool_left/'
    BODY = prefix + 'scooper'
    TIP_SITE = prefix + 'tool_base'
