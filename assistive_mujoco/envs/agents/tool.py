"""The back scratcher of the ScratchItch task (``assistive_gym/envs/assets/scratcher/tool_scratch.urdf``).

Upstream (``agents/tool.py``) loads the tool as a separate body (three links of 0.1 kg),
holds it in the gripper with a fixed constraint limited to 500 N, and gives it zero
per-body gravity. Here it is a child body of the end effector (exactly rigid, no
constraint drift) with the same 0.3 kg and ``gravcomp = 1``.
"""
import mujoco

from ...core.scene import attach_asset, exclude_contacts
from ...core.transforms import quat_from_euler

ASSET = 'scratcher/scratcher.xml'
PREFIX = 'tool/'
BODY = PREFIX + 'scratcher'                 # PyBullet base (the handle)
TIP_SITE = PREFIX + 'tool_tip'             # PyBullet link 1 (tool_tip): upstream's observed tool pose and reward point
# The reference counts a contact as "at the target" only for links 0 and 1 (shaft and tip), not the handle
TARGET_GEOMS = (PREFIX + 'scratcher_shaft', PREFIX + 'scratcher_tip')


def attach_to_robot(spec: mujoco.MjSpec, robot, task: str):
    """Weld the tool to the robot's tool link (upstream ``Tool.init``): at the task's offsets from the
    link's centre-of-mass frame (PyBullet's constraint parent frame; site ``tool_mount`` of the
    card #68 robots, rotated on the Baxter and Sawyer; the Jaco's link 8 frame is its own). No
    contact with upstream's gripper collision links; zero gravity on the tool for every robot."""
    parent = spec.body(robot.n(robot.tool_body))
    if robot.tool_mount_site is None:
        pos, quat = robot.tool_pos_offset[task], quat_from_euler(robot.tool_orient_offset[task])
    else:
        pos, quat = robot.tool_pose_in_body(task)
    attach_asset(spec, ASSET, PREFIX, pos, quat, parent=parent)
    exclude_contacts(spec, [BODY], [robot.n(b) for b in robot.gripper_bodies])
    spec.body(BODY).gravcomp = 1.0   # upstream: tool.set_gravity(0, 0, 0)
