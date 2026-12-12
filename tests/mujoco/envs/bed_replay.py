"""Replaying upstream's recordings of BedBathing and ArmManipulation (card #71) in the port: shared by
``test_bed_tasks.py`` and ``test_bed_tasks_contact.py``.

Reference values: upstream Assistive Gym ``fb799c3`` (``reference/upstream_fb799c3/card71/``, recorded
by the research hub's ``experiments/files/2026-12-11-card71-upstream-ref/``;
``ASSISTIVE_UPSTREAM_REFERENCE_CARD71`` points at another recording)."""
import gzip
import json
import os

import numpy as np

import mujoco
from assistive_mujoco.core.transforms import invert_transform, multiply_transforms, xyzw_to_wxyz
from assistive_mujoco.envs.agents.human import joint_names_by_index

from conftest import REPO

REFERENCE = os.environ.get('ASSISTIVE_UPSTREAM_REFERENCE_CARD71',
                           os.path.join(REPO, 'tests', 'mujoco', 'reference', 'upstream_fb799c3', 'card71'))


def read_reference(name):
    with gzip.open(os.path.join(REFERENCE, name), 'rt') as f:
        return [json.loads(line) for line in f]


def upstream_pose(state):
    """A recorded upstream person (``chest_pos``, ``chest_quat`` x, y, z, w, ``q`` by joint index) as
    the port's settled pose."""
    names = joint_names_by_index()
    return dict(root_pos=state['chest_pos'], root_quat=xyzw_to_wxyz(state['chest_quat']),
                q={name: state['q'][i] for i, name in names.items()})


def replay_reset(env, r):
    """The env in upstream's reset state ``r``: the person's draws and pose, robot base and joints."""
    u = env.unwrapped
    draws = {k: r[k] for k in ('gender', 'impairment', 'limit_scale', 'strength', 'tremors')}
    draws.update(settled=upstream_pose(r['human']), arm_settle=False)
    env.reset(seed=r['seed'], options={'human_draws': draws})
    # (ArmManipulation sets the right arm after the settle; upstream's final pose replaces that)
    u.human.lie(draws['settled'], r['limit_scale'], u.impairment, u.human.tremors)
    set_robot(u, r['robot_state'])
    return u


def set_robot(u, state):
    u.robot.set_base_pos_orient(np.array(state['base_pos']), xyzw_to_wxyz(state['base_quat']))
    # upstream lists a one-armed robot's joints twice in ArmManipulation
    u.sim.data.qpos[u.robot.qadr] = state['q'][-len(u.robot.joint_ids):]
    u.hold_initial_pose()
    u.sim.forward()


def place_tool(u, pos, quat, site=None):
    """Move the (welded) tool's ``site`` (its base) to a world pose by moving the robot's base: a scripted
    contact."""
    if site is None:
        site = mujoco.mj_name2id(u.sim.model, mujoco.mjtObj.mjOBJ_SITE, 'tool/tool_base')
    tool = u.sim.site_pose(site)
    in_base = multiply_transforms(*invert_transform(*u.robot.base_pose()), *tool)
    u.robot.set_base_pos_orient(*multiply_transforms(pos, quat, *invert_transform(*in_base)))
    u.sim.forward()


def arm_surface(u, link, point):
    """Outward normal of the arm's capsule (axis along the link's -z) at a world ``point`` on it."""
    pos, quat = u.sim.body_pose(u.link_ids[link])
    local = multiply_transforms(*invert_transform(pos, quat), point, [1, 0, 0, 0])[0]
    length = {'male': (0.279, 0.257), 'female': (0.264, 0.234)}[u.gender][link == 'right_elbow']
    normal = local - [0.0, 0.0, np.clip(local[2], -length, 0.0)]
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, quat)
    return rot.reshape(3, 3) @ (normal / np.linalg.norm(normal))


def wipe_at(u, link, point, depth=0.003):
    """Put the wiper's face ``depth`` m into the arm at ``point``, flat on the surface."""
    normal = arm_surface(u, link, point)
    axis = np.cross([0.0, 0.0, 1.0], normal)
    quat = np.array([1.0 + normal[2], axis[0], axis[1], axis[2]])
    place_tool(u, point + normal * (0.0415 - depth), quat / np.linalg.norm(quat))




def set_arm(u, joints, angles):
    """The person's joints (upstream's joint indices) set to ``angles`` and at rest: an arm pose to step from."""
    names = joint_names_by_index()
    live = list(u.human.live_joints)
    for j, angle in zip(joints, angles):
        k = live.index(names[j])
        u.sim.data.qpos[u.human.qadr[k]] = angle
        u.sim.data.qvel[u.human.dofadr[k]] = 0.0
    u.sim.forward()


def grouped(rows, keys):
    """Recorded rows grouped into episodes: a ``reset`` row opens one, the rows after it belong to it.
    Returns ``{tuple(reset[k] for k in keys): (reset_row, [following rows])}``."""
    episodes, current = {}, None
    for row in rows:
        if row['kind'] == 'reset':
            current = (row, [])
            episodes[tuple(row[k] for k in keys)] = current
        else:
            current[1].append(row)
    return episodes
