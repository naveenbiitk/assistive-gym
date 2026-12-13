"""Import visual meshes for the port's robots from other MuJoCo model collections (card #192).

    python tools/import_robot_visuals.py --sources ~/research/data/external-models [--robots panda sawyer ...]

The port's robots are built from the URDFs upstream Assistive Gym loads; their visual meshes are
COLLADA, which MuJoCo cannot read, so ``assets/build.py`` draws the collision hulls. This tool takes
the visual meshes of the same robots from

* MuJoCo Menagerie (https://github.com/google-deepmind/mujoco_menagerie): Panda, Sawyer, Stretch 2
* robosuite (https://github.com/ARISE-Initiative/robosuite): Baxter

and writes, per robot, into ``assistive_mujoco/envs/assets/<robot>/``:

* ``meshes/visual_<body>_<k>.obj``: one mesh per body and colour, in the port body's own frame,
  simplified to a vertex budget (quadric decimation, ``fast-simplification``);
* ``visuals.json``: which mesh goes on which body with which colour, and where it came from;
* ``VISUALS_LICENSE`` and ``VISUALS_SOURCE.md``: the source's licence file and what was changed.

``python -m assistive_mujoco.envs.assets.build`` then adds these to ``<robot>.xml`` as geoms
without contact and without mass. Nothing here touches joints, masses, inertias or collision
shapes: only pictures change.

How a mesh gets onto a port body. The external model and the port's are compiled; both are put in
the same joint configuration (all zeros, plus a fixed offset where the two models put a joint's
zero elsewhere); every external visual geom's vertices are taken as MuJoCo holds them, moved to the
world frame, then into the frame of the port body that is the same link. The two models' base links
are taken as the common frame. Where the two models' link frames differ (the Panda's right finger
is turned half a turn, the Stretch 2's link origins differ from the RE1's by millimetres) the mesh
still lands where the external model draws it in that configuration.

Needs ``mujoco``, ``numpy`` and ``fast-simplification``. The external checkouts are read as model
data only. Run from the fork root.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import mujoco

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(REPO, 'assistive_mujoco', 'envs', 'assets')

MENAGERIE = dict(repo='google-deepmind/mujoco_menagerie', folder='mujoco_menagerie')
ROBOSUITE = dict(repo='ARISE-Initiative/robosuite', folder='robosuite')

_SAWYER = ['right_l%d' % i for i in range(7)]
_BAXTER = ['torso', 'head', 'screen'] + ['%s_%s' % (s, n) for s in ('right', 'left') for n in (
    'arm_mount', 'upper_shoulder', 'lower_shoulder', 'upper_elbow', 'lower_elbow', 'upper_forearm', 'lower_forearm',
    'wrist', 'hand')]
_STRETCH = ['base_link', 'link_mast', 'link_head', 'link_right_wheel', 'link_left_wheel', 'link_lift', 'link_arm_l4',
            'link_arm_l3', 'link_arm_l2', 'link_arm_l1', 'link_arm_l0', 'link_wrist_yaw', 'link_gripper_finger_left',
            'link_gripper_finger_right', 'link_head_pan', 'link_head_tilt', 'laser', 'link_aruco_top_wrist',
            'link_aruco_inner_wrist', 'link_aruco_shoulder', 'link_aruco_right_base', 'link_aruco_left_base']

# robot -> source collection, its model file and licence file, {external body: port body}, the two base
# links (external, port), and {external joint: value} that puts the external model where the port is at zero
JOBS = {
    'panda': dict(source=MENAGERIE, model='franka_emika_panda/panda.xml', licence='franka_emika_panda/LICENSE',
                  licence_name='Apache-2.0', base=('link0', 'panda_link0'),
                  bodies=dict([('link%d' % i, 'panda_link%d' % i) for i in range(8)]
                              + [('hand', 'panda_hand'), ('left_finger', 'panda_leftfinger'), ('right_finger', 'panda_rightfinger')])),
    'sawyer': dict(source=MENAGERIE, model='rethink_robotics_sawyer/sawyer.xml', licence='rethink_robotics_sawyer/LICENSE',
                   licence_name='Apache-2.0', base=('base', 'right_arm_base_link'),
                   bodies=dict([(n, n) for n in _SAWYER] + [('base', 'right_arm_base_link'), ('head', 'head')])),
    'baxter': dict(source=ROBOSUITE, model='robosuite/models/assets/robots/baxter/robot.xml', licence='LICENSE',
                   licence_name='MIT', base=('torso', 'torso'), bodies={n: n for n in _BAXTER},
                   # the two spheres that stand in for the head when colliding; the head mesh is drawn instead
                   hide_collision_bodies=['collision_head_link_1', 'collision_head_link_2']),
    'stretch': dict(source=MENAGERIE, model='hello_robot_stretch/stretch.xml', licence='hello_robot_stretch/LICENSE',
                    licence_name='BSD-3-Clause-Clear', base=('base_link', 'base_link'), bodies={n: n for n in _STRETCH},
                    external_zero={'joint_lift': -0.5}),
}
VERTEX_BUDGET = 20000      # per robot, after simplification
SMALLEST_MESH = 150        # vertices: meshes at or below this are kept as they are
COLOUR_DECIMALS = 3


def _pose(d, body):
    return d.body(body).xpos.copy(), d.body(body).xmat.reshape(3, 3).copy()


def collect(job, sources):
    """{(port body, rgba): (vertices in the port body's frame, faces)} and notes."""
    ext_path = os.path.join(sources, job['source']['folder'], job['model'])
    E = mujoco.MjModel.from_xml_path(ext_path)
    de = mujoco.MjData(E)
    for joint, value in job.get('external_zero', {}).items():
        de.qpos[E.joint(joint).qposadr[0]] = value
    mujoco.mj_kinematics(E, de)
    return E, de


def port_model(robot):
    """The port's robot without any visual geoms an earlier import added (frames are what matter)."""
    P = mujoco.MjModel.from_xml_path(os.path.join(ASSETS, robot, '%s.xml' % robot))
    dp = mujoco.MjData(P)
    mujoco.mj_kinematics(P, dp)
    return P, dp


def gather(robot, job, sources):
    E, de = collect(job, sources)
    P, dp = port_model(robot)
    pbe, Rbe = _pose(de, job['base'][0])
    pbp, Rbp = _pose(dp, job['base'][1])
    groups, notes = {}, dict(external_bodies_not_mapped={}, primitives_skipped=0, textured=0)
    for g in range(E.ngeom):
        if E.geom_contype[g] or E.geom_conaffinity[g]:
            continue
        ext_body = E.body(E.geom_bodyid[g]).name
        if ext_body not in job['bodies']:
            notes['external_bodies_not_mapped'][ext_body] = notes['external_bodies_not_mapped'].get(ext_body, 0) + 1
            continue
        if E.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            notes['primitives_skipped'] += 1
            continue
        mid = E.geom_dataid[g]
        v = E.mesh_vert[E.mesh_vertadr[mid]:E.mesh_vertadr[mid] + E.mesh_vertnum[mid]].astype(np.float64)
        f = E.mesh_face[E.mesh_faceadr[mid]:E.mesh_faceadr[mid] + E.mesh_facenum[mid]].astype(np.int64)
        world = v @ de.geom_xmat[g].reshape(3, 3).T + de.geom_xpos[g]
        in_base = (world - pbe) @ Rbe                                  # external base frame = port base frame
        pb, Rb = _pose(dp, job['bodies'][ext_body])
        pb, Rb = Rbp.T @ (pb - pbp), Rbp.T @ Rb                        # port body in the port base frame
        local = (in_base - pb) @ Rb
        matid = E.geom_matid[g]
        rgba = E.mat_rgba[matid] if matid >= 0 else E.geom_rgba[g]
        if matid >= 0 and E.mat_texid[matid].max() >= 0:
            notes['textured'] += 1
        key = (job['bodies'][ext_body], tuple(round(float(c), COLOUR_DECIMALS) for c in rgba))
        if key in groups:
            v0, f0 = groups[key]
            groups[key] = (np.vstack([v0, local]), np.vstack([f0, f + len(v0)]))
        else:
            groups[key] = (local, f)
    return groups, notes


def weld(v, f, decimals=6):
    """Merge vertices at the same place (to a micrometre) and drop faces that collapse."""
    _, first, inverse = np.unique(np.round(v, decimals), axis=0, return_index=True, return_inverse=True)
    f = inverse.reshape(-1)[f]
    keep = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    return v[first], f[keep]


def simplify(v, f, target):
    import fast_simplification
    if len(v) <= max(target, SMALLEST_MESH):
        return v, f
    v2, f2 = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_reduction=1.0 - target / len(v))
    v2, f2 = weld(np.asarray(v2, dtype=np.float64), np.asarray(f2, dtype=np.int64))
    return (v2, f2) if len(f2) >= 4 else (v, f)


def write_obj(path, v, f, comment):
    with open(path, 'w') as out:
        out.write('# %s\n' % comment)
        for p in v:
            out.write('v %.5f %.5f %.5f\n' % tuple(p))
        for t in f + 1:
            out.write('f %d %d %d\n' % tuple(t))


def source_commit(sources, folder):
    path = os.path.join(sources, folder, 'SOURCE.txt')
    if os.path.isfile(path):
        with open(path) as fh:
            return fh.read().split()[-1]
    return 'unknown'


def import_robot(robot, sources, budget):
    job = JOBS[robot]
    groups, notes = gather(robot, job, sources)
    welded = {k: weld(*vf) for k, vf in groups.items()}
    total = sum(len(v) for v, _ in welded.values())
    ratio = min(1.0, budget / total)
    out_dir = os.path.join(ASSETS, robot)
    meshdir = os.path.join(out_dir, 'meshes')
    os.makedirs(meshdir, exist_ok=True)
    for name in os.listdir(meshdir):
        if name.startswith('visual_'):
            os.remove(os.path.join(meshdir, name))
    commit = source_commit(sources, job['source']['folder'])
    origin = '%s @ %s, %s' % (job['source']['repo'], commit[:12], job['model'])
    geoms, counter, kept = [], {}, 0
    for (body, rgba), (v, f) in sorted(welded.items()):
        v, f = simplify(v, f, int(round(len(v) * ratio)))
        k = counter.get(body, 0)
        counter[body] = k + 1
        fname = 'visual_%s_%d.obj' % (body, k)
        write_obj(os.path.join(meshdir, fname), v, f, 'simplified and re-framed from %s (%s)' % (origin, job['licence_name']))
        geoms.append(dict(body=body, mesh=fname, rgba=list(rgba), vertices=int(len(v)), faces=int(len(f))))
        kept += len(v)
    meta = dict(robot=robot, source=job['source']['repo'], commit=commit, model=job['model'], licence=job['licence_name'],
                vertex_budget=budget, vertices_in_source=int(total), vertices_written=int(kept),
                external_zero=job.get('external_zero', {}), hide_collision_bodies=job.get('hide_collision_bodies', []),
                notes=notes, geoms=geoms)
    with open(os.path.join(out_dir, 'visuals.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)
        fh.write('\n')
    shutil.copyfile(os.path.join(sources, job['source']['folder'], job['licence']), os.path.join(out_dir, 'VISUALS_LICENSE'))
    with open(os.path.join(out_dir, 'VISUALS_SOURCE.md'), 'w') as fh:
        fh.write('# Visual meshes of this robot\n\n'
                 'The files `meshes/visual_*.obj` are derived from `%s` of\n'
                 'https://github.com/%s at commit `%s`,\n'
                 'licence %s (copy in `VISUALS_LICENSE`).\n\n'
                 'Changes made by `tools/import_robot_visuals.py`: meshes of one link and colour merged, moved into\n'
                 'this model\'s link frames, simplified from %d to %d vertices, written without normals, texture\n'
                 'coordinates or materials (one colour per mesh, in `visuals.json`).\n\n'
                 'Everything else in this folder comes from upstream Assistive Gym\'s URDF (see `%s.xml`).\n'
                 % (job['model'], job['source']['repo'], commit, job['licence_name'], total, kept, robot))
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--sources', required=True, help='folder holding the mujoco_menagerie and robosuite checkouts')
    p.add_argument('--robots', nargs='+', choices=sorted(JOBS), default=sorted(JOBS))
    p.add_argument('--budget', type=int, default=VERTEX_BUDGET, help='vertices per robot after simplification')
    args = p.parse_args()
    sources = os.path.expanduser(args.sources)
    for robot in args.robots:
        m = import_robot(robot, sources, args.budget)
        print('%s: %d meshes, %d -> %d vertices; not mapped %s; primitives skipped %d; textured %d' % (
            robot, len(m['geoms']), m['vertices_in_source'], m['vertices_written'], m['notes']['external_bodies_not_mapped'],
            m['notes']['primitives_skipped'], m['notes']['textured']))
    print('now run: python -m assistive_mujoco.envs.assets.build')


if __name__ == '__main__':
    sys.exit(main())
