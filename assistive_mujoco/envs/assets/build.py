"""Generate the MJCF assets of the MuJoCo port from the PyBullet reference's assets.

Run from the repository root:

    python -m assistive_mujoco.envs.assets.build            # writes assistive_mujoco/envs/assets/*
    python -m assistive_mujoco.envs.assets.build --check    # rebuilds in a temp dir and diffs against the committed files

Nothing under assistive_mujoco/envs/assets/ is edited by hand: change this script and rerun it.

What it does
------------
* Jaco (``jaco/jaco.xml``): reads ``legacy/assistive_gym/envs/assets/jaco/j2s7s300_gym.urdf`` with
  MuJoCo's URDF importer (``fusestatic=false`` keeps the end-effector and finger-tip
  frames as bodies). MuJoCo cannot read COLLADA, so every ``.dae`` mesh is replaced by
  its ``.STL`` twin from the same folder (both are checked to give the same link AABBs
  in PyBullet, to 0.015 mm; see docs/mujoco-migration.md). Zero-size boxes of the
  end-effector link are dropped. Actuators, gravity compensation and the gripper pose
  are added per task by the scene builder, not here.
* PR2, Baxter, Sawyer, Panda, Stretch (``<robot>/<robot>.xml``, card #68): the URDFs upstream
  loads, read with the same importer (:func:`build_robot`). The URDF's visual elements are dropped.
  Baxter, Sawyer, Panda and Stretch are drawn with visual meshes taken from MuJoCo Menagerie and
  robosuite (card #192, :func:`add_robot_visuals`; ``tools/import_robot_visuals.py`` writes them and
  ``<robot>/visuals.json``): geoms without contact and without mass, so only pictures change. The
  PR2 has none and its collision geoms are drawn; each collision mesh is stored as its convex hull (what Bullet and
  MuJoCo both collide with); zero-thickness meshes are dropped; unphysical or placeholder inertia
  tensors are replaced by the collision shapes'. Sites ``base_frame`` and ``tool_mount`` mark the
  root and tool links' ``<inertial>`` frames, which PyBullet uses as the base pose and as a
  constraint's parent frame; ``end_effector`` marks the end-effector link. The PR2 and the Baxter
  get the same two sites on their right arm too (``right_tool_mount``, ``right_end_effector``).
* Wheelchair (``wheelchair/wheelchair.xml``): ``wheelchair_jaco.urdf``. The VHACD
  collision OBJ is split into one mesh per convex part (Bullet builds one convex hull
  per OBJ object; MuJoCo one per mesh), the visual OBJ is copied, scale 0.15.
* Scratcher (``scratcher/scratcher.xml``): ``scratcher/tool_scratch.urdf`` as one body
  (handle frame = PyBullet base, site ``tool_tip`` = PyBullet link 1), 0.1 kg per part as
  in the URDF, inertia from the shapes.
* Capsule human (``human/human_{male,female}.xml``): from ``envs/human_params.py`` (the numbers
  of ``human_creation.py``), with joints, zero pose, the reference's link masses with
  centre of mass and inertia from the shapes. The head's VHACD mesh is split as above.
* Bed (``bed/bed.xml``, card #69): ``bed/bed.urdf`` (mass 0, static). The VHACD collision OBJ
  split into convex parts as for the wheelchair, the visual OBJ copied, both at the URDF's scale
  1.1 and rpy (pi/2, 0, 0). Upstream ``Furniture.init('bed')`` places it at (-0.1, 0, 0); the
  scene does that, not the asset.
* Spoon and cup (``spoon/spoon.xml``, ``cup/cup.xml``, card #70): ``dinnerware/spoon*.obj`` and
  ``plastic_coffee_cup*.obj`` at upstream's ``mesh_scale`` (0.08, 0.045), the VHACD OBJ split into
  convex parts (Bullet builds one hull per OBJ object), each with Bullet's 1 mm hull margin. Mass
  1 kg at the mesh origin, as upstream's ``createMultiBody``; the inertia diagonal is the one
  Bullet computes for it (``getDynamicsInfo``, card #70 upstream reference).
* Table and bowl (``table/table.xml``, ``bowl/bowl.xml``, card #70): ``table/table_tall.urdf``
  (static; one collision box, the legs are visual) and ``dinnerware/bowl.urdf`` (0.1 kg; the scene
  gives it a free joint), with the inertia Bullet computes for the bowl.
"""
import argparse
import filecmp
import json
import os
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import mujoco

from ...core.transforms import quat_from_euler, quat_mul, rotate
from ...reference import REFERENCE_ASSETS
from ..human_creation import build_human_spec, set_inertia_from_geometry
from ..human_params import human_params

HERE = os.path.dirname(os.path.abspath(__file__))
REF_ASSETS = REFERENCE_ASSETS

JACO_URDF = os.path.join(REF_ASSETS, 'jaco', 'j2s7s300_gym.urdf')
WHEELCHAIR_DIR = os.path.join(REF_ASSETS, 'wheelchair')
BED_DIR = os.path.join(REF_ASSETS, 'bed')
DINNERWARE_DIR = os.path.join(REF_ASSETS, 'dinnerware')
HEAD_DIR = os.path.join(REF_ASSETS, 'head_female_male')
HEAD_FILES = {
    'male': ('BaseHeadMeshes_v5_male_cropped_reduced_compressed.obj',
             'BaseHeadMeshes_v5_male_cropped_reduced_compressed_vhacd.obj'),
    'female': ('BaseHeadMeshes_v5_female_cropped_reduced_compressed.obj',
               'BaseHeadMeshes_v5_female_cropped_reduced_compressed_vhacd.obj'),
}

SCRATCHER_PART_MASS = 0.1   # kg, each of the URDF's three links (handle, tool, tool_tip)

# name -> (folder, visual OBJ, VHACD OBJ, mesh scale, inertia diagonal in kg m^2, licence file or None): upstream
# agents/tool.py, createMultiBody(baseMass=1); inertia from getDynamicsInfo on upstream (card #70 and #71 references)
SCOOPER_DIR = os.path.join(REF_ASSETS, 'arm_manipulation')
NIGHTSTAND_DIR = os.path.join(REF_ASSETS, 'nightstand')
DINNERWARE_LICENSE = 'BLENDSWAP_LICENSE.txt'   # CC BY 3.0 (Zer0Naught): travels with the copied meshes
MESH_TOOLS = {
    'spoon': (DINNERWARE_DIR, 'spoon.obj', 'spoon_vhacd.obj', 0.08,
              (0.00253610623, 0.00263299485, 0.000168147485), DINNERWARE_LICENSE),
    'cup': (DINNERWARE_DIR, 'plastic_coffee_cup.obj', 'plastic_coffee_cup_vhacd.obj', 0.045,
            (0.0021854882, 0.001591675, 0.0021854757), DINNERWARE_LICENSE),
    'scooper': (SCOOPER_DIR, 'arm_manipulation_scooper.obj', 'arm_manipulation_scooper_vhacd.obj', 0.001,
                (0.0015, 0.003738, 0.004054), None),
}
# wiper.urdf: handle (base), "tool" and "cloth", 0.1 kg each, welded; (name, half sizes, z of the box centre in the
# handle's frame). PyBullet puts each link's mass at its link origin (the handle's at the base, its box 1 cm below)
WIPER_BOXES = (('wiper_handle', (0.02, 0.02, 0.03), -0.01), ('wiper_tool', (0.05, 0.025, 0.005), -0.035),
               ('wiper_cloth', (0.045, 0.02, 0.0025), -0.039))
WIPER_MASS = 0.3                          # kg, the three links
WIPER_COM = (0.0, 0.0, -0.0246667)        # (0 - 0.035 - 0.039) / 3: the links' origins
# Bullet's link inertias (card #71 reference: boxes grown by its 1 mm margin), moved to the composite centre of mass
WIPER_INERTIA = (1.751e-4, 2.911e-4, 2.14e-4)
MESH_TOOL_MASS = 1.0
HULL_MARGIN = 0.001        # m, Bullet's collision margin on a mesh hull (gUrdfDefaultCollisionMargin)
BOWL_MASS = 0.1            # bowl.urdf
BOWL_COM = (0.0, 0.0, 0.03)
BOWL_INERTIA = (0.000233183969, 0.000233185868, 0.000388874157)   # Bullet's, card #70 reference

HEADER = ('<!-- Generated by `python -m assistive_mujoco.envs.assets.build` from %s.\n'
          '     Do not edit by hand: change the script and rerun it. -->\n')


def _write_xml(spec: mujoco.MjSpec, path: str, source: str):
    # the spec carries an absolute meshdir (to_xml recompiles); the file gets a relative one
    xml = re.sub(r'meshdir="[^"]*"', 'meshdir="meshes"', spec.to_xml())
    with open(path, 'w') as f:
        f.write(HEADER % source + xml)
    mujoco.MjModel.from_xml_path(path)  # the written file must compile on its own


def read_urdf(path: str):
    """The URDF's root element. The reference's Sawyer URDF opens with ``<?xml version="1" ?>``, which
    is not an XML version: older expat accepts it, newer rejects it (CI's Python 3.10.22 and 3.12.16).
    The declaration is dropped before parsing."""
    with open(path, 'rb') as f:
        return ET.fromstring(re.sub(rb'^\s*<\?xml[^>]*\?>', b'', f.read()))


# --------------------------------------------------------------------------- OBJ helpers
def split_obj_parts(src: str):
    """Split an OBJ with several objects (``o`` lines, VHACD output) into one vertex/face list per object."""
    verts, parts, cur = [], [], None
    with open(src) as f:
        for line in f:
            if line.startswith('o ') or line.startswith('g '):
                cur = []
                parts.append(cur)
            elif line.startswith('v '):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith('f '):
                if cur is None:
                    cur = []
                    parts.append(cur)
                cur.append([int(tok.split('/')[0]) for tok in line.split()[1:]])
    out = []
    for faces in parts:
        if not faces:
            continue
        used = sorted({i for face in faces for i in face})
        remap = {old: new + 1 for new, old in enumerate(used)}
        out.append(([verts[i - 1] for i in used], [[remap[i] for i in face] for face in faces]))
    return out


def write_obj(path: str, verts, faces):
    with open(path, 'w') as f:
        f.write('# convex part generated by assistive_mujoco.envs.assets.build\n')
        for v in verts:
            f.write('v %.6f %.6f %.6f\n' % tuple(v))
        for face in faces:
            f.write('f %s\n' % ' '.join(str(i) for i in face))


def write_parts(src: str, meshdir: str, stem: str):
    files = []
    for k, (verts, faces) in enumerate(split_obj_parts(src)):
        name = '%s_%d.obj' % (stem, k)
        write_obj(os.path.join(meshdir, name), verts, faces)
        files.append(name)
    return files


def copy_obj_geometry(src: str, dst: str):
    """Copy an OBJ without its material lines (MuJoCo ignores them; the .mtl is not copied)."""
    with open(src) as f, open(dst, 'w') as g:
        for line in f:
            if line.startswith(('mtllib', 'usemtl')):
                continue
            g.write(line)


# --------------------------------------------------------------------------- Jaco
def build_jaco(out_dir: str):
    meshdir = os.path.join(out_dir, 'jaco', 'meshes')
    os.makedirs(meshdir, exist_ok=True)
    root = read_urdf(JACO_URDF)
    used = set()
    for link in root.findall('link'):
        for tag in ('visual', 'collision'):
            for el in list(link.findall(tag)):
                box = el.find('geometry/box')
                if box is not None and all(float(v) == 0 for v in box.get('size').split()):
                    link.remove(el)
                    continue
                mesh = el.find('geometry/mesh')
                if mesh is not None:
                    stem = os.path.splitext(os.path.basename(mesh.get('filename')))[0]
                    mesh.set('filename', stem + '.STL')
                    used.add(stem + '.STL')
    for tag in ('transmission', 'gazebo'):
        for el in root.findall(tag):
            root.remove(el)
    src_meshdir = os.path.join(os.path.dirname(JACO_URDF), 'meshes')
    for name in sorted(used):
        shutil.copyfile(os.path.join(src_meshdir, name), os.path.join(meshdir, name))
    mj = ET.SubElement(root, 'mujoco')
    ET.SubElement(mj, 'compiler', meshdir=meshdir, strippath='false', fusestatic='false',
                  discardvisual='false', balanceinertia='true')
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding='unicode'))
    spec.modelname = 'jaco_j2s7s300'
    # name the geoms so contacts can be reported per link
    for body in spec.bodies:
        for k, g in enumerate(body.geoms):
            g.name = '%s_%s%d' % (body.name, 'visual' if g.contype == 0 and g.conaffinity == 0 else 'collision', k)
    # the end-effector frame (PyBullet link 8) as a site for IK and velocity
    spec.body('j2s7s300_end_effector').add_site(name='end_effector', size=[0.005, 0, 0])
    _write_xml(spec, os.path.join(out_dir, 'jaco', 'jaco.xml'), 'legacy/assistive_gym/envs/assets/jaco/j2s7s300_gym.urdf')


# --------------------------------------------------------------------------- other robots (card #68)
# name -> (URDF under legacy/assistive_gym/envs/assets, tool link, end-effector link). The tool and end-effector
# links are the child links of upstream's left_tool_joint and left_end_effector joint indices
# (``agents/<robot>.py``; ScratchItch uses robot_arm = 'left'), read off PyBullet's joint table.
ROBOT_URDFS = {
    'pr2': ('PR2/pr2_no_torso_lift_tall.urdf', 'l_gripper_tool_frame', 'l_gripper_tool_frame'),
    'baxter': ('baxter/baxter_custom.urdf', 'left_gripper_base', 'left_gripper'),
    'sawyer': ('sawyer/sawyer.urdf', 'right_gripper_base', 'right_gripper'),
    'panda': ('panda/panda.urdf', 'panda_fingercenter', 'panda_fingercenter'),
    'stretch': ('stretch/stretch_uncalibrated.urdf', 'link_grasp_center', 'link_grasp_center'),
}
# The right arm of the two-armed robots (card #68 review, finding 1): (tool link, end-effector link), the
# child links of upstream's right_tool_joint and right_end_effector (PR2 54 and 54, Baxter 25 and 26),
# marked by the sites ``right_tool_mount`` and ``right_end_effector``. ScratchItch uses the left arm; the
# robot modules switch to this arm with ``arm='right'``. The Sawyer, Panda and Stretch have one arm
# (upstream gives both arms the same indices).
ROBOT_RIGHT_ARMS = {
    'pr2': ('r_gripper_tool_frame', 'r_gripper_tool_frame'),
    'baxter': ('right_gripper_base', 'right_gripper'),
}


FLAT_MESH_TOLERANCE = 1e-5   # m: a collision mesh thinner than this in some axis is dropped (build_robot)
PLACEHOLDER_GYRATION = 0.3   # m: see build_robot, inertia
PLACEHOLDER_MAX_MASS = 5.0   # kg


def read_mesh_vertices(path: str, scale=(1.0, 1.0, 1.0)) -> np.ndarray:
    """Vertices (n x 3, metres) of an STL (binary or ASCII), OBJ or COLLADA file, times ``scale``.
    COLLADA: the ``<float_array>`` of every ``*-positions`` source, with the file's unit; only files
    whose scene nodes have identity transforms are accepted (Baxter's two collision meshes)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.stl':
        with open(path, 'rb') as f:
            data = f.read()
        n = int(np.frombuffer(data[80:84], dtype='<u4')[0]) if len(data) >= 84 else -1
        if len(data) == 84 + 50 * n:
            rec = np.frombuffer(data[84:], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
            verts = rec['v'].reshape(-1, 3).astype(np.float64)
        else:
            verts = np.array([[float(x) for x in line.split()[1:4]] for line in data.decode('ascii', 'replace').splitlines()
                              if line.strip().startswith('vertex')])
    elif ext == '.obj':
        with open(path) as f:
            verts = np.array([[float(x) for x in line.split()[1:4]] for line in f if line.startswith('v ')])
    elif ext == '.dae':
        root = ET.parse(path).getroot()
        ns = {'c': root.tag[1:root.tag.index('}')]} if root.tag.startswith('{') else {'c': ''}
        q = (lambda t: 'c:' + t) if ns['c'] else (lambda t: t)
        unit = root.find('%s/%s' % (q('asset'), q('unit')), ns)
        meter = float(unit.get('meter', 1.0)) if unit is not None else 1.0
        for m in root.iter():
            if m.tag.endswith('matrix'):
                if not np.allclose([float(x) for x in m.text.split()], np.eye(4).ravel()):
                    raise ValueError('%s: node transforms are not supported' % path)
            elif m.tag.endswith(('translate', 'rotate', 'scale')) and m.tag.split('}')[-1] in ('translate', 'rotate', 'scale'):
                raise ValueError('%s: node transforms are not supported' % path)
        arrays = [fa for fa in root.iter() if fa.tag.endswith('float_array') and 'position' in (fa.get('id') or '').lower()]
        verts = np.concatenate([np.array(fa.text.split(), dtype=np.float64).reshape(-1, 3) for fa in arrays]) * meter
    else:
        raise ValueError('unsupported mesh format: %s' % path)
    return verts * np.asarray(scale, dtype=np.float64)


def write_hull_obj(path: str, verts: np.ndarray):
    """The convex hull of ``verts`` as an OBJ (outward triangles). Bullet collides with the convex hull
    of a URDF mesh (``btConvexHullShape``) and so does MuJoCo, so storing only the hull keeps the
    collision geometry and drops the rest of the file (card #68: the Stretch's STLs are 9.6 MB)."""
    from scipy.spatial import ConvexHull  # build-time dependency only
    verts = np.round(np.asarray(verts, dtype=np.float64), 6)
    hull = ConvexHull(verts)
    used = sorted(set(hull.simplices.ravel()))
    remap = {old: new + 1 for new, old in enumerate(used)}
    centre = verts[used].mean(axis=0)
    faces = []
    for simplex in hull.simplices:
        a, b, c = verts[simplex]
        if np.dot(np.cross(b - a, c - a), a - centre) < 0:
            simplex = simplex[[0, 2, 1]]
        faces.append([remap[i] for i in simplex])
    write_obj(path, [verts[i] for i in used], faces)


def _origin(el):
    o = el.find('origin') if el is not None else None
    xyz = [float(v) for v in o.get('xyz', '0 0 0').split()] if o is not None else [0.0, 0.0, 0.0]
    rpy = [float(v) for v in o.get('rpy', '0 0 0').split()] if o is not None else [0.0, 0.0, 0.0]
    return xyz, rpy


def build_robot(out_dir: str, name: str):
    """One robot of :data:`ROBOT_URDFS` (card #68), read with MuJoCo's URDF importer as the Jaco:

    * visual elements are dropped (most are COLLADA, which MuJoCo cannot read, and the rest are
      large); the collision geoms are drawn instead (geom group 0);
    * every collision mesh is replaced by its convex hull (:func:`write_hull_obj`), with the URDF's
      mesh scale applied;
    * sites: ``base_frame`` at the root link's ``<inertial>`` origin and ``tool_mount`` at the tool
      link's: PyBullet's base pose (``resetBasePositionAndOrientation``, ``getBasePositionAndOrientation``)
      and a constraint's parent frame are centre-of-mass frames, i.e. these frames (card #68 checks);
      ``end_effector`` at the end-effector link's frame (``getLinkState(...)[4:6]``); for the PR2 and
      the Baxter also ``right_tool_mount`` and ``right_end_effector`` on the right arm
      (:data:`ROBOT_RIGHT_ARMS`);
    * ``<mimic>`` tags are dropped (Bullet ignores them; MuJoCo would add joint equalities);
    * joint limits, damping and the URDF's masses and inertia tensors are kept, except tensors that
      are not physical (below).
    Gravity compensation, servos, frozen joints and mass changes are task settings (``envs/agents/``)."""
    urdf_rel, tool_link, ee_link = ROBOT_URDFS[name]
    urdf = os.path.join(REF_ASSETS, urdf_rel)
    src_dir = os.path.dirname(urdf)
    meshdir = os.path.join(out_dir, name, 'meshes')
    os.makedirs(meshdir, exist_ok=True)
    root = read_urdf(urdf)
    hulls = {}   # (source path, scale) -> written file name
    for link in root.findall('link'):
        for el in link.findall('visual'):
            link.remove(el)
        for el in link.findall('collision'):
            mesh = el.find('geometry/mesh')
            if mesh is None:
                continue
            src = os.path.normpath(os.path.join(src_dir, mesh.get('filename').replace('package://', '')))
            scale = tuple(float(v) for v in mesh.get('scale', '1 1 1').split())
            key = (src, scale)
            if key not in hulls:
                verts = read_mesh_vertices(src, scale)
                if np.ptp(verts, axis=0).min() < FLAT_MESH_TOLERANCE:
                    # a zero-thickness mesh has no volume to collide with (the Stretch's two ArUco
                    # markers on the base, 6 x 6 cm, 0 m thick); MuJoCo cannot make a hull of it
                    link.remove(el)
                    continue
                stem = os.path.splitext(os.path.basename(src))[0].lower()
                if scale != (1.0, 1.0, 1.0):
                    stem += '_scaled'
                fname = stem + '.obj'
                k = 1
                while fname in hulls.values():
                    k += 1
                    fname = '%s_%d.obj' % (stem, k)
                write_hull_obj(os.path.join(meshdir, fname), verts)
                hulls[key] = fname
            mesh.set('filename', hulls[key])
            if 'scale' in mesh.attrib:
                del mesh.attrib['scale']
    for tag in ('transmission', 'gazebo'):
        for el in root.findall(tag):
            root.remove(el)
    # Bullet ignores <mimic> (each gripper joint is set on its own); MuJoCo would make it a joint
    # equality constraint
    for joint in root.findall('joint'):
        for el in joint.findall('mimic'):
            joint.remove(el)
    # Inertia tensors that are not physical are replaced by the collision shapes' inertia as uniform
    # solids with the URDF's mass and centre of mass (the human's rule; a link without collision
    # shapes gets a 1 cm ball). Not physical: not positive definite, principal moments that break
    # the triangle inequality (the Stretch's, as upstream's stretch.py notes), or a placeholder: a
    # radius of gyration sqrt(I_max / m) of PLACEHOLDER_GYRATION or more on a link lighter than
    # PLACEHOLDER_MAX_MASS (the Panda's 1 kg m^2 on every link, the Rethink grippers' fingers, the
    # PR2's sensor frames and roll links, the Stretch's grasp centre). Upstream does not read these
    # tensors for any robot but the PR2 (URDF_USE_INERTIA_FROM_FILE): Bullet computes its own from
    # the collision shapes, scaled to the mass. Real tensors (the arms' links) are kept, as for the Jaco.
    bad_inertia = {}
    for link in root.findall('link'):
        inertia = link.find('inertial/inertia')
        if inertia is None:
            continue
        g = {k: float(inertia.get(k, 0)) for k in ('ixx', 'ixy', 'ixz', 'iyy', 'iyz', 'izz')}
        tensor = np.array([[g['ixx'], g['ixy'], g['ixz']], [g['ixy'], g['iyy'], g['iyz']], [g['ixz'], g['iyz'], g['izz']]])
        ev = np.linalg.eigvalsh(tensor)
        mass = float(link.find('inertial/mass').get('value'))
        if mass <= 0:
            # a massless frame keeps no inertia (some URDFs give them 1 kg m^2, which MuJoCo would add
            # to the body they are welded to)
            inertia.attrib.update(ixx='0', iyy='0', izz='0', ixy='0', ixz='0', iyz='0')
            continue
        invalid = ev.min() <= 1e-9 * ev.max() or ev[0] + ev[1] <= ev[2] * (1 + 1e-6)
        placeholder = mass < PLACEHOLDER_MAX_MASS and np.sqrt(max(ev.max(), 0.0) / mass) >= PLACEHOLDER_GYRATION
        if invalid or placeholder:
            bad_inertia[link.get('name')] = mass
            inertia.attrib.update(ixx='1e-6', iyy='1e-6', izz='1e-6', ixy='0', ixz='0', iyz='0')
    links = {link.get('name'): link for link in root.findall('link')}
    children = {j.find('child').get('link') for j in root.findall('joint')}
    root_link = next(n for n in links if n not in children)
    mj = ET.SubElement(root, 'mujoco')
    ET.SubElement(mj, 'compiler', meshdir=meshdir, strippath='false', fusestatic='false',
                  discardvisual='false', balanceinertia='true')
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding='unicode'))
    spec.modelname = name
    for body in spec.bodies:
        for k, g in enumerate(body.geoms):
            g.name = '%s_collision%d' % (body.name, k)
    if bad_inertia:
        shaped = {n: m for n, m in bad_inertia.items()
                  if any(g.contype or g.conaffinity for g in spec.body(n).geoms)}
        set_inertia_from_geometry(spec, shaped)
        for n, m in bad_inertia.items():
            body = spec.body(n)
            body.fullinertia = [np.nan] * 6   # the importer's tensor; the diagonal one replaces it
            body.ipos = _origin(links[n].find('inertial'))[0]   # keep the URDF's centre of mass
            if n not in shaped:   # no collision shape (e.g. a dropped flat mesh): a 1 cm ball
                body.explicitinertial = True
                body.mass = m
                body.iquat = [1, 0, 0, 0]
                body.inertia = [0.4 * m * 0.01 ** 2] * 3
    mounts = [('base_frame', root_link), ('tool_mount', tool_link)]
    ends = [('end_effector', ee_link)]
    if name in ROBOT_RIGHT_ARMS:
        right_tool, right_ee = ROBOT_RIGHT_ARMS[name]
        mounts.append(('right_tool_mount', right_tool))
        ends.append(('right_end_effector', right_ee))
    for site, link in mounts:
        xyz, rpy = _origin(links[link].find('inertial'))
        spec.body(link).add_site(name=site, pos=xyz, quat=list(quat_from_euler(rpy)), size=[0.005, 0, 0])
    for site, link in ends:
        spec.body(link).add_site(name=site, size=[0.005, 0, 0])
    source = 'legacy/assistive_gym/envs/assets/' + urdf_rel
    visuals = add_robot_visuals(spec, out_dir, name)
    if visuals:
        source += ' and, for the visual geoms, %s/visuals.json (%s)' % (name, visuals)
    _write_xml(spec, os.path.join(out_dir, name, '%s.xml' % name), source)


VISUAL_FILES = ('visuals.json', 'VISUALS_LICENSE', 'VISUALS_SOURCE.md')
VISUAL_GROUP = 1       # drawn (as the wheelchair's and the bed's visual meshes)
HIDDEN_GROUP = 3       # collision geoms that have a visual twin: not drawn, still colliding


def add_robot_visuals(spec: mujoco.MjSpec, out_dir: str, name: str) -> str:
    """Visual meshes for a robot that has ``<name>/visuals.json`` beside this script (card #192).

    The meshes are not made here: ``tools/import_robot_visuals.py`` took them from MuJoCo Menagerie
    or robosuite, put them in this model's link frames and simplified them. They are inputs, read
    from the committed folder and copied to ``out_dir``. Each becomes a mesh geom on its body with
    no contact (``contype`` and ``conaffinity`` 0) and no mass (density 0; the mesh's own inertia is
    computed as a shell so that flat pieces compile), in group :data:`VISUAL_GROUP`. The collision
    geoms of a body that got a visual move to group :data:`HIDDEN_GROUP`, and so do those of the
    bodies ``visuals.json`` lists under ``hide_collision_bodies`` (the Baxter's two head spheres,
    whose head is drawn by another link's mesh); other bodies without a visual (the Sawyer's and the
    Baxter's pedestal) keep theirs drawn. Returns the source for the file header,
    '' for a robot without visuals."""
    src = os.path.join(HERE, name)
    if not os.path.isfile(os.path.join(src, 'visuals.json')):
        return ''
    with open(os.path.join(src, 'visuals.json')) as f:
        meta = json.load(f)
    dst = os.path.join(out_dir, name)
    os.makedirs(os.path.join(dst, 'meshes'), exist_ok=True)
    files = list(VISUAL_FILES) + [os.path.join('meshes', g['mesh']) for g in meta['geoms']]
    if os.path.abspath(src) != os.path.abspath(dst):
        for rel in files:
            shutil.copyfile(os.path.join(src, rel), os.path.join(dst, rel))
    dressed, count = set(), {}
    for g in meta['geoms']:
        stem = os.path.splitext(g['mesh'])[0]
        mesh = spec.add_mesh(name=stem, file=g['mesh'])
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        k = count.get(g['body'], 0)
        count[g['body']] = k + 1
        spec.body(g['body']).add_geom(name='%s_visual%d' % (g['body'], k), type=mujoco.mjtGeom.mjGEOM_MESH, meshname=stem,
                                      contype=0, conaffinity=0, group=VISUAL_GROUP, density=0, rgba=g['rgba'])
        dressed.add(g['body'])
    for body in sorted(dressed | set(meta.get('hide_collision_bodies', []))):
        for g in spec.body(body).geoms:
            if g.contype or g.conaffinity:
                g.group = HIDDEN_GROUP
    return '%s @ %s, %s' % (meta['source'], meta['commit'][:12], meta['licence'])


# --------------------------------------------------------------------------- wheelchair
def build_wheelchair(out_dir: str):
    meshdir = os.path.join(out_dir, 'wheelchair', 'meshes')
    os.makedirs(meshdir, exist_ok=True)
    parts = write_parts(os.path.join(WHEELCHAIR_DIR, 'wheelchair_permobil_reduced_compressed_vhacd.obj'),
                        meshdir, 'wheelchair_collision')
    copy_obj_geometry(os.path.join(WHEELCHAIR_DIR, 'wheelchair_permobil_reduced_compressed.obj'),
                      os.path.join(meshdir, 'wheelchair_visual.obj'))
    spec = mujoco.MjSpec()
    spec.modelname = 'wheelchair_jaco'
    spec.meshdir = meshdir
    white = [1, 1, 1, 1]
    # wheelchair_jaco.urdf, link "root": mesh frame rpy (pi/2, 0, pi), scale 0.15, mass 0 (static)
    body = spec.worldbody.add_body(name='wheelchair')
    q_mesh = quat_from_euler([np.pi / 2.0, 0, np.pi])
    for k, fname in enumerate(parts):
        spec.add_mesh(name='wheelchair_collision_%d' % k, file=fname, scale=[0.15] * 3)
        body.add_geom(name='wheelchair_collision_%d' % k, type=mujoco.mjtGeom.mjGEOM_MESH,
                      meshname='wheelchair_collision_%d' % k, quat=list(q_mesh), group=3, rgba=white)
    spec.add_mesh(name='wheelchair_visual', file='wheelchair_visual.obj', scale=[0.15] * 3)
    body.add_geom(name='wheelchair_visual', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='wheelchair_visual',
                  quat=list(q_mesh), contype=0, conaffinity=0, group=1, rgba=white)
    # links "wheelchair_link" and "wheelchair_link2": visual-only cylinders (the arm mount),
    # child frames at rpy (pi/2, 0, pi) of the root
    for name, xyz, rpy in (('wheelchair_mount_post', (0.35, 0.3, -0.15), (0, 0, 0)),
                           ('wheelchair_mount_bar', (0.175, 0.3, 0.0075), (0, np.pi / 2.0, 0))):
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.0425, 0.2, 0],
                      pos=list(rotate(q_mesh, xyz)), quat=list(quat_mul(q_mesh, quat_from_euler(rpy))),
                      contype=0, conaffinity=0, group=1, rgba=white)
    _write_xml(spec, os.path.join(out_dir, 'wheelchair', 'wheelchair.xml'),
               'legacy/assistive_gym/envs/assets/wheelchair/wheelchair_jaco.urdf')


# --------------------------------------------------------------------------- scratcher
def build_scratcher(out_dir: str):
    os.makedirs(os.path.join(out_dir, 'scratcher'), exist_ok=True)
    spec = mujoco.MjSpec()
    spec.modelname = 'scratcher'
    white = [1, 1, 1, 1]
    body = spec.worldbody.add_body(name='scratcher')
    # tool_scratch.urdf: handle (base), "tool" (shaft) and "tool_tip", 0.1 kg each, welded together
    # (card #85: upstream's real masses; the fork made the two child links massless). Centre of mass
    # and inertia come from the shapes as uniform solids with those masses: the URDF's 1 kg m^2 per
    # link is not physical for 0.1 kg parts a few cm across.
    body.add_geom(name='scratcher_handle', type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.025] * 3, rgba=white,
                  mass=SCRATCHER_PART_MASS)
    body.add_geom(name='scratcher_shaft', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.01, 0.025, 0],
                  pos=[0.05, 0, 0], quat=list(quat_from_euler([0, 1.5708, 0])), rgba=white, mass=SCRATCHER_PART_MASS)
    body.add_geom(name='scratcher_tip', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], pos=[0.075, 0, 0],
                  rgba=white, mass=SCRATCHER_PART_MASS)
    body.add_site(name='tool_tip', pos=[0.075, 0, 0], size=[0.005, 0, 0])
    _write_xml(spec, os.path.join(out_dir, 'scratcher', 'scratcher.xml'),
               'legacy/assistive_gym/envs/assets/scratcher/tool_scratch.urdf')


# --------------------------------------------------------------------------- spoon, cup (card #70), scooper (card #71)
def build_mesh_tool(out_dir: str, name: str):
    folder, visual, vhacd, scale, inertia, licence = MESH_TOOLS[name]
    meshdir = os.path.join(out_dir, name, 'meshes')
    os.makedirs(meshdir, exist_ok=True)
    if licence:
        shutil.copyfile(os.path.join(folder, licence), os.path.join(out_dir, name, licence))
    parts = write_parts(os.path.join(folder, vhacd), meshdir, '%s_collision' % name)
    copy_obj_geometry(os.path.join(folder, visual), os.path.join(meshdir, '%s_visual.obj' % name))
    spec = mujoco.MjSpec()
    spec.modelname = name
    spec.meshdir = meshdir
    white = [1, 1, 1, 1]
    # the body frame is the mesh frame, PyBullet's base frame (upstream's observed tool pose)
    body = spec.worldbody.add_body(name=name, mass=MESH_TOOL_MASS, ipos=[0, 0, 0], inertia=list(inertia))
    body.explicitinertial = True
    for k, fname in enumerate(parts):
        mesh = '%s_collision_%d' % (name, k)
        spec.add_mesh(name=mesh, file=fname, scale=[scale] * 3)
        body.add_geom(name=mesh, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, margin=HULL_MARGIN, group=3, rgba=white)
    spec.add_mesh(name='%s_visual' % name, file='%s_visual.obj' % name, scale=[scale] * 3)
    body.add_geom(name='%s_visual' % name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname='%s_visual' % name,
                  contype=0, conaffinity=0, group=1, rgba=white)
    body.add_site(name='tool_base', size=[0.005, 0, 0])
    _write_xml(spec, os.path.join(out_dir, name, '%s.xml' % name),
               'legacy/assistive_gym/envs/assets/%s/%s' % (os.path.basename(folder), visual))


# --------------------------------------------------------------------------- wiper, nightstand (card #71)
def build_wiper(out_dir: str):
    os.makedirs(os.path.join(out_dir, 'wiper'), exist_ok=True)
    spec = mujoco.MjSpec()
    spec.modelname = 'wiper'
    body = spec.worldbody.add_body(name='wiper', mass=WIPER_MASS, ipos=list(WIPER_COM), inertia=list(WIPER_INERTIA))
    body.explicitinertial = True
    for name, size, z in WIPER_BOXES:
        # the cloth has an invisible material upstream; it is what wipes
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=list(size), pos=[0, 0, z],
                      rgba=[1, 1, 1, 0] if name == 'wiper_cloth' else [1, 1, 1, 1])
    body.add_site(name='tool_base', size=[0.005, 0, 0])
    body.add_site(name='tool_cloth', pos=[0, 0, WIPER_BOXES[-1][2]], size=[0.005, 0, 0])
    _write_xml(spec, os.path.join(out_dir, 'wiper', 'wiper.xml'), 'legacy/assistive_gym/envs/assets/bed_bathing/wiper.urdf')


def build_nightstand(out_dir: str):
    meshdir = os.path.join(out_dir, 'nightstand', 'meshes')
    os.makedirs(meshdir, exist_ok=True)
    copy_obj_geometry(os.path.join(NIGHTSTAND_DIR, 'nightstand.obj'), os.path.join(meshdir, 'nightstand.obj'))
    spec = mujoco.MjSpec()
    spec.modelname = 'nightstand'
    spec.meshdir = meshdir
    white = [1, 1, 1, 1]
    # nightstand.urdf: static, mesh scale 0.275 at rpy (pi/2, 0, 0); the collision shape is the mesh's convex hull
    body = spec.worldbody.add_body(name='nightstand')
    spec.add_mesh(name='nightstand', file='nightstand.obj', scale=[0.275] * 3)
    q_mesh = list(quat_from_euler([np.pi / 2.0, 0, 0]))
    body.add_geom(name='nightstand_collision', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='nightstand', quat=q_mesh,
                  margin=HULL_MARGIN, group=3, rgba=white)
    body.add_geom(name='nightstand_visual', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='nightstand', quat=q_mesh,
                  contype=0, conaffinity=0, group=1, rgba=[0.5, 0.5, 0.5, 1])
    _write_xml(spec, os.path.join(out_dir, 'nightstand', 'nightstand.xml'),
               'legacy/assistive_gym/envs/assets/nightstand/nightstand.urdf')


# --------------------------------------------------------------------------- table, bowl (card #70)
def build_table(out_dir: str):
    os.makedirs(os.path.join(out_dir, 'table'), exist_ok=True)
    spec = mujoco.MjSpec()
    spec.modelname = 'table'
    white = [1, 1, 1, 1]
    body = spec.worldbody.add_body(name='table')
    body.add_geom(name='table_top', type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.75, 0.5, 0.025], pos=[0, 0, 0.7], rgba=white)
    for k, (x, y) in enumerate(((-0.65, -0.4), (-0.65, 0.4), (0.65, -0.4), (0.65, 0.4))):
        body.add_geom(name='table_leg_%d' % k, type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.04, 0.04, 0.35],
                      pos=[x, y, 0.365], contype=0, conaffinity=0, group=1, rgba=white)
    _write_xml(spec, os.path.join(out_dir, 'table', 'table.xml'), 'legacy/assistive_gym/envs/assets/table/table_tall.urdf')


def build_bowl(out_dir: str):
    meshdir = os.path.join(out_dir, 'bowl', 'meshes')
    os.makedirs(meshdir, exist_ok=True)
    shutil.copyfile(os.path.join(DINNERWARE_DIR, DINNERWARE_LICENSE), os.path.join(out_dir, 'bowl', DINNERWARE_LICENSE))
    parts = write_parts(os.path.join(DINNERWARE_DIR, 'bowl_vhacd.obj'), meshdir, 'bowl_collision')
    copy_obj_geometry(os.path.join(DINNERWARE_DIR, 'bowl.obj'), os.path.join(meshdir, 'bowl_visual.obj'))
    spec = mujoco.MjSpec()
    spec.modelname = 'bowl'
    spec.meshdir = meshdir
    white = [1, 1, 1, 1]
    body = spec.worldbody.add_body(name='bowl', mass=BOWL_MASS, ipos=list(BOWL_COM), inertia=list(BOWL_INERTIA))
    body.explicitinertial = True
    q_mesh = list(quat_from_euler([1.57079632679, 0, 0]))
    for k, fname in enumerate(parts):
        mesh = 'bowl_collision_%d' % k
        spec.add_mesh(name=mesh, file=fname, scale=[0.75] * 3)
        body.add_geom(name=mesh, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, quat=q_mesh, margin=HULL_MARGIN,
                      group=3, rgba=white)
    spec.add_mesh(name='bowl_visual', file='bowl_visual.obj', scale=[0.75] * 3)
    body.add_geom(name='bowl_visual', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='bowl_visual', quat=q_mesh,
                  contype=0, conaffinity=0, group=1, rgba=white)
    _write_xml(spec, os.path.join(out_dir, 'bowl', 'bowl.xml'), 'legacy/assistive_gym/envs/assets/dinnerware/bowl.urdf')


# --------------------------------------------------------------------------- bed
def build_bed(out_dir: str):
    meshdir = os.path.join(out_dir, 'bed', 'meshes')
    os.makedirs(meshdir, exist_ok=True)
    parts = write_parts(os.path.join(BED_DIR, 'bed_single_reduced_vhacd.obj'), meshdir, 'bed_collision')
    copy_obj_geometry(os.path.join(BED_DIR, 'bed_single_reduced.obj'), os.path.join(meshdir, 'bed_visual.obj'))
    spec = mujoco.MjSpec()
    spec.modelname = 'bed'
    spec.meshdir = meshdir
    white = [1, 1, 1, 1]
    # bed.urdf, link "root": mesh frame rpy (pi/2, 0, 0), scale 1.1, mass 0 (static)
    body = spec.worldbody.add_body(name='bed')
    q_mesh = quat_from_euler([np.pi / 2.0, 0, 0])
    for k, fname in enumerate(parts):
        spec.add_mesh(name='bed_collision_%d' % k, file=fname, scale=[1.1] * 3)
        body.add_geom(name='bed_collision_%d' % k, type=mujoco.mjtGeom.mjGEOM_MESH, meshname='bed_collision_%d' % k,
                      quat=list(q_mesh), group=3, rgba=white)
    spec.add_mesh(name='bed_visual', file='bed_visual.obj', scale=[1.1] * 3)
    body.add_geom(name='bed_visual', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='bed_visual', quat=list(q_mesh),
                  contype=0, conaffinity=0, group=1, rgba=white)
    _write_xml(spec, os.path.join(out_dir, 'bed', 'bed.xml'), 'legacy/assistive_gym/envs/assets/bed/bed.urdf')


# --------------------------------------------------------------------------- human
def build_humans(out_dir: str):
    meshdir = os.path.join(out_dir, 'human', 'meshes')
    os.makedirs(meshdir, exist_ok=True)
    for gender, (visual, vhacd) in HEAD_FILES.items():
        parts = write_parts(os.path.join(HEAD_DIR, vhacd), meshdir, 'head_%s_collision' % gender)
        copy_obj_geometry(os.path.join(HEAD_DIR, visual), os.path.join(meshdir, 'head_%s.obj' % gender))
        spec = build_human_spec(human_params(gender), parts, 'head_%s.obj' % gender, meshdir=meshdir)
        _write_xml(spec, os.path.join(out_dir, 'human', 'human_%s.xml' % gender),
                   'assistive_mujoco/envs/human_params.py (numbers of legacy/assistive_gym/envs/human_creation.py)')


def build_all(out_dir: str = HERE):
    build_jaco(out_dir)
    for name in ROBOT_URDFS:
        build_robot(out_dir, name)
    build_wheelchair(out_dir)
    build_scratcher(out_dir)
    build_humans(out_dir)
    build_bed(out_dir)
    for name in MESH_TOOLS:
        build_mesh_tool(out_dir, name)
    build_table(out_dir)
    build_bowl(out_dir)
    build_wiper(out_dir)
    build_nightstand(out_dir)


GENERATED = (('jaco',) + tuple(ROBOT_URDFS) + ('wheelchair', 'scratcher', 'human', 'bed') + tuple(MESH_TOOLS)
             + ('table', 'bowl', 'wiper', 'nightstand'))


# A number is a whole whitespace- or quote-delimited token (an attribute value or one entry of a list of
# them); digits inside a name or path (``mesh_01.obj``, ``link_1``) are text and must match exactly.
_NUMBER = re.compile(r'(?<=["\s])(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)(?=["\s])')
ROUNDING = 1e-8   # relative to max(1, |value|): what the last digit may differ by between machines
_GEOM = re.compile(r'<geom [^>]*>')
_DEFAULT_POSE = re.compile(r' (?:pos="-?0 -?0 -?0"|quat="1 -?0 -?0 -?0")')


def without_default_poses(xml: str) -> str:
    """The text without ``pos="0 0 0"`` and ``quat="1 0 0 0"`` on geoms. MuJoCo leaves out an
    attribute that is exactly its default and writes one that only prints as it, and which of the
    two a mesh geom gets differs between aarch64 and x86."""
    return _GEOM.sub(lambda m: _DEFAULT_POSE.sub('', m.group(0)), xml)


def number_difference(a: str, b: str):
    """The largest difference, relative to max(1, |value|), between the numbers of two texts that are
    otherwise identical; None if anything but a number differs (names and paths must match exactly)."""
    a, b = _NUMBER.split(a), _NUMBER.split(b)     # text, number, text, number, ..., text
    if len(a) != len(b) or a[::2] != b[::2]:
        return None
    return max((abs(float(x) - float(y)) / max(1.0, abs(float(x))) for x, y in zip(a[1::2], b[1::2])), default=0.0)


def _report_difference(built: str, committed: str, name: str) -> int:
    """0 if the two files differ only in rounding (numbers within :data:`ROUNDING`, default geom
    poses written or left out), else 1; either way say what differs."""
    if not name.endswith('.xml') or not (os.path.isfile(built) and os.path.isfile(committed)):
        print('differs: %s' % name)
        return 1
    with open(built) as f, open(committed) as g:
        a, b = f.read(), g.read()
    largest = number_difference(without_default_poses(a), without_default_poses(b))
    lines = [(x, y) for x, y in zip(a.splitlines(), b.splitlines()) if x != y]
    same = largest is not None and largest <= ROUNDING
    print('%s: %s (%d lines, largest number difference %s)' % ('rounding only' if same else 'differs', name,
          len(lines), 'n/a: more than numbers differ' if largest is None else '%.1e' % largest))
    for x, y in lines[:1 if same else 5]:
        print('  built     %s\n  committed %s' % (x.strip(), y.strip()))
    return 0 if same else 1


def check(out_dir: str = HERE) -> int:
    """Rebuild into a temporary folder and compare with the committed assets. Returns the number of differences.
    MJCF computed from meshes can differ between machines by rounding, so XML files that differ only by
    that (:func:`_report_difference`) count as the same; everything else byte for byte."""
    tmp = tempfile.mkdtemp(prefix='assistive_mujoco_assets_')
    try:
        build_all(tmp)
        diffs = 0
        for sub in GENERATED:
            cmp = filecmp.dircmp(os.path.join(tmp, sub), os.path.join(out_dir, sub))
            stack = [cmp]
            while stack:
                c = stack.pop()
                for side, names in ((c.left, c.left_only), (c.right, c.right_only), (c.right, c.diff_files)):
                    for name in names:
                        path = os.path.join(side, name)
                        if os.path.isdir(path) and not os.listdir(path):
                            continue   # git keeps no empty folder (the Sawyer has no mesh, card #68)
                        rel = '%s/%s' % (os.path.relpath(c.right, out_dir), name)
                        diffs += _report_difference(os.path.join(c.left, name), os.path.join(c.right, name), rel)
                stack.extend(c.subdirs.values())
        return diffs
    finally:
        shutil.rmtree(tmp)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--out', default=HERE)
    p.add_argument('--check', action='store_true', help='rebuild in a temp dir and diff against --out')
    args = p.parse_args(argv)
    if args.check:
        n = check(args.out)
        print('assets up to date' if n == 0 else '%d generated files differ' % n)
        sys.exit(1 if n else 0)
    build_all(args.out)
    print('wrote assets under %s' % args.out)


if __name__ == '__main__':
    main()
