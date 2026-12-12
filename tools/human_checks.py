"""Numbers for card #69 (the full human model), MuJoCo port against upstream's own human.

    python tools/human_checks.py --out <new folder>
        [--only table,draws,settle,tremor,pinch,damping,setups,limits,control,speed] [--reference DIR]

``--reference`` is the folder with upstream's files from the hub script
``experiments/files/2026-12-10-card69-human/upstream_human_dump.py`` (``human_links.json``,
``human_draws.jsonl`` or the compact copy, ``bed_settle.jsonl``) and ``upstream_tremor.py``
(``tremor_upstream.csv``); default: the fork's copy in
``tests/mujoco/reference/upstream_fb799c3/card69``.

Writes into --out:
  sizes.csv, sizes_table.md   per size case and body: segment length (distance to the parent body's frame), shape
                              radius and length, shape offset and mass, port vs upstream, and the frame positions'
                              largest difference; the table in markdown
  draws.txt                   draw_human with np.random.RandomState(seed) against upstream Human.init (600 records)
  bed_settle.csv, bed_settle.txt  the settle on the bed vs upstream's, seeds 0-9 (upstream's noise replayed)
  tremor.csv, tremor_summary.txt  100 seeds x 200 steps per case (tremor human: seated right arm, left arm, head;
                              lying right arm; seated controllable right arm with random actions): force on the human
                              at every step end and physics substep, joint speed, NaN, solver warnings, clamps, how far
                              each joint trembles; and upstream's step-end numbers for the cases it has
  pinch.csv, pinch.txt        the controllable case's large forces: where they come from (diagnostic variants)
  damping.txt                 tremble amplitude against the servo damping factor (diagnostic)
  setups.csv, setups_summary.txt  5 s (50 steps) of every set-up x gender x impairment, zero actions: motion of the
                              welded bodies, of any body and live-joint drift (the largest at any physics substep,
                              and at the end), forces; and the passive human under real gravity
  arm_limits.txt              realistic arm limits: classifier on uniform poses, and a controllable arm driven into an
                              invalid pose (resets, final pose valid)
  control.txt                 HumanTesting: spaces, position and torque control of one joint
  speed.txt                   steps per second and reset times
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import mujoco  # noqa: E402

from assistive_mujoco.core.sim import Simulator, SimulationUnstable  # noqa: E402
from assistive_mujoco.core.transforms import quat_from_euler, wxyz_to_xyzw, xyzw_to_wxyz  # noqa: E402
from assistive_mujoco.envs import human_setups as setups  # noqa: E402
from assistive_mujoco.envs.agents.human import (arm_limits_model, arm_pose_features, draw_human,  # noqa: E402
                                                group_joints, joint_names_by_index, JOINT_GROUP_INDICES)
from assistive_mujoco.envs.human_creation import BodySize, human_spec, params_for  # noqa: E402
from assistive_mujoco.envs.human_params import SITTING_POSE  # noqa: E402
from assistive_mujoco.envs.human_testing import HumanSceneEnv, HumanTestingEnv  # noqa: E402

REFERENCE = os.path.join(REPO, 'tests', 'mujoco', 'reference', 'upstream_fb799c3', 'card69')
CHECKS = ('table', 'draws', 'settle', 'tremor', 'pinch', 'damping', 'setups', 'limits', 'control', 'speed')


def _w(out, name, lines):
    with open(os.path.join(out, name), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def _csv(out, name, rows):
    with open(os.path.join(out, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- table
def port_human(gender, mass, rs, hs, ls):
    """Compiled jointed human of this size at upstream create_human's final pose (zero clipped to the limits)."""
    size = BodySize(mass, rs, hs)
    model = human_spec(gender, size, limit_scale=ls).compile()
    data = mujoco.MjData(model)
    data.qpos[model.jnt_qposadr] = np.clip(0.0, model.jnt_range[:, 0], model.jnt_range[:, 1])
    mujoco.mj_kinematics(model, data)
    return model, data, params_for(gender, size)


def size_rows(case):
    """One row per port body: port and upstream values side by side."""
    model, data, params = port_human(case['gender'], case['mass_arg'], case['radius_scale'], case['height_scale'],
                                     case['limit_scale'])
    up = {l['link']: l for l in case['links']}
    chest = model.body('chest').id
    rows = []
    by_name = {b.name: b for b in params.bodies}
    for b in params.bodies:
        bid = model.body(b.name).id
        L = b.pybullet_link
        u = up[L]
        # upstream mass of the body: its shape link plus the helper links of its joints
        links = sorted({L} | {j.pybullet_index for j in b.joints})
        up_mass = sum(up[k]['mass'] for k in links)
        pos = data.xpos[bid] - data.xpos[chest]
        up_pos = np.array(u['frame_pos_rel_base'])
        if b.parent is not None:
            pb = by_name[b.parent]
            seg = np.linalg.norm(data.xpos[bid] - data.xpos[model.body(b.parent).id])
            up_seg = np.linalg.norm(up_pos - np.array(up[pb.pybullet_link]['frame_pos_rel_base']))
        else:
            seg = up_seg = 0.0
        geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == bid and model.geom_contype[g]
                 and int(model.geom_type[g]) in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_SPHERE))]
        shapes = [s for s in u['collision_shapes'] if s['type'] in ('capsule', 'sphere')]
        row = dict(gender=case['gender'], mass_arg=case['mass_arg'], radius_scale=case['radius_scale'],
                   height_scale=case['height_scale'], limit_scale=case['limit_scale'], body=b.name, link=L,
                   segment_port=seg, segment_up=up_seg, frame_diff=float(np.linalg.norm(pos - up_pos)),
                   mass_port=float(model.body_mass[bid]), mass_up=float(up_mass), radius_port='', radius_up='',
                   length_port='', length_up='', offset_diff='', shape='mesh' if not shapes else shapes[0]['type'])
        if shapes and geoms:
            g, s = geoms[0], shapes[0]
            if s['type'] == 'capsule':
                row.update(radius_port=float(model.geom_size[g, 0]), radius_up=s['dimensions'][1],
                           length_port=float(2 * model.geom_size[g, 1]), length_up=s['dimensions'][0])
            else:
                row.update(radius_port=float(model.geom_size[g, 0]), radius_up=s['dimensions'][0],
                           length_port=0.0, length_up=0.0)
            row['offset_diff'] = float(np.linalg.norm(model.geom_pos[g] - np.array(s['local_pos'])))
        # every shape of the body (zip in order), not only the first
        diffs = [0.0]
        for g, s in zip(geoms, shapes):
            if s['type'] == 'capsule':
                diffs += [abs(model.geom_size[g, 0] - s['dimensions'][1]), abs(2 * model.geom_size[g, 1] - s['dimensions'][0])]
            else:
                diffs += [abs(model.geom_size[g, 0] - s['dimensions'][0])]
            diffs.append(float(np.linalg.norm(model.geom_pos[g] - np.array(s['local_pos']))))
        row.update(shapes_port=len(geoms), shapes_up=len(shapes), all_shapes_max_diff=float(max(diffs)))
        rows.append(row)
    return rows, model


def check_table(out, ref):
    cases = json.load(open(os.path.join(ref, 'human_links.json')))['cases']
    rows = []
    lines = ['# Capsule human, port vs upstream create_human (fb799c3), %d size cases' % len(cases), '']
    worst = dict(segment=0.0, frame=0.0, radius=0.0, length=0.0, offset=0.0)
    mass_notes = []
    limit_worst = 0.0
    for case in cases:
        r, model = size_rows(case)
        rows += r
        for x in r:
            worst['segment'] = max(worst['segment'], abs(x['segment_port'] - x['segment_up']))
            worst['frame'] = max(worst['frame'], x['frame_diff'])
            if x['radius_port'] != '':
                worst['radius'] = max(worst['radius'], abs(x['radius_port'] - x['radius_up']))
                worst['length'] = max(worst['length'], abs(x['length_port'] - x['length_up']))
                worst['offset'] = max(worst['offset'], x['offset_diff'])
            if abs(x['mass_port'] - x['mass_up']) > 1e-9:
                mass_notes.append('%s %s: port %.4f kg, upstream %.4f kg' % (case['gender'], x['body'], x['mass_port'],
                                                                             x['mass_up']))
        # joint limits
        names = joint_names_by_index()
        up = {l['link']: l for l in case['links']}
        for idx, name in names.items():
            jid = model.joint(name).id
            limit_worst = max(limit_worst, abs(model.jnt_range[jid, 0] - up[idx]['lower']),
                              abs(model.jnt_range[jid, 1] - up[idx]['upper']))
        total = sum(model.body_mass[1:])
        lines.append('- %s, mass %s, radius_scale %.2f, height_scale %.2f, limit_scale %.2f: total mass port %.4f kg, '
                     'upstream %.4f kg; hand radius port %.4f, upstream %.4f'
                     % (case['gender'], case['mass_arg'], case['radius_scale'], case['height_scale'],
                        case['limit_scale'], total, case['total_mass'],
                        params_for(case['gender'], BodySize(case['mass_arg'], case['radius_scale'],
                                                            case['height_scale'])).hand_radius, case['hand_radius']))
    n_up = sum(x['shapes_up'] for x in rows)
    n_port = sum(x['shapes_port'] for x in rows)
    mismatched = sorted({x['body'] for x in rows if x['shapes_port'] != x['shapes_up']})
    lines += ['', 'Capsule and sphere shapes compared: port %d, upstream %d over all cases (bodies whose counts differ: %s); '
              'largest radius, length or offset difference over every shape: %.2e m'
              % (n_port, n_up, ', '.join(mismatched) or 'none', max(x['all_shapes_max_diff'] for x in rows)),
              'Largest differences over all cases and bodies (m): segment length %.2e, frame position %.2e, '
              'radius %.2e, capsule length %.2e, shape offset %.2e (first shape of each body); joint limits %.2e rad'
              % (worst['segment'], worst['frame'], worst['radius'], worst['length'], worst['offset'], limit_worst),
              '', 'Masses that differ (by design: upstream puts 0.13 m on helper link 26, a point at the hips joint; '
              'the port puts it on the waist body, welded to the chest; totals agree):'] + sorted(set(mass_notes))
    # one markdown table per case (the first two: default sizes; then the others)
    md = lines + ['']
    for case in cases:
        md += ['', '### %s, mass %s, radius_scale %.2f, height_scale %.2f, limit_scale %.2f'
               % (case['gender'], case['mass_arg'], case['radius_scale'], case['height_scale'], case['limit_scale']), '',
               '| Body (upstream link) | Segment length port / upstream (m) | Radius port / upstream (m) | '
               'Capsule length port / upstream (m) | Mass port / upstream (kg) |', '| --- | --- | --- | --- | --- |']
        for x in rows:
            if (x['gender'], x['mass_arg'], x['radius_scale'], x['height_scale'], x['limit_scale']) != (
                    case['gender'], case['mass_arg'], case['radius_scale'], case['height_scale'], case['limit_scale']):
                continue
            rad = ('%.4f / %.4f' % (x['radius_port'], x['radius_up'])) if x['radius_port'] != '' else 'mesh (0.89)'
            ln = ('%.4f / %.4f' % (x['length_port'], x['length_up'])) if x['radius_port'] != '' and x['shape'] == 'capsule' else '-'
            md.append('| %s (%d) | %.4f / %.4f | %s | %s | %.3f / %.3f |' % (x['body'], x['link'], x['segment_port'],
                                                                         x['segment_up'], rad, ln, x['mass_port'],
                                                                         x['mass_up']))
    _csv(out, 'sizes.csv', rows)
    with open(os.path.join(out, 'sizes_table.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(lines))


# --------------------------------------------------------------------------- draws
def check_draws(out, ref):
    """``draw_human`` against upstream's recorded draws (the full record if ``ref`` has it, else the
    fork's compact copy, which drops the skin colour)."""
    full = os.path.join(ref, 'human_draws.jsonl')
    path = full if os.path.exists(full) else os.path.join(ref, 'human_draws_compact.jsonl')
    recs = [json.loads(l) for l in open(path)]
    bad = []
    worst = 0.0
    has_skin = all('skin_rgba' in r for r in recs)
    for r in recs:
        rs = np.random.RandomState(r['seed'])
        d = draw_human(rs, JOINT_GROUP_INDICES[r['set']], 'random', r['impairment_arg'])
        nxt = rs.uniform()
        diffs = [abs(d.limit_scale - r['limit_scale']), abs(d.strength - r['strength']), abs(nxt - r['next_uniform'])]
        diffs += list(np.abs(d.tremors - np.array(r['tremors'])))
        if has_skin:
            worst = max(worst, max(abs(a - b) for a, b in zip(d.skin_rgb(), r['skin_rgba'][:3])))
        same = d.gender == r['gender'] and d.impairment == r['impairment'] and max(diffs) == 0.0
        if not same:
            bad.append('%s %s seed %d: port %s %s, upstream %s %s, max diff %.3g'
                       % (r['set'], r['impairment_arg'], r['seed'], d.gender, d.impairment, r['gender'], r['impairment'],
                          max(diffs)))
    counts = {}
    for r in recs:
        counts[r['impairment']] = counts.get(r['impairment'], 0) + 1
    if not has_skin:
        skin = ('skin colour: not in %s. Upstream\'s full record has the same RGBA for every body (read back with '
                'getVisualShapeData, which returned a cached visual shape), so the skin value is checked only '
                'through the draw count: the next uniform() matches in every record' % os.path.basename(path))
    elif len({tuple(r['skin_rgba']) for r in recs}) == 1:
        skin = ('skin colour: not comparable. Upstream\'s record has the same RGBA for all %d bodies (%s, read back '
                'with getVisualShapeData, which returned a cached visual shape), so the skin value is checked only '
                'through the draw count: the next uniform() matches in every record. Largest RGB difference against '
                'that constant: %.2e' % (len(recs), recs[0]['skin_rgba'][:3], worst))
    else:
        skin = 'skin colour, largest RGB difference: %.2e' % worst
    lines = ['draw_human(np.random.RandomState(seed), ...) vs upstream Human.init + create_human, %d records from %s '
             '(seeds 0-99 x right arm, left arm, head x random, no_tremor)' % (len(recs), os.path.basename(path)),
             'identical gender, impairment, limit_scale, strength, tremors and next uniform(): %d of %d'
             % (len(recs) - len(bad), len(recs)),
             skin,
             'impairments drawn: %s' % counts] + bad[:20]
    _w(out, 'draws.txt', lines)


# --------------------------------------------------------------------------- settle
def _angle_between(qa, qb):
    """Rotation angle (deg) between two MuJoCo quaternions."""
    dot = abs(float(np.dot(qa / np.linalg.norm(qa), qb / np.linalg.norm(qb))))
    return float(np.degrees(2 * np.arccos(min(1.0, dot))))


def check_settle(out, ref):
    recs = [json.loads(l) for l in open(os.path.join(ref, 'bed_settle.jsonl'))]
    names = joint_names_by_index()
    settlers = {}
    rows = []
    per_joint = {n: [] for n in names.values()}
    for r in recs:
        s = settlers.setdefault(r['gender'], setups.BedSettler(r['gender']))
        t = time.time()
        res = s.settle(np.array(r['noise_arg']), r['limit_scale'])
        dt = time.time() - t
        up = r['settled']
        port_q = dict(zip(s.hinge_names, res.q))
        dq = {names[i]: port_q[names[i]] - up['q'][i] for i in names}
        for n, v in dq.items():
            per_joint[n].append(v)
        absd = np.abs(list(dq.values()))
        rows.append(dict(seed=r['seed'], gender=r['gender'], impairment=r['impairment'], limit_scale=r['limit_scale'],
                         chest_port_x=res.root_pos[0], chest_port_y=res.root_pos[1], chest_port_z=res.root_pos[2],
                         chest_up_x=up['base_pos'][0], chest_up_y=up['base_pos'][1], chest_up_z=up['base_pos'][2],
                         chest_dist=float(np.linalg.norm(res.root_pos - np.array(up['base_pos']))),
                         chest_angle_deg=_angle_between(res.root_quat, xyzw_to_wxyz(up['base_orn'])),
                         joints_median_abs_diff=float(np.median(absd)), joints_max_abs_diff=float(absd.max()),
                         joints_within_0p2=int((absd < 0.2).sum()), worst_joint=max(dq, key=lambda n: abs(dq[n])),
                         port_max_joint_speed_end=res.max_joint_speed, up_max_joint_speed_end=float(np.abs(up['qd']).max()),
                         port_chest_speed_end=res.root_speed, seconds=dt))
    _csv(out, 'bed_settle.csv', rows)
    pj = sorted(((n, float(np.max(np.abs(v))), float(np.median(np.abs(v)))) for n, v in per_joint.items()),
                key=lambda x: -x[1])
    lines = ['Bed settle (upstream BedBathingEnv.reset lines 118-131), port vs upstream, seeds 0-9 with upstream\'s '
             'joint noise replayed; port model: physical centres of mass (card #85), upstream: Bullet\'s (link frame)',
             'chest position difference: median %.4f m, max %.4f m; chest z port - upstream: %.4f to %.4f m'
             % (np.median([r['chest_dist'] for r in rows]), max(r['chest_dist'] for r in rows),
                min(r['chest_port_z'] - r['chest_up_z'] for r in rows), max(r['chest_port_z'] - r['chest_up_z'] for r in rows)),
             'chest orientation difference: median %.2f deg, max %.2f deg'
             % (np.median([r['chest_angle_deg'] for r in rows]), max(r['chest_angle_deg'] for r in rows)),
             'joint angles: per seed median |diff| %.3f-%.3f rad; joints within 0.2 rad: %d-%d of 41; largest %.3f rad'
             % (min(r['joints_median_abs_diff'] for r in rows), max(r['joints_median_abs_diff'] for r in rows),
                min(r['joints_within_0p2'] for r in rows), max(r['joints_within_0p2'] for r in rows),
                max(r['joints_max_abs_diff'] for r in rows)),
             'largest joint speed at the end of the settle: port %.2f-%.2f rad/s, upstream %.3f-%.3f rad/s'
             % (min(r['port_max_joint_speed_end'] for r in rows), max(r['port_max_joint_speed_end'] for r in rows),
                min(r['up_max_joint_speed_end'] for r in rows), max(r['up_max_joint_speed_end'] for r in rows)),
             'settle time per reset: %.3f-%.3f s' % (min(r['seconds'] for r in rows), max(r['seconds'] for r in rows)),
             '', 'per joint over the 10 seeds: max |diff|, median |diff| (rad)'] + [
             '  %-20s %.3f %.3f' % x for x in pj]
    _w(out, 'bed_settle.txt', lines)


# --------------------------------------------------------------------------- tremor
# upstream_tremor.py's head case starts in Feeding's arm and leg angles (ScratchItch's without the shoulder),
# with the head at 0 (Feeding's own reset also draws head angles; neither side does that here)
FEEDING_POSE = {k: v for k, v in SITTING_POSE.items() if k != 'j_right_shoulder_x'}

TREMOR_CASES = [
    # name, env kwargs, random actions
    ('seated_right_arm', dict(setup='seated', controllable_joints=group_joints('right_arm')), False),
    ('seated_left_arm', dict(setup='seated', controllable_joints=group_joints('left_arm')), False),
    ('seated_head', dict(setup='seated', controllable_joints=group_joints('head'), pose=FEEDING_POSE), False),
    ('lying_right_arm', dict(setup='lying', controllable_joints=group_joints('right_arm')), False),
    ('seated_right_arm_controllable', dict(setup='seated', controllable_joints=group_joints('right_arm'),
                                           controllable=True), True),
]


def upstream_paired_reset(env, seed):
    """Reset ``env`` with the human upstream draws for ``seed``. Upstream's ``set_seed(s)`` seeds a
    ``RandomState(s)``; ``build_assistive_env`` draws the floor friction (env.py:120) and then ``Human.init``
    draws the human. The port's ``reset(seed=s)`` seeds gymnasium's PCG64 generator, which gives other
    humans, so the draws are made here with upstream's generator and passed in."""
    rs = np.random.RandomState(seed)
    rs.uniform(0.025, 0.5)
    d = draw_human(rs, env.controllable_indices, env.gender_arg, env.impairment_arg)
    return env.reset(seed=seed, options=dict(human_draws=dict(gender=d.gender, impairment=d.impairment,
                                                              limit_scale=d.limit_scale, strength=d.strength,
                                                              tremors=d.tremors, skin_value=d.skin_value)))


def tremor_run(env, seed, steps, random_actions):
    """One tremor episode: force on the human at step ends and at every physics substep, joint speeds,
    clamps, the joints' tremble range. The human is upstream's for this seed (:func:`upstream_paired_reset`); actions RandomState(seed)."""
    obs, info = upstream_paired_reset(env, seed)
    act_rng = np.random.RandomState(seed)
    sim = env.sim
    m = sim.model
    clamps = [0]
    orig = sim.clamp_joints

    def counted():
        n = orig()
        clamps[0] += n
        return n
    sim.clamp_joints = counted
    q_hist, f_peak, qd_peak, nan, unstable = [], 0.0, 0.0, False, False
    f_reset, f_substep = info['total_force_on_human'], [0.0]

    def substep():   # the forces that acted during this physics substep
        f_substep[0] = max(f_substep[0], env.force_on_human())
    sim.on_substep = substep
    excursion = 0.0
    lo, hi = env.human.lower, env.human.upper
    try:
        for k in range(steps):
            a = act_rng.uniform(-1, 1, size=env.action_space.shape) if random_actions else np.zeros(env.action_space.shape)
            obs, r, term, trunc, info = env.step(a)
            q = env.human.joint_angles()
            q_hist.append(q)
            f_peak = max(f_peak, info['total_force_on_human'])
            qd_peak = max(qd_peak, float(np.abs(sim.data.qvel[env.human.dofadr]).max()))
            excursion = max(excursion, float(np.max(np.maximum(lo - q, q - hi))))
            if not (np.all(np.isfinite(sim.data.qpos)) and np.all(np.isfinite(sim.data.qvel))):
                nan = True
                break
    except SimulationUnstable:
        unstable = True
    finally:
        sim.clamp_joints = orig
        sim.on_substep = None
    q_hist = np.array(q_hist)
    tail = q_hist[-20:] if len(q_hist) >= 20 else q_hist
    tremble = tail.max(0) - tail.min(0)
    trem = np.abs(env.draws.tremors)
    return dict(seed=seed, gender=info['gender'], limit_scale=info['limit_scale'], steps=len(q_hist),
                reset_force=f_reset, peak_force=f_peak, peak_force_substep=f_substep[0], peak_joint_speed=qd_peak, nan=int(nan), unstable=int(unstable), clamps=clamps[0],
                excursion_past_limit=excursion, tremble_median_ratio=float(np.median(tremble / (2 * trem))),
                tremble_max=float(tremble.max()), tremor_max=float(trem.max()))


def check_tremor(out, ref, seeds=range(100), steps=200):
    rows = []
    lines = ['Tremor human, %d seeds x %d steps per case (impairment forced to tremor; seed s: the human upstream draws '
             'for s, see upstream_paired_reset); force on the human = sum of the normal forces of every contact with a '
             'human geom (furniture, floor, self). "step ends": read after each 0.1 s control step; "substeps": the '
             'forces of every 0.02 s physics substep. The seated head case starts in upstream_tremor.py\'s Feeding '
             'pose, the other seated cases in ScratchItch\'s' % (len(seeds), steps)]
    for name, kw, rand in TREMOR_CASES:
        env = HumanSceneEnv(human_impairment='tremor', **kw)
        t = time.time()
        case = []
        for s in seeds:
            r = tremor_run(env, s, steps, rand)
            r['case'] = name
            case.append(r)
        dt = time.time() - t
        env.close()
        rows += case
        pf = np.array([r['peak_force'] for r in case])
        sf = np.array([r['peak_force_substep'] for r in case])
        lines.append('%-30s peak force at substeps max %.2f N (median %.2f, 90th pct %.2f), seeds over 1000 N %d; at '
                     'step ends max %.2f N (median %.2f, 90th pct %.2f), seeds over 1000 N %d; at reset max %.2f N; '
                     'NaN %d; unstable %d; peak joint speed %.2f rad/s; clamps %d (seeds with any %d); largest step-end excursion '
                     'past a limit %.2e rad; tremble range / (2 x tremor) median over seeds %.2f; %.1f s'
                     % (name, sf.max(), np.median(sf), np.percentile(sf, 90), int((sf > 1000).sum()),
                        pf.max(), np.median(pf), np.percentile(pf, 90), int((pf > 1000).sum()),
                        max(r['reset_force'] for r in case), sum(r['nan'] for r in case), sum(r['unstable'] for r in case),
                        max(r['peak_joint_speed'] for r in case), sum(r['clamps'] for r in case),
                        sum(1 for r in case if r['clamps']), max(r['excursion_past_limit'] for r in case),
                        float(np.median([r['tremble_median_ratio'] for r in case])), dt))
    up_path = os.path.join(ref, 'tremor_upstream.csv')
    if os.path.exists(up_path):
        up = list(csv.DictReader(open(up_path)))
        lines.append('')
        lines.append('Upstream (fb799c3, Bullet; hub upstream_tremor.py, seated wheelchair scene, same seeds and humans, '
                     'random actions np.random.RandomState(seed).uniform(-1, 1)), read at step ends only, %s:'
                     % os.path.basename(up_path))
        for name in sorted({r['case'] for r in up}, key=[c[0] for c in TREMOR_CASES].index):
            rs = [r for r in up if r['case'] == name]
            pf = np.array([float(r['peak_force']) for r in rs])
            lines.append('%-30s peak force max %.2f N (median %.2f, 90th pct %.2f), seeds over 1000 N %d (%s); non-finite '
                         'steps %d; peak joint speed %.2f rad/s; tremble range / (2 x tremor) median over seeds %.3f'
                         % (name, pf.max(), np.median(pf), np.percentile(pf, 90), int((pf > 1000).sum()),
                            ', '.join('seed %s %.0f N' % (r['seed'], float(r['peak_force'])) for r in rs
                                      if float(r['peak_force']) > 1000) or '-',
                            sum(int(r['nonfinite_steps']) for r in rs), max(float(r['peak_joint_speed']) for r in rs),
                            float(np.median([float(r['tremble_median_ratio']) for r in rs]))))
        lines.append('Bullet position motor, gain 0.05 per 0.02 s substep, target sign flipped every 5 substeps: '
                     'tremble range / (2 x tremor) = (1 - 0.95^5) / (1 + 0.95^5) = %.3f' % ((1 - 0.95 ** 5) / (1 + 0.95 ** 5)))
    if os.path.exists(up_path):
        upk = {(r['case'], int(r['seed'])): r for r in up}
        pairs = [(r, upk[(r['case'], r['seed'])]) for r in rows if (r['case'], r['seed']) in upk]
        same = sum(1 for a, b in pairs if a['gender'] == b['gender'] and abs(a['tremor_max'] - float(b['tremor_max'])) < 1e-12)
        lines.append('Paired with upstream (same seed: same gender and tremors, same random actions): %d of %d seed '
                     'records agree' % (same, len(pairs)))
        lines.append('')
        lines.append('Peak force by case, maximum over seeds (N). Compare within a row only:')
        lines.append('%-30s %14s %14s %18s' % ('case', 'port substeps', 'port step ends', 'upstream step ends'))
        for name, _, _ in TREMOR_CASES:
            port = [r for r in rows if r['case'] == name]
            ups = [float(r['peak_force']) for r in up if r['case'] == name]
            lines.append('%-30s %14.2f %14.2f %18s' % (name, max(r['peak_force_substep'] for r in port),
                                                     max(r['peak_force'] for r in port),
                                                     '%.2f' % max(ups) if ups else 'no upstream case'))
    port_over = [r for r in rows if max(r['peak_force'], r['peak_force_substep']) > 1000]
    if port_over:
        lines.append('Port seeds over 1000 N: %s' % ', '.join(
            '%s seed %d %.0f N (substeps) / %.0f N (step ends)'
            % (r['case'], r['seed'], r['peak_force_substep'], r['peak_force']) for r in port_over))
    _csv(out, 'tremor.csv', [{k: r[k] for k in ['case'] + [k for k in r if k != 'case']} for r in rows])
    _w(out, 'tremor_summary.txt', lines)


def _pinch_run(seed, variant, steps=200):
    env = HumanSceneEnv(setup='seated', controllable_joints=group_joints('right_arm'), controllable=True,
                        human_impairment='tremor')
    upstream_paired_reset(env, seed)
    if variant == 'elliptic cone':
        env.sim.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    elif variant == 'no realistic arm limits':
        env.human.detach()
    rng = np.random.RandomState(seed)
    m, d = env.sim.model, env.sim.data
    human = set(env.human_geoms)
    peak, peak_no_reset, worst = 0.0, 0.0, None
    f6 = np.zeros(6)
    for k in range(steps):
        r0 = env.human.realistic_limit_resets
        _, _, _, _, info = env.step(rng.uniform(-1, 1, size=env.action_space.shape))
        f = info['total_force_on_human']
        if env.human.realistic_limit_resets == r0:
            peak_no_reset = max(peak_no_reset, f)
        if f > peak:
            peak = f
            pairs = []
            for i in range(d.ncon):
                c = d.contact[i]
                if c.geom1 in human or c.geom2 in human:
                    mujoco.mj_contactForce(m, d, i, f6)
                    pairs.append((f6[0], m.geom(c.geom1).name, m.geom(c.geom2).name, -c.dist))
            pairs.sort(reverse=True)
            worst = dict(step=k, resets_in_step=env.human.realistic_limit_resets - r0,
                         contacts='; '.join('%s | %s %.0f N at %.1f mm' % (a, b, fn, 1000 * pen)
                                            for fn, a, b, pen in pairs[:3]))
    out = dict(variant=variant, seed=seed, peak_force=peak, peak_force_steps_without_reset=peak_no_reset,
               realistic_limit_resets=env.human.realistic_limit_resets, peak_step=worst['step'] if worst else -1,
               resets_in_peak_step=worst['resets_in_step'] if worst else 0,
               peak_contacts=worst['contacts'] if worst else '')
    env.close()
    return out


def check_pinch(out, seeds=range(100)):
    """The controllable tremor arm with random actions (tremor case 5): what makes its rare large forces."""
    rows = []
    lines = ['Controllable tremor right arm, seated, random actions RandomState(seed).uniform(-1, 1), %d seeds x 200 steps; '
             'force on the human at step ends. Variants change one thing for diagnosis only (not used by the port).'
             % len(seeds)]
    for variant in ('port', 'elliptic cone', 'no realistic arm limits'):
        case = [_pinch_run(s, variant) for s in seeds]
        rows += case
        p = np.array([r['peak_force'] for r in case])
        pn = np.array([r['peak_force_steps_without_reset'] for r in case])
        lines.append('%-24s peak force max %.1f N, median %.1f, 90th pct %.1f, seeds over 1000 N %d; over steps without a '
                     'realistic-limit reset: max %.1f N, seeds over 1000 N %d'
                     % (variant, p.max(), np.median(p), np.percentile(p, 90), int((p > 1000).sum()), pn.max(),
                        int((pn > 1000).sum())))
        for r in case:
            if r['peak_force'] > 1000:
                lines.append('    seed %d: %.0f N at step %d (%d resets in that step): %s'
                             % (r['seed'], r['peak_force'], r['peak_step'], r['resets_in_peak_step'], r['peak_contacts']))
    _csv(out, 'pinch.csv', rows)
    _w(out, 'pinch.txt', lines)


def check_damping(out, seeds=range(20)):
    """Tremble amplitude against the servo damping factor (card #85 difference 2, the servo emulation). The
    factor exists only in card #85's rule, so this runs ``servo_rule='independent'`` (card #102)."""
    lines = ['Tremor human, seated, zero actions, seeds %d-%d x 200 steps: tremble range over the last 20 steps / '
             '(2 x tremor), median over joints then seeds, for AssistiveMujocoEnv.SERVO_DAMPING (kv = factor x I_j / dt, '
             'kp = rate x kv; the port uses 1). Diagnostic only.' % (seeds[0], seeds[-1])]
    for factor in (1.0, 4.0, 20.0):
        for name, joints in (('seated_right_arm', 'right_arm'), ('seated_head', 'head')):
            env = HumanSceneEnv(setup='seated', controllable_joints=group_joints(joints), human_impairment='tremor',
                                servo_rule='independent')
            env.SERVO_DAMPING = factor
            ratios, peaks = [], []
            for seed in seeds:
                upstream_paired_reset(env, seed)
                q, pk = [], 0.0
                for _ in range(200):
                    _, _, _, _, info = env.step(np.zeros(0))
                    q.append(env.human.joint_angles())
                    pk = max(pk, info['total_force_on_human'])
                q = np.array(q[-20:])
                ratios.append(float(np.median((q.max(0) - q.min(0)) / (2 * np.abs(env.draws.tremors)))))
                peaks.append(pk)
            env.close()
            lines.append('SERVO_DAMPING %4.1f  %-18s tremble ratio median %.3f, peak force max %.1f N'
                         % (factor, name, float(np.median(ratios)), max(peaks)))
    lines.append('Bullet position motor theory (gain 0.05 per substep, sign flipped every 5 substeps): %.3f'
                 % ((1 - 0.95 ** 5) / (1 + 0.95 ** 5)))
    _w(out, 'damping.txt', lines)


# --------------------------------------------------------------------------- setups
def stability_run(env, seed, steps=50):
    """5 s of zero actions: motion of any human body and live-joint drift (the largest at any physics
    substep, and at the last one), forces, NaN. Card #69 review 2: the first version read the motion and
    the drift only after the last step."""
    env.reset(seed=seed)
    sim = env.sim
    m, d = sim.model, sim.data
    bodies = env.human_bodies
    welded = [b for b in bodies if m.body_jntnum[b] == 0 and all(m.body_jntnum[a] == 0 for a in _ancestors(m, b))]
    x0 = d.xpos[bodies].copy()
    q0 = env.human.joint_angles() if env.live else np.zeros(0)
    f_reset, f_end, substeps, nan = env.total_force_on_human, 0.0, [], False
    largest = dict(body=0.0, drift=0.0)

    def on_substep():
        substeps.append(env.force_on_human())     # the forces of every physics substep
        mujoco.mj_kinematics(m, d)                # xpos of this substep's state (mj_step leaves the previous one)
        largest['body'] = max(largest['body'], float(np.linalg.norm(d.xpos[bodies] - x0, axis=1).max()))
        if env.live:
            largest['drift'] = max(largest['drift'], float(np.abs(env.human.joint_angles() - q0).max()))
    sim.on_substep = on_substep
    for _ in range(steps):
        env.step(np.zeros(env.action_space.shape))
        f_end = max(f_end, env.total_force_on_human)
        if not np.all(np.isfinite(d.qpos)):
            nan = True
            break
    sim.on_substep = None
    disp = np.linalg.norm(d.xpos[bodies] - x0, axis=1)
    welded_disp = max([float(np.linalg.norm(d.xpos[b] - x0[bodies.index(b)])) for b in welded] or [0.0])
    drift = float(np.abs(env.human.joint_angles() - q0).max()) if env.live else 0.0
    return dict(max_body_motion=largest['body'], final_body_motion=float(disp.max()), welded_motion=welded_disp,
                live_joint_drift=largest['drift'], final_live_joint_drift=drift,
                reset_force=f_reset, peak_force_substep=max([0.0] + substeps), peak_force_step_ends=f_end,
                nan=int(nan), live=len(env.live), qd_end=float(np.abs(d.qvel).max()) if m.nv else 0.0)


def _ancestors(m, b):
    out = []
    while b != 0:
        b = m.body_parentid[b]
        out.append(b)
    return out[:-1]


def passive_run(setup, gender, seconds=5.0, settled=None):
    """The passive human (every joint free, gravcomp 0) under -9.81 for ``seconds``: comes to rest?"""
    model = setups.build_passive_scene(setup, gender)
    sim = Simulator(model, 0.02, (0.0, 0.0, -9.81), 5)
    sim.reset()
    m, d = model, sim.data
    hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    names = [m.joint(j).name.split('/', 1)[1] for j in hinges]
    if setup == 'seated':
        poser_pose = setups.default_pose('seated')   # the welded waist and legs were frozen at it already
        q = np.array([poser_pose.get(n, 0.0) for n in names])
        d.qpos[m.jnt_qposadr[hinges]] = np.clip(q, m.jnt_range[hinges, 0], m.jnt_range[hinges, 1])
    else:
        by = dict(zip(settled[0], settled[1].q))
        d.qpos[m.jnt_qposadr[hinges]] = [by[n] for n in names]
        free = m.jnt_qposadr[model.joint('human/base').id]
        d.qpos[free:free + 3] = settled[1].root_pos
        d.qpos[free + 3:free + 7] = settled[1].root_quat
    mujoco.mj_forward(m, d)
    chest = model.body('human/chest').id
    human_bodies = [b for b in range(m.nbody) if m.body(b).name.startswith('human/')]
    human_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in human_bodies}
    furniture = {g for g in range(m.ngeom) if m.geom(g).name.startswith('furniture/')}
    weight = float(sum(m.body_mass[human_bodies])) * 9.81
    c0 = d.xpos[chest].copy()
    nan = False
    speeds = []
    support, pen = 0.0, 0.0
    steps = int(round(seconds / sim.control_dt))
    f = np.zeros(6)
    for k in range(steps):
        sim.step()
        if not np.all(np.isfinite(d.qpos)):
            nan = True
            break
        speeds.append(float(np.abs(d.qvel).max()))
    for i in range(d.ncon):
        c = d.contact[i]
        if c.efc_address < 0:
            continue
        a, b = c.geom1 in human_geoms, c.geom2 in human_geoms
        if a != b and (c.geom1 in furniture or c.geom2 in furniture):
            mujoco.mj_contactForce(m, d, i, f)
            # normal and friction force in the world frame; mj_contactForce gives the force on geom2
            world = c.frame.reshape(3, 3).T @ f[:3]
            support += world[2] if b else -world[2]
            pen = max(pen, -c.dist)
    return dict(setup=setup, gender=gender, nan=int(nan), max_speed_last_second=max(speeds[-10:]) if speeds else np.nan,
                max_speed_first_second=max(speeds[:10]) if speeds else np.nan,
                chest_motion=float(np.linalg.norm(d.xpos[chest] - c0)), vertical_support_over_weight=support / weight,
                max_penetration=pen)


def check_setups(out, seeds=range(4)):
    rows = []
    lines = ['Set-ups, 5 s (50 control steps of 0.1 s) with zero actions, world gravity -9.81 (human: gravcomp for '
             'upstream\'s human gravity 0 seated/standing, -1 lying), seeds %s. Force on the human: at the reset state, at '
             'every 0.02 s physics substep, and at the 0.1 s step ends after reset. Body motion and live-joint drift: the '
             'largest at any physics substep, with the value at the last step in brackets (card #69 review 2)' % list(seeds)]
    cases = [('seated', 'right_arm', None), ('seated', 'right_arm', 1.0), ('seated', 'head', None),
             ('lying', 'right_arm', None), ('standing', 'right_arm', None)]
    for setup, group, reactive in cases:
        for gender in ('male', 'female'):
            for imp in ('none', 'limits', 'weakness', 'tremor'):
                env = HumanSceneEnv(setup=setup, controllable_joints=group_joints(group), gender=gender,
                                    human_impairment=imp, reactive_force=reactive, reactive_gain=0.01)
                for s in seeds:
                    r = stability_run(env, s)
                    r.update(setup=setup, group=group, reactive=reactive, gender=gender, impairment=imp, seed=s)
                    rows.append(r)
                env.close()
    keys = ['setup', 'group', 'reactive', 'gender', 'impairment', 'seed', 'live', 'max_body_motion', 'final_body_motion',
            'welded_motion', 'live_joint_drift', 'final_live_joint_drift', 'reset_force', 'peak_force_substep',
            'peak_force_step_ends', 'qd_end', 'nan']
    _csv(out, 'setups.csv', [{k: r[k] for k in keys} for r in rows])
    for setup, group, reactive in cases:
        sel = [r for r in rows if (r['setup'], r['group'], r['reactive']) == (setup, group, reactive)]
        for imp in ('none', 'limits', 'weakness', 'tremor'):
            s2 = [r for r in sel if r['impairment'] == imp]
            lines.append('%-8s %-9s reactive %-4s %-8s live %2d: welded bodies moved <= %.1e m, any body <= %.4f m '
                         '(final %.4f), live joints drift <= %.4f rad (final %.4f), peak force at reset %.2f / substeps '
                         '%.2f / step ends %.2f N, NaN %d'
                         % (setup, group, reactive, imp, s2[0]['live'], max(r['welded_motion'] for r in s2),
                            max(r['max_body_motion'] for r in s2), max(r['final_body_motion'] for r in s2),
                            max(r['live_joint_drift'] for r in s2), max(r['final_live_joint_drift'] for r in s2),
                            max(r['reset_force'] for r in s2), max(r['peak_force_substep'] for r in s2),
                            max(r['peak_force_step_ends'] for r in s2), sum(r['nan'] for r in s2)))
    lines += ['', 'Passive human under real gravity (no gravcomp, joints free and unactuated; beyond upstream), 5 s. '
              'Lying: every joint and the chest free on the bed, from the settled pose (settle noise of '
              'RandomState(noise seed), seeds 0-4). Seated: chest fixed, arms, neck and head free, waist and legs '
              'welded. Support = signed vertical component of the furniture\'s contact force (normal and friction) on the '
              'human at the last step (lying and at rest: equals the weight)']
    prow = []
    for gender in ('male', 'female'):
        r = passive_run('seated', gender)
        r['noise_seed'] = -1
        prow.append(r)
        st = setups.BedSettler(gender)
        for noise_seed in range(5):
            res = st.settle(setups.draw_settle_noise(np.random.RandomState(noise_seed)))
            r = passive_run('lying', gender, settled=(st.hinge_names, res))
            r['noise_seed'] = noise_seed
            prow.append(r)
        st.close()
    for r in prow:
        lines.append('%-7s %-6s noise seed %2d: NaN %d; largest joint/body speed in the first s %.2f, in the last s %.3f; '
                     'chest moved %.4f m; furniture signed vertical force / weight %.3f; deepest furniture contact %.4f m'
                     % (r['setup'], r['gender'], r['noise_seed'], r['nan'], r['max_speed_first_second'],
                        r['max_speed_last_second'], r['chest_motion'], r['vertical_support_over_weight'],
                        r['max_penetration']))
    _csv(out, 'setups_passive.csv', prow)
    _w(out, 'setups_summary.txt', lines)


# --------------------------------------------------------------------------- arm limits
def check_limits(out, n=4000):
    rng = np.random.default_rng(0)
    lim = np.deg2rad([[5, 198], [-188, 61], [-90, 90], [-128, 0]])
    q = rng.uniform(lim[:, 0], lim[:, 1], size=(n, 4))
    X = np.concatenate([arm_pose_features(*r, right=True) for r in q])
    valid = arm_limits_model().predict(X)[:, 0] > 0.5
    lines = ['Realistic arm limits (fork legacy/assistive_gym/envs/arm_limits_model.py, NumPy, on realistic_arm_limits_model.h5)',
             'right arm, %d poses uniform in the joint limits (shoulder x, y, z, elbow): valid %.3f' % (n, valid.mean())]
    # a controllable seated right arm pushed with a constant action into the invalid region
    for gender in ('male', 'female'):
        env = HumanSceneEnv(setup='seated', controllable=True, gender=gender, human_impairment='none')
        env.reset(seed=0)
        a = np.zeros(10)
        a[3], a[4], a[6] = -1.0, +1.0, -1.0   # shoulder x down, shoulder y forward, elbow bend
        invalid_steps = 0
        from assistive_mujoco.envs.agents.human import arm_pose_valid
        for k in range(100):
            env.step(a)
            q = env.sim.data.qpos[env.human.arm_qadr]
            invalid_steps += int(not arm_pose_valid(*q, right=True))
        resets = env.human.realistic_limit_resets
        q = env.sim.data.qpos[env.human.arm_qadr]
        lines.append('%s: constant action into an invalid pose for 100 steps: %d resets to the last valid pose, '
                     'step ends with an invalid pose %d of 100, final (shoulder x, y, z, elbow) %s rad'
                     % (gender, resets, invalid_steps, np.round(q, 3).tolist()))
        env.close()
        env = HumanSceneEnv(setup='seated', controllable=False, gender=gender, human_impairment='tremor')
        env.reset(seed=0)
        for k in range(20):
            env.step(np.zeros(0))
        lines.append('%s, non-controllable tremor human: realistic-limit hook installed %s (upstream: controllable only)'
                     % (gender, env.human._hook is not None))
        env.close()
    _w(out, 'arm_limits.txt', lines)


# --------------------------------------------------------------------------- control
def check_control(out):
    lines = []
    for control in ('position', 'torque'):
        env = HumanTestingEnv(control=control)
        obs, info = env.reset(seed=0)
        lines.append('HumanTesting %s: action space %s, observation space %s, gender %s, live joints %d'
                     % (control, env.action_space, env.observation_space, info['gender'], len(info['live_joints'])))
        j = env.human.controllable_joints.index('j_right_elbow')
        q0 = env.human.joint_angles()[j]
        a = np.zeros(20)
        a[j] = -1.0
        traj = []
        for k in range(10):
            env.step(a)
            traj.append(env.human.joint_angles()[j] - q0)
        others = np.delete(env.human.joint_angles() - env.human.target_joint_angles, j) if control == 'position' else None
        lines.append('  right elbow, action -1 for 10 steps: angle change per step %s rad; force limit %.2f N m'
                     % (np.round(np.diff([0.0] + traj), 4).tolist(), env.human.force_limit[j]))
        env.close()
    lines.append('position control: upstream take_step adds 0.05 x action to the measured angle 5 times per step '
                 '(target = angle + 0.25 x action) and the position motor (gain 0.05, force 1 N m) moves there')
    _w(out, 'control.txt', lines)


# --------------------------------------------------------------------------- speed
def check_speed(out):
    lines = []
    for name, ctor in [('HumanTesting (20 live joints, random actions)', lambda: HumanTestingEnv()),
                       ('seated tremor, right arm', lambda: HumanSceneEnv(setup='seated', human_impairment='tremor')),
                       ('lying tremor, right arm', lambda: HumanSceneEnv(setup='lying', human_impairment='tremor'))]:
        env = ctor()
        env.reset(seed=0)
        t = time.time()
        resets = 0
        for k in range(1000):
            if k % 200 == 0:
                tr = time.time()
                env.reset(seed=k)
                resets += time.time() - tr
            env.step(env.action_space.sample())
        dt = time.time() - t
        lines.append('%-45s %.0f steps/s incl. 5 resets; mean reset %.3f s' % (name, 1000 / dt, resets / 5))
        env.close()
    _w(out, 'speed.txt', lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default=','.join(CHECKS))
    ap.add_argument('--reference', default=REFERENCE)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in args.only.split(','):
        t = time.time()
        if name in ('table', 'draws', 'settle', 'tremor'):
            globals()['check_' + name](args.out, args.reference)
        else:
            globals()['check_' + name](args.out)
        print('[%s done in %.1f s]' % (name, time.time() - t))


if __name__ == '__main__':
    main()
