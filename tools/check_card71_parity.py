"""Card #71: the port beside upstream Assistive Gym ``fb799c3`` on its recorded states.

    python tools/check_card71_parity.py [resets] [armfall] [wiping] [tremor] [episode] [tools] [starts] [motion] [hover] [stroke] [points]

Reference: ``tests/mujoco/reference/upstream_fb799c3/card71/``. All parts by default.

* ``resets``: each env put in upstream's reset state (draws, the person's pose, robot base and joints):
  the largest differences over seeds 0-2 in the observation's parts, the wiping points (BedBathing)
  and the nightstand. Lengths in m, quaternions and joints (rad) unitless, forces in N.
* ``armfall``: ArmManipulation's second settle (the right arm falls, 2 s) from upstream's pose after
  the first one, and after the port's own two settles with the same draws; link positions beside
  upstream's (mm) and the arm's success measure at reset, seeds 0-9.
* ``wiping``: upstream's 32 scripted placements of the wiper (its face 3 mm into one point after
  another), each from the points upstream still had: how many the port wipes with the deepest contact
  of each pair (what the task does) and with every contact.
* ``tremor``: a trembling arm on the bed, 100 zero actions (``make_tremor.py`` in the hub): each
  joint's swing over the last 20 steps as a share of its +-tremor target range, median over joints,
  then over seeds 0-19; from upstream's settled pose, after the port's own settle, and from upstream's
  pose with the bed's contacts changed (rolling friction added; spinning friction taken away).
* ``episode``: ArmManipulation's arm over upstream's recorded random-action steps, which never touch the
  person: how far the elbow or wrist moved, upstream and port (mm), the port also with sliding
  friction alone on the bed.
* ``tools``: the tool's position at upstream's recorded robot states, welded (port) against upstream's
  constraint (mm).
* ``starts``: upstream's start poses (seeds 0-9) put into the port: how many the port's own tests would
  reject (the arm or tool within 5 cm of the person, in the person, in the bed or in itself).
* ``motion``: upstream's recorded random actions applied from upstream's reset states: the largest
  difference of a robot joint angle (rad) after the first step and over all ten.
* ``hover``, ``stroke``, ``points``: upstream's contact recordings (``make_contacts.py`` in the hub)
  replayed with the tool at the recorded poses: points the wiper would clear at heights above and into
  the arm, points cleared by a stroke along the arm, and the scooper's pressure-point count.
"""
import gzip
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import gymnasium as gym                      # noqa: E402
import mujoco                                # noqa: E402
import assistive_mujoco                      # noqa: E402,F401
from assistive_mujoco.core.transforms import invert_transform, multiply_transforms, xyzw_to_wxyz  # noqa: E402
from assistive_mujoco.core import contact    # noqa: E402
from assistive_mujoco.envs.agents.furniture import Nightstand  # noqa: E402
from assistive_mujoco.envs.agents.human import joint_names_by_index  # noqa: E402
from assistive_mujoco.envs.bed_bathing import WIPE_RADIUS  # noqa: E402

REFERENCE = os.path.join(REPO, 'tests', 'mujoco', 'reference', 'upstream_fb799c3', 'card71')
LINKS = ('right_shoulder', 'right_elbow', 'right_wrist', 'stomach', 'waist')
ARM_LENGTHS = {'male': (0.279, 0.257), 'female': (0.264, 0.234)}
ENVS = {}


def read(name):
    with gzip.open(os.path.join(REFERENCE, name), 'rt') as f:
        return [json.loads(line) for line in f]


def make(task, robot):
    key = task + robot
    if key not in ENVS:
        ENVS[key] = gym.make('assistive_mujoco/%s-v0' % key)
    return ENVS[key]


def pose(state):
    names = joint_names_by_index()
    return dict(root_pos=state['chest_pos'], root_quat=xyzw_to_wxyz(state['chest_quat']),
                q={name: state['q'][i] for i, name in names.items()})


def human_draws(r):
    return {k: r[k] for k in ('gender', 'impairment', 'limit_scale', 'strength', 'tremors')}


def replay(r):
    """The env in upstream's reset state ``r``."""
    env = make(r['task'], r['robot'])
    u = env.unwrapped
    draws = human_draws(r)
    draws.update(settled=pose(r['human']), arm_settle=False)
    env.reset(seed=r['seed'], options={'human_draws': draws})
    u.human.lie(draws['settled'], r['limit_scale'], u.impairment, u.human.tremors)
    state = r['robot_state']
    u.robot.set_base_pos_orient(np.array(state['base_pos']), xyzw_to_wxyz(state['base_quat']))
    u.sim.data.qpos[u.robot.qadr] = state['q'][-len(u.robot.joint_ids):]
    u.hold_initial_pose()
    u.sim.forward()
    return u


def observation_differences(u, r):
    obs, ref = u._get_obs(), np.array(r['obs'])
    diff = np.abs(obs - ref)

    def quat(a, b):          # a quaternion and its negative are the same turn
        return min(diff[a:b].max(), np.abs(obs[a:b] + ref[a:b]).max())

    if r['task'] == 'BedBathing':
        n = len(u.robot.obs_joints)
        out = dict(tool_pos=diff[:3].max(), tool_quat=quat(3, 7), joints=diff[7:7 + n].max(),
                   arm=diff[7 + n:-1].max(), force=diff[-1])
        points = np.array(r['targets']['upperarm'] + r['targets']['forearm'])
        assert len(points) == len(u.target_site_ids), (len(points), len(u.target_site_ids))
        out['wiping_points'] = np.linalg.norm(u.target_positions() - points, axis=1).max()
    else:
        out = dict(right_pos=diff[:3].max(), right_quat=quat(3, 7), left_pos=diff[7:10].max(),
                   left_quat=quat(10, 14), joints=diff[14:28].max(), links=diff[28:43].max(), force=diff[43:].max())
    if 'nightstand_pos' in r:
        u.place_nightstand()          # the port's rule applied to upstream's base
        out['nightstand'] = np.abs(u.sim.model.body_pos[u.nightstand_id] - r['nightstand_pos']).max()
    return out


def resets():
    print('## resets: largest difference from upstream, seeds 0-2')
    found = {}
    for r in read('resets.jsonl.gz'):
        if r['seed'] > 2 or (r['task'] == 'ArmManipulation' and r['robot'] == 'Stretch'):
            continue
        found.setdefault((r['task'], r['robot']), []).append(observation_differences(replay(r), r))
    for (task, robot), rows in found.items():
        print('%-24s' % (task + robot), ' '.join('%s=%.2g' % (k, max(x[k] for x in rows)) for k in rows[0]))


def armfall():
    print("## armfall: ArmManipulationJaco after the second settle, mm from upstream's links")
    records = [r for r in read('resets.jsonl.gz') if r['task'] == 'ArmManipulation' and r['robot'] == 'Jaco']
    env = make('ArmManipulation', 'Jaco')
    for tag in ("from upstream's pose after the first settle", 'both settles in the port, same draws'):
        print(tag)
        errors = {link: [] for link in LINKS}
        for r in records:
            draws = human_draws(r)
            if tag.startswith('from'):
                draws['settled'] = pose(r['after_settle'])
            else:
                draws['settle_noise'] = np.array(next(
                    d['result'] for d in r['draws'] if d['fn'] == 'uniform' and np.shape(d['result']) == (41,)))
            env.reset(seed=r['seed'], options={'human_draws': draws})
            u = env.unwrapped
            for link in LINKS:
                errors[link].append(1000 * np.linalg.norm(u.link_position(link) - r['links'][link]['pos']))
            up = {link: np.array(r['links'][link]['pos']) for link in LINKS}
            theirs = -(np.linalg.norm(up['right_elbow'] - up['stomach']) + np.linalg.norm(up['right_wrist'] - up['waist']))
            print('  seed %d %-8s %s | arm distance port %.3f upstream %.3f'
                  % (r['seed'], r['impairment'], ' '.join('%s %.0f' % (k, errors[k][-1]) for k in LINKS),
                     u.arm_distance(), theirs))
        print('  median / max: ' + ', '.join('%s %.1f / %.1f' % (k, np.median(v), max(v)) for k, v in errors.items()))


def place_tool(u, pos, quat, site=None):
    """Move the welded tool's ``site`` (its base) to a world pose by moving the robot's base."""
    if site is None:
        site = mujoco.mj_name2id(u.sim.model, mujoco.mjtObj.mjOBJ_SITE, 'tool/tool_base')
    tool = u.sim.site_pose(site)
    in_base = multiply_transforms(*invert_transform(*u.robot.base_pose()), *tool)
    u.robot.set_base_pos_orient(*multiply_transforms(pos, quat, *invert_transform(*in_base)))
    u.sim.forward()


def wipe_at(u, link, point, depth=0.003):
    """The wiper's face ``depth`` m into the arm's capsule at ``point``, flat on the surface."""
    pos, quat = u.sim.body_pose(u.link_ids[link])
    local = multiply_transforms(*invert_transform(pos, quat), point, [1, 0, 0, 0])[0]
    length = ARM_LENGTHS[u.gender][link == 'right_elbow']
    normal = local - [0.0, 0.0, np.clip(local[2], -length, 0.0)]
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, quat)
    normal = rot.reshape(3, 3) @ (normal / np.linalg.norm(normal))
    axis = np.cross([0.0, 0.0, 1.0], normal)
    turn = np.array([1.0 + normal[2], axis[0], axis[1], axis[2]])
    place_tool(u, point + normal * (0.0415 - depth), turn / np.linalg.norm(turn))


def bed_condim(u, condim):
    """Contact dimension of the bed's collision geoms: 3 sliding, 4 + spinning, 6 + rolling friction."""
    m = u.sim.model
    for g in range(m.ngeom):
        if m.geom(g).name.startswith('furniture/bed_collision'):
            m.geom_condim[g] = condim


def wiping():
    print("## wiping: upstream's 32 scripted placements, points wiped")
    start = {r['seed']: r for r in read('resets.jsonl.gz') if r['task'] == 'BedBathing' and r['robot'] == 'Jaco'}
    u, seed, totals, per_pair = None, None, np.zeros(3, dtype=int), []
    records = read('wipe.jsonl.gz')
    for w in records:
        if w['seed'] != seed:
            seed = w['seed']
            u = replay(start[seed])
        wipe_at(u, 'right_shoulder' if w['part'] == 'upperarm' else 'right_elbow', np.array(w['point']))
        points = u.target_positions()
        before = np.array(w['before']['upperarm'] + w['before']['forearm'])
        remaining = np.array([np.linalg.norm(before - p, axis=1).min() < 1e-4 for p in points])
        assert remaining.sum() == len(before), (remaining.sum(), len(before))
        every, pairs = remaining.copy(), {}
        for tool_geom, human_geom, point, _, _ in u.sim.contact_points(u.tool_geoms, u.human_geoms):
            if tool_geom in u.cloth_geoms and human_geom not in u.chest_geoms:
                pairs[(tool_geom, human_geom)] = pairs.get((tool_geom, human_geom), 0) + 1
                every &= np.linalg.norm(points - point, axis=1) >= WIPE_RADIUS
        per_pair += pairs.values()
        u.target_remaining = remaining.copy()
        deepest = u.get_total_force()[3]
        totals += (w['new_contact_points'], deepest, remaining.sum() - every.sum())
    print('placements %d | upstream %d | port, deepest contact of each pair %d | port, every contact %d'
          % ((len(records),) + tuple(totals)))
    print('contact points per (cloth, person) pair, count of pairs with 1, 2, ...: %s'
          % np.bincount(per_pair)[1:].tolist())


def tremor():
    print('## tremor: swing of a trembling arm on the bed, share of its target range (median joint)')
    env = make('BedBathing', 'Jaco')
    records = read('tremor.jsonl.gz')
    for tag, condim in (("from upstream's settled pose", 4), ("after the port's own settle", 4),
                        ('from it, rolling friction added', 6), ('from it, sliding friction alone', 3)):
        port, upstream = [], []
        for r in records:
            draws = human_draws(r)
            if tag.startswith('from'):
                draws['settled'] = pose(r['after_settle'])
            env.reset(seed=r['seed'], options={'human_draws': draws})
            u = env.unwrapped
            bed_condim(u, condim)            # BedBathing sets the friction once, when the model is built
            angles = []
            for _ in range(100):
                env.step(np.zeros(env.action_space.shape, dtype=np.float32))
                angles.append(u.sim.data.qpos[u.human.qadr].copy())
            width = 2 * np.abs(r['tremors'])
            port.append(np.median(np.ptp(angles[-20:], axis=0) / width))
            upstream.append(np.median(np.ptp(r['angles'], axis=0) / width))
        print('%-32s port median %.3f (min %.3f) | upstream %.3f (min %.3f) | %d seeds'
              % (tag, np.median(port), min(port), np.median(upstream), min(upstream), len(records)))
        bed_condim(env.unwrapped, 4)


def episode():
    print("## episode: ArmManipulation's elbow or wrist over upstream's recorded steps, mm moved")
    steps = read('steps.jsonl.gz')
    for r in read('resets.jsonl.gz'):
        records = [x for x in steps if x['task'] == r['task'] and x['robot'] == r['robot'] and x['seed'] == r['seed']]
        if r['task'] != 'ArmManipulation' or not records or r['robot'] == 'Stretch':
            continue
        moved = []
        for condim in (4, 3):
            u = replay(r)
            bed_condim(u, condim)
            u._get_obs()
            start = {link: u.link_position(link).copy() for link in ('right_elbow', 'right_wrist')}
            for x in records:
                u.step(np.array(x['action'], np.float32))
            moved.append(max(np.linalg.norm(u.link_position(k) - start[k]) for k in start))
        theirs = max(np.linalg.norm(np.array(records[-1]['links'][k]['pos']) - r['links'][k]['pos']) for k in start)
        print('%-24s seed %d steps %d | upstream %.0f | port %.0f | port, sliding alone %.0f'
              % (r['task'] + r['robot'], r['seed'], len(records), 1000 * theirs, 1000 * moved[0], 1000 * moved[1]))


def tools():
    print("## tools: welded tool against upstream's constrained one at upstream's recorded robot states, mm")
    steps = read('steps.jsonl.gz')
    for task in ('BedBathing', 'ArmManipulation'):
        gaps = []
        for r in read('resets.jsonl.gz'):
            records = [x for x in steps if (x['task'], x['robot'], x['seed']) == (r['task'], r['robot'], r['seed'])]
            if r['task'] != task or not records or (task == 'ArmManipulation' and r['robot'] == 'Stretch'):
                continue
            u = replay(r)
            held = [(u.tool, 'cloth_pos')] if task == 'BedBathing' else [(u.tool, 'right_pos'), (u.tool_left, 'left_pos')]
            for x in records:
                state = x['robot_state']
                u.robot.set_base_pos_orient(np.array(state['base_pos']), xyzw_to_wxyz(state['base_quat']))
                u.sim.data.qpos[u.robot.qadr] = state['q'][-len(u.robot.joint_ids):]
                u.sim.forward()
                gaps += [1000 * np.linalg.norm(u.sim.site_pose(t.tip_site)[0] - x['tool'][k]) for t, k in held]
        print('%-18s tool positions %d | median %.2f | max %.2f' % (task, len(gaps), np.median(gaps), max(gaps)))


def bed_bathing_at(seed):
    """BedBathingJaco in upstream's reset state of ``seed`` (the recordings start from it)."""
    return replay(next(r for r in read('resets.jsonl.gz')
                       if (r['task'], r['robot'], r['seed']) == ('BedBathing', 'Jaco', seed)))


def hover():
    print("## hover: points the wiper would clear, placed at a height above (negative: into) wiping points")
    rows, u, seed = read('hover.jsonl.gz'), None, None
    found = {}
    for row in rows:
        if row['seed'] != seed:
            seed = row['seed']
            u = bed_bathing_at(seed)
        place_tool(u, np.array(row['cloth_pos']), xyzw_to_wxyz(row['cloth_quat']), u.tool.tip_site)
        u.target_remaining = np.ones(len(u.target_site_ids), dtype=bool)
        found.setdefault(row['height_mm'], []).append((row['would_wipe'], u.get_total_force()[3]))
    for height, pairs in sorted(found.items()):
        theirs, ours = np.array(pairs).T
        print('%3d mm | %d placements | upstream %3d | port %3d' % (height, len(pairs), theirs.sum(), ours.sum()))


def stroke():
    print("## stroke: points cleared moving the wiper along the arm in 1 cm moves, 2 mm into it")
    rows, u, seed = read('stroke.jsonl.gz'), None, None
    totals = {}
    for row in rows:
        if row['seed'] != seed:
            seed = row['seed']
            u = bed_bathing_at(seed)
        place_tool(u, np.array(row['cloth_pos']), xyzw_to_wxyz(row['cloth_quat']), u.tool.tip_site)
        total = totals.setdefault(seed, [0, 0, 0])
        total[0] += 1
        total[1] += row['new']
        total[2] += u.get_total_force()[3]
    for seed, (moves, theirs, ours) in totals.items():
        print('seed %d | %d moves | upstream %d | port %d' % (seed, moves, theirs, ours))


def points():
    print("## points: pairs within 1 cm of the right scooper and the person (the pressure term's count)")
    rows, u, key = read('points.jsonl.gz'), None, None
    resets_by = {(r['robot'], r['seed']): r for r in read('resets.jsonl.gz') if r['task'] == 'ArmManipulation'}
    found = {}
    for row in rows:
        if (row['robot'], row['seed']) != key:
            key = (row['robot'], row['seed'])
            u = replay(resets_by[key])
        place_tool(u, np.array(row['tool_pos']), xyzw_to_wxyz(row['tool_quat']), u.tool.tip_site)
        found.setdefault(row['robot'], []).append((row['count'], u.tool_points(u.tool)))
    for robot, pairs in found.items():
        theirs, ours = np.array(pairs).T
        print('%-5s %d poses | upstream median %.0f mean %.2f | port median %.0f mean %.2f | equal %d | within 1 %d '
              '| port finds none %d' % (robot, len(pairs), np.median(theirs), theirs.mean(), np.median(ours), ours.mean(),
                                         (theirs == ours).sum(), (np.abs(theirs - ours) <= 1).sum(), (ours == 0).sum()))


def starts():
    print("## starts: upstream's start poses (seeds 0-9) in the port: how many the port's tests would reject")
    found = {}
    for r in read('resets.jsonl.gz'):
        if r['task'] == 'ArmManipulation' and r['robot'] == 'Stretch':
            continue
        u = replay(r)
        u.place_nightstand()
        u.sim.forward()
        person = u.sim.min_distance(u.robot_moving_geoms + u.tool_geoms, u.human_geoms, 1.0)
        bed = u.sim.min_distance(u.robot_geoms + u.tool_geoms, u.furniture_geoms, 1.0)
        found.setdefault((r['task'], r['robot']), []).append((person, bed, u.robot.self_penetration()))
    for (task, robot), rows in found.items():
        person, bed, inside = (np.array(column) for column in zip(*rows))
        print('%-24s poses %2d | within 5 cm of the person %2d | in the person %d | in the bed %d | in itself %d '
              '| closest to the person %.3f m'
              % (task + robot, len(rows), (person < 0.05).sum(), (person < 0).sum(), (bed <= 0).sum(), inside.sum(),
                 person.min()))


def motion():
    print("## motion: robot joint angles under upstream's recorded actions, largest difference (rad)")
    steps = read('steps.jsonl.gz')
    for r in read('resets.jsonl.gz'):
        records = [x for x in steps if (x['task'], x['robot'], x['seed']) == (r['task'], r['robot'], r['seed'])]
        if not records:
            continue
        wheelchair_robot = r['robot'] in ('Jaco', 'Panda')
        for default in (False, True) if wheelchair_robot else (False,):
            u = replay(r)
            u.place_nightstand()
            u.sim.forward()
            note = ''
            if wheelchair_robot:
                m = u.sim.model
                stand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, Nightstand.prefix + 'nightstand_collision')
                gap = u.sim.min_distance(u.robot_geoms, [stand], 1.0)
                note = ' | robot-nightstand distance at the start %.3f m' % gap
                if default:
                    kept = m.geom_solref[stand].copy(), m.geom_priority[stand]
                    m.geom_solref[stand], m.geom_priority[stand] = contact.SOLREF, 0
            n = len(u.robot.joint_ids)
            gaps = []
            for x in records:
                u.step(np.array(x['action'], np.float32))
                gaps.append(np.abs(u.sim.data.qpos[u.robot.qadr] - x['robot_state']['q'][-n:]))
            moved = np.abs(np.subtract(records[-1]['robot_state']['q'][-n:], r['robot_state']['q'][-n:]))
            gaps = np.array(gaps)
            worst = int(gaps.max(0).argmax())
            print('%-24s seed %d%s | step 1 %.3f | 10 steps %.3f (joint %d) | median joint %.3f '
                  '| upstream moved up to %.2f%s'
                  % (r['task'] + r['robot'], r['seed'], ', default nightstand contact' if default else '',
                     gaps[0].max(), gaps.max(), worst, np.median(gaps.max(0)), moved.max(), note))
            if wheelchair_robot and default:
                m.geom_solref[stand], m.geom_priority[stand] = kept


def main():
    every = {'resets': resets, 'armfall': armfall, 'wiping': wiping, 'tremor': tremor, 'episode': episode,
             'tools': tools, 'starts': starts, 'motion': motion, 'hover': hover, 'stroke': stroke, 'points': points}
    for part in sys.argv[1:] or every:
        every[part]()
    for env in ENVS.values():
        env.close()


if __name__ == '__main__':
    main()
