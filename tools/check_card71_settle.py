"""Card #71 / #123: the person's settle on the bed against upstream's, for the settings considered.

    python tools/check_card71_settle.py [--reference <card71 reference folder>] [--card69 <bed_settle.jsonl>]

Each recorded upstream settle (``fb799c3``) is replayed with upstream's own joint noise and limit
scale. "chosen on" are card #69's seeds 0-9, which were used to pick the self-contact time constant; "held
out" are 32 settles on seeds 100-131 recorded afterwards by card #71, which were not. Distances are of the right and left elbow and wrist joint centres, in mm.
"""
import argparse
import gzip
import json
import os
import sys

import numpy as np
import mujoco

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from assistive_mujoco.core import contact                                   # noqa: E402
from assistive_mujoco.core.transforms import xyzw_to_wxyz                   # noqa: E402
from assistive_mujoco.envs import human_creation, human_setups as setups    # noqa: E402
from assistive_mujoco.envs.agents.human import joint_names_by_index         # noqa: E402

BUNDLED = os.path.join(REPO, 'tests', 'mujoco', 'reference', 'upstream_fb799c3')
NAMES = joint_names_by_index()
POINTS = ('j_right_elbow', 'j_right_wrist_x', 'j_left_elbow', 'j_left_wrist_x')


def read_jsonl(path):
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt') as f:
        return [json.loads(line) for line in f]


def card69_records(path):
    out = []
    for r in read_jsonl(path):
        up = r['settled']
        out.append(dict(gender=r['gender'], limit_scale=r['limit_scale'], noise=r['noise_arg'], q=up['q'],
                        pos=up['base_pos'], quat=up['base_orn']))
    return out


def heldout_records(folder):
    """Card #71's settles on seeds 100-131 (``make_settles.py`` in the hub), not used for any choice."""
    out = []
    for r in read_jsonl(os.path.join(folder, 'settles_100.jsonl.gz')):
        out.append(dict(gender=r['gender'], limit_scale=r['limit_scale'], noise=r['draws'][0]['result'],
                        q=r['human']['q'], pos=r['human']['chest_pos'], quat=r['human']['chest_quat']))
    return out


def configure(model, bed_all_friction, self_solref):
    """The settler as built, or with one part of card #71's settings undone."""
    for g in contact.contact_geoms(model):
        name = model.geom(g).name
        if name.startswith(human_creation.PREFIX):
            model.geom_solref[g] = self_solref
        elif name.startswith('furniture/bed_collision') and not bed_all_friction:
            # the port before card #71: sliding friction only
            model.geom_condim[g] = 3
            model.geom_priority[g] = 0
            model.geom_friction[g] = (setups.BED_FRICTION,) + contact.FRICTION[1:]


def joint_centres(settler, root_pos, root_quat, q_by_name):
    m = settler.model
    d = mujoco.MjData(m)
    d.qpos[settler.free_qadr:settler.free_qadr + 3] = root_pos
    d.qpos[settler.free_qadr + 3:settler.free_qadr + 7] = root_quat
    for name, j in zip(settler.hinge_names, settler.hinge_ids):
        d.qpos[m.jnt_qposadr[j]] = q_by_name[name]
    mujoco.mj_kinematics(m, d)
    return np.array([d.xanchor[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, human_creation.PREFIX + n)]
                     for n in POINTS])


def evaluate(records, bed_all_friction, self_solref):
    settlers, rows = {}, []
    for r in records:
        if r['gender'] not in settlers:
            settlers[r['gender']] = setups.BedSettler(r['gender'])
            configure(settlers[r['gender']].model, bed_all_friction, self_solref)
        s = settlers[r['gender']]
        res = s.settle(np.array(r['noise']), r['limit_scale'])
        port = dict(zip(s.hinge_names, res.q))
        up = {NAMES[i]: r['q'][i] for i in NAMES}
        up_quat = np.array(xyzw_to_wxyz(r['quat']))
        quat = res.root_quat / np.linalg.norm(res.root_quat)
        points = np.linalg.norm(joint_centres(s, res.root_pos, quat, port) - joint_centres(s, r['pos'], up_quat, up),
                                axis=1) * 1000
        rows.append((np.median(points), points.max(), np.linalg.norm(res.root_pos - r['pos']) * 1000,
                     np.degrees(2 * np.arccos(min(1.0, abs(quat @ up_quat)))),
                     np.median([abs(port[n] - up[n]) for n in up]), res.max_joint_speed, points))
    for s in settlers.values():
        s.close()
    points = np.array([row[6] for row in rows])
    return dict(median_mm=np.median(points), max_mm=points.max(), chest_mm=max(r[2] for r in rows),
                chest_deg=max(r[3] for r in rows), joint_median_rad=np.median([r[4] for r in rows]),
                speed_min=min(r[5] for r in rows), speed_max=max(r[5] for r in rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--reference', default=os.path.join(BUNDLED, 'card71'))
    ap.add_argument('--card69', default=os.path.join(BUNDLED, 'card69', 'bed_settle.jsonl'))
    args = ap.parse_args()
    variants = [('port before card #71', False, contact.SOLREF),
                ('bed friction in all three', True, contact.SOLREF)]
    variants += [('+ body contacts %.2f s' % tc, True, (tc, 1.0)) for tc in (0.06, 0.08, 0.10, 0.12, 0.15)]
    sets = [('chosen on (card #69 seeds)', card69_records(args.card69)),
            ('held out (seeds 100-131)', heldout_records(args.reference))]
    print('mujoco %s; the port uses %s s' % (mujoco.__version__, setups.SETTLE_SELF_SOLREF[0]))
    for title, records in sets:
        print('\n%s: %d settles' % (title, len(records)))
        print('%-28s %9s %9s %9s %9s %11s %15s' % ('settings', 'median mm', 'max mm', 'chest mm', 'chest deg',
                                                    'joint rad', 'end speed rad/s'))
        for name, bed, solref in variants:
            m = evaluate(records, bed, solref)
            print('%-28s %9.1f %9.1f %9.1f %9.1f %11.3f %7.3f..%-6.3f'
                  % (name, m['median_mm'], m['max_mm'], m['chest_mm'], m['chest_deg'], m['joint_median_rad'],
                     m['speed_min'], m['speed_max']))


if __name__ == '__main__':
    main()
