"""Card #81: contact forces on the human, MuJoCo port vs upstream Assistive Gym (fb799c3 on Zackory's bullet3).

    python tools/card81_contact_checks.py --out DIR --only forces[,probe,touch] [--variant NAME] [--reference DIR]

Parts (files written into --out; an existing file is never overwritten):
  forces  forces_<variant>.csv, forces_steps_<variant>.csv, forces_summary_<variant>.txt
          100 seeds x 200 random steps with upstream's action stream (np.random.RandomState(s).uniform(-1, 1,
          (200, 7)), card #84's forces.csv protocol). Per step: the force on the human the env reports (read after
          the step by mj_forward, at the new state) and the force each of the 5 physics substeps applied (read after
          each mj_step: what Bullet's getContactPoints returns after stepSimulation), split by robot body / tool
          and with the number of contacts.
  probe   probe_<variant>.csv, probe_summary_<variant>.txt
          Prescribed-motion press on the upper arm of upstream's seed-0 person (female, no impairment): a free copy of
          the tool, or of Jaco link 6, is moved along the arm's surface normal at the itch target at fixed speeds to
          fixed depths, held, and pulled back. Its pose and velocity are set before every 0.02 s physics step (the
          same in upstream_contact.py), so the motion is the same in both simulators. The right arm is either
          locked (huge joint armature: the probe meets a static arm, as upstream's mass-0 links) or live (the
          env's servos). Per physics step: commanded depth, contact distance, normal force on the human, contacts.
  touch   touch_<variant>.csv, touch_summary_<variant>.txt
          Card #84's scripted touch replayed from upstream's reset states (seeds 0-9: human draws, robot joint angles,
          target), with the env's own actuators: tool link 1 driven 6 cm outside the target along the surface normal,
          then 2 cm in, then held. Forces per step (env read) and per substep.

Variants (--variant) change contact settings of the compiled model before anything is stepped; see VARIANTS.
"""
import argparse
import csv
import json
import os
import sys
import time
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import mujoco  # noqa: E402

from assistive_mujoco.core import scene  # noqa: E402
from assistive_mujoco.core.sim import SimulationUnstable, geoms_of_bodies, subtree_body_ids  # noqa: E402
from assistive_mujoco.human import human as human_mod  # noqa: E402
from assistive_mujoco.human.params import RIGHT_ARM_JOINTS  # noqa: E402
from assistive_mujoco.tasks.scratch_itch import ScratchItchJacoEnv, TARGET_BODY  # noqa: E402
from assistive_mujoco.tools import scratcher  # noqa: E402

REFERENCE = os.environ.get('ASSISTIVE_UPSTREAM_REFERENCE')
PROBE_LINK = 'j2s7s300_link_6'
PROBE_TOOL_ASSET = 'scratcher/scratcher.xml'


# --------------------------------------------------------------------------- variants
def _set_pairs(model, geoms, attr, value):
    arr = getattr(model, attr)
    for g in geoms:
        arr[g] = value


def apply_variant(env_or_model, name, geoms=None):
    """Contact settings to try. ``geoms``: (robot+tool geoms, human geoms) of the model, for per-pair settings."""
    m = env_or_model
    if name == 'default':
        return
    for part in name.split('+'):
        if part.startswith('tc'):            # solref time constant, e.g. tc0.02 (with refsafe off when < 2 dt)
            tc = float(part[2:])
            m.geom_solref[:, 0] = tc
            if tc < 2 * m.opt.timestep:
                m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_REFSAFE
        elif part.startswith('dr'):          # solref damping ratio
            m.geom_solref[:, 1] = float(part[2:])
        elif part.startswith('dmax'):        # solimp dmin, dmax (both)
            v = float(part[4:])
            m.geom_solimp[:, 0] = v
            m.geom_solimp[:, 1] = v
        elif part.startswith('fric'):        # sliding friction of robot, tool and human geoms (max rule in MuJoCo)
            v = float(part[4:])
            if geoms is None:
                raise ValueError('friction variant needs the geoms')
            for g in list(geoms[0]) + list(geoms[1]):
                m.geom_friction[g, 0] = v
        elif part.startswith('margin'):      # contact margin (m): contacts become active before touching
            v = float(part[6:])
            m.geom_margin[:] = v
        elif part == 'elliptic':
            m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        else:
            raise ValueError('unknown variant part %r' % part)


def _env_geoms(env):
    return env.robot_geoms + env.tool_geoms, env.human_geoms


def make_env(variant):
    env = ScratchItchJacoEnv()
    env._card81_variant = variant
    return env


def after_reset(env):
    """Apply the env's variant to the current simulator's model (once per simulator) and record substep forces.
    Contact settings do not change the reset state (poses, IK, clearance use geometry only); the reset's
    final mj_forward is repeated so contacts and forces belong to the variant."""
    sim = env.sim
    if getattr(sim, '_card81_variant', None) is None:
        apply_variant(sim.model, env._card81_variant, _env_geoms(env))
        sim._card81_variant = env._card81_variant
    sim.forward()
    instrument(env)


# --------------------------------------------------------------------------- per-substep forces
def human_force_parts(env):
    """Normal force on the human from the current data.contact / efc_force, by source."""
    m, d = env.sim.model, env.sim.data
    human = set(env.human_geoms)
    tool = set(env.tool_geoms)
    robot = set(env.robot_geoms)
    mount = set(env.robot_mount_geoms)
    out = dict(total=0.0, tool=0.0, robot=0.0, mount=0.0, n=0, by_body={})
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 in human:
            other = g2
        elif g2 in human:
            other = g1
        else:
            continue
        if other not in tool and other not in robot:
            continue
        if c.efc_address < 0:
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        f = float(f6[0])
        out['total'] += f
        out['n'] += 1
        if other in tool:
            out['tool'] += f
            key = 'tool'
        else:
            out['robot'] += f
            if other in mount:
                out['mount'] += f
            key = m.body(int(m.geom_bodyid[other])).name.replace('jaco/', '')
        out['by_body'][key] = out['by_body'].get(key, 0.0) + f
    return out


def instrument(env):
    """Replace env.sim.step by a copy of Simulator.step that records the force on the human after every mj_step."""
    sim = env.sim
    if getattr(sim, '_card81_recording', False):
        return
    sim._card81_substeps = []

    def recording_step(self, ctrl=None):
        self._assert_open()
        self.check_settings()
        if ctrl is not None:
            self.data.ctrl[:] = ctrl
        bad = self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        self._card81_substeps = []
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
            self._card81_substeps.append(human_force_parts(env))
        if self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number != bad:
            raise SimulationUnstable('MuJoCo reported unstable accelerations at time %.4f' % self.data.time)
        mujoco.mj_forward(self.model, self.data)

    sim.step = types.MethodType(recording_step, sim)
    sim._card81_recording = True


def open_new(out, name):
    path = os.path.join(out, name)
    if os.path.exists(path):
        raise SystemExit('%s exists; use a new --out folder' % path)
    return open(path, 'w', newline='')


def check_forces(out, variant, seeds=range(100), steps=200):
    env = make_env(variant)
    head = ['seed', 'gender', 'impairment', 'limit_scale', 'strength', 'init_human_clearance',
            'peak_force_10_steps', 'peak_force_200_steps', 'steps_with_contact_on_human', 'peak_tool_force',
            'peak_last_substep_force', 'peak_any_substep_force', 'peak_force_first_substep_after_reset',
            'max_contacts_on_human', 'unstable', 'episode_seconds']
    shead = ['seed', 'step', 'env_force_on_human', 'env_tool_force', 'env_n_contacts', 'last_substep_force',
             'max_substep_force', 'substep_forces', 'env_tool_part', 'env_robot_part', 'env_mount_part', 'env_by_body']
    rows = []
    with open_new(out, 'forces_%s.csv' % variant) as fh, open_new(out, 'forces_steps_%s.csv' % variant) as sh:
        w = csv.writer(fh)
        w.writerow(head)
        sw = csv.writer(sh)
        sw.writerow(shead)
        for s in seeds:
            t0 = time.time()
            _, info = env.reset(seed=s)
            after_reset(env)
            actions = np.random.RandomState(s).uniform(-1, 1, size=(steps, 7)).astype(np.float32)
            p10 = pk = ptool = plast = pany = pfirst = 0.0
            nmax = contact = unstable = 0
            try:
                for k in range(steps):
                    _, _, _, _, step_info = env.step(actions[k])
                    fh_ = float(step_info['total_force_on_human'])
                    subs = env.sim._card81_substeps
                    sub_tot = [x['total'] for x in subs]
                    endp = human_force_parts(env)
                    pk = max(pk, fh_)
                    ptool = max(ptool, float(env.tool_force))
                    plast = max(plast, sub_tot[-1])
                    pany = max(pany, max(sub_tot))
                    if k == 0:
                        pfirst = sub_tot[0]
                    nmax = max(nmax, endp['n'], max(x['n'] for x in subs))
                    contact += int(fh_ > 0)
                    if k < 10:
                        p10 = pk
                    if fh_ > 0 or max(sub_tot) > 0:
                        sw.writerow([s, k + 1, '%.4f' % fh_, '%.4f' % env.tool_force, endp['n'], '%.4f' % sub_tot[-1],
                                     '%.4f' % max(sub_tot), ' '.join('%.4f' % x for x in sub_tot),
                                     '%.4f' % endp['tool'], '%.4f' % endp['robot'], '%.4f' % endp['mount'],
                                     json.dumps({kk: round(v, 4) for kk, v in endp['by_body'].items()})])
            except SimulationUnstable:
                unstable = 1
            row = [s, info['gender'], info['impairment'], '%.4f' % info['limit_scale'], '%.4f' % info['strength'],
                   '%.4f' % info['human_clearance'], '%.3f' % p10, '%.3f' % pk, contact, '%.3f' % ptool,
                   '%.3f' % plast, '%.3f' % pany, '%.3f' % pfirst, nmax, unstable, '%.2f' % (time.time() - t0)]
            w.writerow(row)
            fh.flush()
            sh.flush()
            rows.append(row)
    env.close()
    summarize_forces(out, variant)


def _stats(vals):
    v = np.asarray(vals, dtype=np.float64)
    return 'max %.2f N, median %.2f N, 90th percentile %.2f N' % (v.max(), np.median(v), np.percentile(v, 90))


def summarize_forces(out, variant):
    with open(os.path.join(out, 'forces_%s.csv' % variant)) as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(out, 'forces_steps_%s.csv' % variant)) as f:
        steps = list(csv.DictReader(f))
    col = lambda k: [float(r[k]) for r in rows]
    mount = [r for r in rows if float(r['init_human_clearance']) < 0.05]
    lines = ['# MuJoCo port, variant %s, %d seeds x 200 random steps (RandomState(s) actions, as card #84)' % (variant, len(rows)),
             'env read (mj_forward after the step), peak per seed over 200 steps: ' + _stats(col('peak_force_200_steps')),
             '  over 10 steps: max %.2f N' % max(col('peak_force_10_steps')),
             'last substep (Bullet-style read), peak per seed: ' + _stats(col('peak_last_substep_force')),
             'any substep, peak per seed: ' + _stats(col('peak_any_substep_force')),
             'first substep after reset, max over seeds: %.2f N' % max(col('peak_force_first_substep_after_reset')),
             'seeds with contact on the human (env read > 0) %d; contact steps %d; seeds over 1000 N %d; unstable %d' % (
                 sum(1 for r in rows if int(r['steps_with_contact_on_human']) > 0),
                 sum(int(r['steps_with_contact_on_human']) for r in rows),
                 sum(1 for r in rows if float(r['peak_force_200_steps']) > 1000), sum(int(r['unstable']) for r in rows)),
             'peak tool force (all contacts of the tool): %.2f N; most contacts on the human at once: %d' % (
                 max(col('peak_tool_force')), max(int(r['max_contacts_on_human']) for r in rows)),
             'seeds starting with the whole robot < 5 cm from the person (hand at the mount): %d; their peak (env read) max %.2f N' % (
                 len(mount), max([float(r['peak_force_200_steps']) for r in mount] or [0.0]))]
    # where the force comes from: steps with contact, env read
    src = {}
    for r in steps:
        for k, v in json.loads(r['env_by_body']).items():
            src.setdefault(k, []).append(v)
    if src:
        lines.append('contact steps by source (env read): ' + '; '.join(
            '%s %d steps, max %.2f N' % (k, len(v), max(v)) for k, v in sorted(src.items(), key=lambda kv: -len(kv[1]))))
    ratio = [float(r['last_substep_force']) / float(r['env_force_on_human'])
             for r in steps if float(r['env_force_on_human']) > 0.5]
    if ratio:
        lines.append('last-substep / env read on steps with env read > 0.5 N: median %.3f, 10th-90th percentile %.3f-%.3f (n %d)' % (
            np.median(ratio), np.percentile(ratio, 10), np.percentile(ratio, 90), len(ratio)))
    with open(os.path.join(out, 'forces_summary_%s.txt' % variant), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


# --------------------------------------------------------------------------- reference resets
def reference_resets():
    path = os.path.join(REFERENCE or '', 'resets.jsonl')
    if not REFERENCE or not os.path.exists(path):
        raise SystemExit('needs card #84 resets.jsonl (--reference or $ASSISTIVE_UPSTREAM_REFERENCE)')
    with open(path) as f:
        return {r['seed']: r for r in (json.loads(l) for l in f)}


def reset_like_upstream(env, ref):
    """Port reset with upstream's human draws, robot joint angles and target (card #84 resets.jsonl)."""
    draws = dict(gender=ref['gender'], impairment=ref['impairment'], limit_scale=ref['limit_scale'],
                 strength=ref['strength'], tremors=ref['tremors_rad'], floor_friction=ref['plane_lateral_friction'])
    env.reset(seed=ref['seed'], options={'human_draws': draws})
    m, d = env.sim.model, env.sim.data
    q = np.array(ref['robot_joint_angles_raw'])
    d.qpos[env.robot_qadr] = q
    d.qvel[:] = 0
    d.ctrl[env.robot_actuators] = q
    limb = 'right_shoulder' if ref['target_limb'].startswith('right_shoulder') else 'right_elbow'
    env.limb = env.shoulder_id if limb == 'right_shoulder' else env.elbow_id
    env.target_on_arm = np.array(ref['target_on_arm_local'])
    mujoco.mj_kinematics(m, d)
    env.update_targets()
    env.sim.forward()
    env.refresh_servo_damping()
    env.prev_target_contact_pos = np.zeros(3)
    return q


def surface_normal(env):
    """Outward normal of the limb capsule at the target (world frame), as card #84's touch."""
    _, quat = env.sim.body_pose(env.limb)
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, quat)
    n_local = np.array([env.target_on_arm[0], env.target_on_arm[1], 0.0])
    return rot.reshape(3, 3) @ (n_local / np.linalg.norm(n_local))


# --------------------------------------------------------------------------- touch
def check_touch(out, variant, seeds=range(10)):
    refs = reference_resets()
    env = make_env(variant)
    head = ['seed', 'phase', 'step', 'wp_x', 'wp_y', 'wp_z', 'tool1_x', 'tool1_y', 'tool1_z', 'dist_to_target_m',
            'depth_along_normal_m', 'total_force_on_human', 'tool_force', 'tool_force_at_target', 'n_contacts',
            'last_substep_force', 'max_substep_force', 'max_abs_action']
    with open_new(out, 'touch_%s.csv' % variant) as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for s in seeds:
            reset_like_upstream(env, refs[s])
            after_reset(env)
            n = surface_normal(env)
            target0 = env.target_pos.copy()
            tool0, _ = env.sim.site_pose(env.tool_tip_site)
            ee0, ee_q0 = env.sim.site_pose(env.ee_site)
            offset = ee0 - tool0
            p_pre, p_in = target0 + 0.06 * n, target0 - 0.02 * n
            plan = ([('approach', tool0 + (p_pre - tool0) * min(1.0, (k + 1) / 30.0)) for k in range(40)]
                    + [('press', p_pre + (p_in - p_pre) * min(1.0, (k + 1) / 30.0)) for k in range(40)]
                    + [('hold', p_in) for _ in range(20)])
            for k, (phase, wp) in enumerate(plan, start=1):
                q = env.robot_joint_angles()
                q_ik = _ik_from(env, q, wp + offset, ee_q0)
                dq = (q_ik - q + np.pi) % (2 * np.pi) - np.pi
                a = np.clip(dq / 0.05, -1, 1).astype(np.float32)
                env.step(a)
                subs = [x['total'] for x in env.sim._card81_substeps]
                tool1, _ = env.sim.site_pose(env.tool_tip_site)
                endp = human_force_parts(env)
                w.writerow([s, phase, k] + ['%.6g' % x for x in wp] + ['%.6g' % x for x in tool1]
                           + ['%.6g' % np.linalg.norm(tool1 - env.target_pos), '%.6g' % (-(tool1 - env.target_pos) @ n),
                              '%.6g' % env.total_force_on_human, '%.6g' % env.tool_force, '%.6g' % env.tool_force_at_target,
                              endp['n'], '%.6g' % subs[-1], '%.6g' % max(subs), '%.3g' % np.abs(a).max()])
    env.close()
    summarize_touch(out, variant)


def _ik_from(env, q0, pos, quat, iters=200):
    """Damped least squares from the current joint angles (no restarts), on a scratch copy of the state."""
    m, d = env.sim.model, env.sim.data
    saved = d.qpos.copy()
    q = q0.copy()
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    for _ in range(iters):
        d.qpos[env.robot_qadr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        p_, q_ = env.sim.site_pose(env.ee_site)
        err_p = pos - p_
        err_r = np.zeros(3)
        qc = np.zeros(4)
        mujoco.mju_negQuat(qc, q_)
        qe = np.zeros(4)
        mujoco.mju_mulQuat(qe, quat, qc)
        mujoco.mju_quat2Vel(err_r, qe, 1.0)
        if np.linalg.norm(err_p) < 1e-5 and np.linalg.norm(err_r) < 1e-4:
            break
        mujoco.mj_jacSite(m, d, jacp, jacr, env.ee_site)
        J = np.vstack([jacp[:, env.robot_dofadr], 0.5 * jacr[:, env.robot_dofadr]])
        e = np.concatenate([err_p, 0.5 * err_r])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        q = np.clip(q + dq, env.robot_lower, env.robot_upper)
    d.qpos[:] = saved
    mujoco.mj_kinematics(m, d)
    return q


def summarize_touch(out, variant):
    with open(os.path.join(out, 'touch_%s.csv' % variant)) as f:
        rows = list(csv.DictReader(f))
    lines = ['# card #84 touch replayed in the port from upstream reset states, variant %s' % variant]
    peaks = []
    for s in sorted(set(int(r['seed']) for r in rows)):
        rs = [r for r in rows if int(r['seed']) == s]
        f = [float(r['total_force_on_human']) for r in rs]
        hold = [float(r['total_force_on_human']) for r in rs if r['phase'] == 'hold']
        peaks.append(max(f))
        lines.append('seed %d: min dist tool link 1 to target %.4f m; steps with force on human %d of %d; peak force on human '
                     '%.3f N; mean over hold %.3f N; peak last substep %.3f N; peak any substep %.3f N' % (
                         s, min(float(r['dist_to_target_m']) for r in rs), sum(1 for x in f if x > 0), len(rs), max(f),
                         np.mean(hold), max(float(r['last_substep_force']) for r in rs),
                         max(float(r['max_substep_force']) for r in rs)))
    lines.append('all touch steps: peak force on human %.3f N' % max(peaks))
    with open(os.path.join(out, 'touch_summary_%s.txt' % variant), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


CHECKS = dict(forces=check_forces, touch=check_touch)


def main():
    global REFERENCE
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default='forces')
    ap.add_argument('--variant', default='default')
    ap.add_argument('--seeds', type=int, default=None, help='number of seeds (default: each part\'s own)')
    ap.add_argument('--reference', default=REFERENCE, help="card #84's output folder")
    args = ap.parse_args()
    REFERENCE = args.reference
    os.makedirs(args.out, exist_ok=True)
    for name in args.only.split(','):
        t = time.time()
        print('== %s (%s)' % (name, args.variant))
        kw = {} if args.seeds is None else dict(seeds=range(args.seeds))
        CHECKS[name](args.out, args.variant, **kw)
        print('== %s done in %.1f s' % (name, time.time() - t))


if __name__ == '__main__':
    main()
