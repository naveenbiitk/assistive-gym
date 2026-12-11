"""Numbers for card #102: upstream's Bullet position motors emulated as coupled servo rows.

    python tools/servo_checks.py --out runs/2026-12-10-card102/checks [--only response,chatter,hold,cost]
                                   [--reference DIR]

Every check runs the env's two servo rules: 'coupled' (card #102, the default: each servo a bounded velocity row
of MuJoCo's constraint solver, solved with the contacts, limits and welds) and 'independent' (card #85: one
position actuator per joint, its force clipped on its own). Writes into --out:

  response.txt         free-space arm response vs upstream (card #84's arm_response.csv; --reference or
                       $ASSISTIVE_UPSTREAM_REFERENCE): worst joint-angle difference per sequence and joint
  response_steps.csv   the port's joint angles and speeds beside upstream's, every compared step, both rules
  chatter.txt          double velocity reversals (+, -, + over three substeps of one control step, |v| > 0.05
                       rad/s), robot and live human joints, 30 seeds x 200 random steps (card #85's protocol),
                       read through Simulator.on_substep; fastest robot joint; unstable episodes
  chatter_events.csv   each reversal: seed, step, joint, the five substep speeds, and the body pairs in contact
                       during that control step
  hold.txt             the person's live arm under a constant 2 N downward push on the forearm for 1 s (zero
                       action, contacts not involved): largest joint movement and forearm movement, impairment
                       'none' (force limit 1 N m) and 'weakness' at strength 0.4 (0.4 N m)
  cost.txt             wall time of Simulator.step per control step (5 physics steps) and of the coupled rule's
                       reference update alone, 20 seeds x 100 random steps
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import mujoco  # noqa: E402

from assistive_mujoco.core.sim import SimulationUnstable  # noqa: E402
from assistive_mujoco.envs.scratch_itch_envs import ScratchItchJacoEnv  # noqa: E402

RULES = ('coupled', 'independent')
REFERENCE = os.environ.get('ASSISTIVE_UPSTREAM_REFERENCE')


def _w(out, name, lines):
    with open(os.path.join(out, name), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def _draws(impairment='none', gender='male', limit_scale=1.0, strength=1.0):
    return dict(gender=gender, impairment=impairment, limit_scale=limit_scale, strength=strength,
                tremors=np.zeros(10))


# --------------------------------------------------------------------------- response
def _load_reference(ref):
    path = os.path.join(ref, 'arm_response.csv')
    with open(path, 'rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    seqs = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            seqs.setdefault(r['sequence'], []).append(r)
    with open(os.path.join(ref, 'resets.jsonl')) as f:
        rec0 = next(r for r in map(json.loads, f) if int(r['seed']) == 0)
    draws = dict(gender=rec0['gender'], impairment=rec0['impairment'], limit_scale=rec0['limit_scale'],
                 strength=rec0['strength'], tremors=np.asarray(rec0['tremors_rad']))
    return path, digest, seqs, draws


def _replay(env, rows, draws, log, rule):
    """As tests/mujoco/envs/test_upstream_reference.py: upstream's seed-0 start, compared until upstream's first contact."""
    env.reset(seed=0, options={'human_draws': draws})
    d = env.sim.data
    q0 = np.array([float(rows[0]['q_%d' % i]) for i in range(7)])
    d.qpos[env.robot_qadr] = q0
    d.qvel[:] = 0
    d.ctrl[env.robot_actuators] = q0
    env.sim.forward()
    env.refresh_servo_damping()
    per_joint = np.zeros(7)
    n = 0
    for r in rows[1:]:
        if float(r['total_force_on_human']) > 0 or float(r['tool_force']) > 0:
            break
        env.step(np.array([float(r['action_%d' % i]) for i in range(7)], dtype=np.float32))
        q = env.robot_joint_angles()
        q_ref = np.array([float(r['q_%d' % i]) for i in range(7)])
        per_joint = np.maximum(per_joint, np.abs(q - q_ref))
        n += 1
        v = d.qvel[env.robot_dofadr]
        log.append(dict(rule=rule, sequence=r['sequence'], step=r['step'],
                        **{'q_%d' % i: '%.6f' % q[i] for i in range(7)},
                        **{'q_ref_%d' % i: r['q_%d' % i] for i in range(7)},
                        **{'qd_%d' % i: '%.6f' % v[i] for i in range(7)},
                        **{'qd_ref_%d' % i: r['qd_%d' % i] for i in range(7)}))
    return per_joint, n


def check_response(out):
    if not REFERENCE or not os.path.exists(os.path.join(REFERENCE, 'arm_response.csv')):
        raise SystemExit('response needs card #84 reference files (--reference or $ASSISTIVE_UPSTREAM_REFERENCE)')
    path, digest, seqs, draws = _load_reference(REFERENCE)
    lines = ['# free-space arm response vs upstream fb799c3 (card #84 %s, sha256 %s)' % (path, digest),
             "# upstream's seed-0 start pose and human draws; each sequence compared until upstream first reports contact",
             '# worst = largest |q_port - q_upstream| (rad) over the compared steps; per joint 1-7; n = steps compared']
    log = []
    for rule in RULES:
        env = ScratchItchJacoEnv(servo_rule=rule)
        for name, rows in seqs.items():
            pj, n = _replay(env, rows, draws, log, rule)
            lines.append('%-11s %-11s worst %.4f (n %d) per joint %s' % (rule, name, pj.max(), n,
                                                                        ' '.join('%.4f' % x for x in pj)))
        env.close()
    with open(os.path.join(out, 'response_steps.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)
    _w(out, 'response.txt', lines)


# --------------------------------------------------------------------------- chatter
def _contact_pairs(m, d):
    out = set()
    for i in range(d.ncon):
        c = d.contact[i]
        b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom1]))
        b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom2]))
        out.add('%s|%s' % tuple(sorted((b1, b2))))
    return out


def check_chatter(out, seeds=range(30), steps=200):
    lines = ['# double velocity reversals (+, -, + over 3 substeps of one control step, |v| > 0.05 rad/s), %d seeds x %d'
             ' random steps (env.action_space seeded with the seed), read after every physics substep' % (len(seeds), steps),
             '# (Simulator.on_substep: the env\'s own servo rule and joint clamp). Per joint: robot 1-7, human live 0-9.']
    events = []
    for rule in RULES:
        env = ScratchItchJacoEnv(servo_rule=rule)
        rob = np.zeros(7, dtype=int)
        hum = np.zeros(10, dtype=int)
        vmax_r = np.zeros(7)
        unstable = 0
        substeps = 0
        for seed in seeds:
            env.reset(seed=seed)
            env.action_space.seed(seed)
            sim = env.sim
            m, d = sim.model, sim.data
            vs, cs = [], []

            def record(d=d, m=m, vs=vs, cs=cs):
                vs.append(d.qvel.copy())
                cs.append(_contact_pairs(m, d))
            sim.on_substep = record
            try:
                for _ in range(steps):
                    env.step(env.action_space.sample())
            except SimulationUnstable:
                unstable += 1
            sim.on_substep = None
            k = len(vs) // sim.n_substeps
            substeps += len(vs)
            V = np.array(vs[:k * sim.n_substeps]).reshape(k, sim.n_substeps, -1)
            sg = np.sign(V) * (np.abs(V) > 0.05)
            fl = sg[:, 1:] * sg[:, :-1] < 0
            dbl = fl[:, 1:] & fl[:, :-1]            # (step, substep triple, dof)
            rob += dbl[:, :, env.robot_dofadr].sum(axis=(0, 1))
            hum += dbl[:, :, env.human_dofadr].sum(axis=(0, 1))
            vmax_r = np.maximum(vmax_r, np.abs(V[:, :, env.robot_dofadr]).max(axis=(0, 1)))
            for st in np.flatnonzero(dbl.any(axis=1)[:, np.r_[env.robot_dofadr, env.human_dofadr]].any(axis=1)):
                pairs = set().union(*cs[st * sim.n_substeps:(st + 1) * sim.n_substeps])
                for side, dofs in (('robot', env.robot_dofadr), ('human', env.human_dofadr)):
                    for j, dof in enumerate(dofs):
                        if dbl[st, :, dof].any():
                            events.append(dict(rule=rule, seed=seed, step=st + 1, side=side,
                                               joint=j + 1 if side == 'robot' else j,
                                               **{'v%d' % i: '%.4f' % V[st, i, dof] for i in range(sim.n_substeps)},
                                               contacts=' '.join(sorted(pairs))))
        env.close()
        lines.append('%-11s robot %s (total %d) | human %s (total %d) | robot max |v| %s rad/s | unstable %d | '
                     'substeps %d' % (rule, rob.tolist(), rob.sum(), hum.tolist(), hum.sum(),
                                      np.round(vmax_r, 2).tolist(), unstable, substeps))
        ev = [e for e in events if e['rule'] == rule]
        touching = sum(1 for e in ev if e['contacts'])
        lines.append('%-11s %d reversal events, %d of them in control steps with a contact; pairs (events): %s' % (
            rule, len(ev), touching, _pair_counts(ev)))
    with open(os.path.join(out, 'chatter_events.csv'), 'w', newline='') as f:
        cols = ['rule', 'seed', 'step', 'side', 'joint'] + ['v%d' % i for i in range(5)] + ['contacts']
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(events)
    _w(out, 'chatter.txt', lines)


def _pair_counts(events):
    counts = {}
    for e in events:
        for p in (e['contacts'].split(' ') if e['contacts'] else ['(none)']):
            counts[p] = counts.get(p, 0) + 1
    return ', '.join('%s %d' % kv for kv in sorted(counts.items(), key=lambda kv: -kv[1]))


# --------------------------------------------------------------------------- hold
def check_hold(out, push=2.0, steps=10):
    lines = ['# the live right arm under a constant %.1f N downward push at the forearm\'s centre of mass for %.1f s '
             '(zero action, male, seed 1, contacts not involved)' % (push, steps * 0.1),
             '# largest change of any live joint angle (rad) and of the forearm\'s centre of mass (mm) over the steps;',
             '# card #81 probe (a free tool pushed onto the arm with 2 N): upstream at most 0.0013 rad and 0.29 mm']
    for impairment, strength in (('none', 1.0), ('weakness', 0.4)):
        for rule in RULES:
            env = ScratchItchJacoEnv(servo_rule=rule)
            env.reset(seed=1, options={'human_draws': _draws(impairment, strength=strength)})
            m, d = env.sim.model, env.sim.data
            forearm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'human/right_forearm')
            q0 = d.qpos[env.human_qadr].copy()
            p0 = d.xipos[forearm].copy()
            d.xfrc_applied[forearm, :3] = (0.0, 0.0, -push)
            dq = dp = 0.0
            for _ in range(steps):
                env.step(np.zeros(7, dtype=np.float32))
                dq = max(dq, float(np.abs(d.qpos[env.human_qadr] - q0).max()))
                dp = max(dp, float(np.linalg.norm(d.xipos[forearm] - p0)))
            env.close()
            lines.append('%-9s strength %.1f  %-11s joints %.6f rad  forearm %.3f mm' % (impairment, strength, rule, dq,
                                                                                    dp * 1000))
    _w(out, 'hold.txt', lines)


# --------------------------------------------------------------------------- cost
def check_cost(out, seeds=range(20), steps=100):
    lines = ['# wall time per control step of Simulator.step (5 physics steps and the final forward), %d seeds x %d '
             'random steps; reference update = Simulator._servo_reference (coupled only, 6 calls per control step)'
             % (len(seeds), steps)]
    for rule in RULES:
        env = ScratchItchJacoEnv(servo_rule=rule)
        t_step = []
        t_ref = [0.0, 0]
        for seed in seeds:
            env.reset(seed=seed)
            env.action_space.seed(seed)
            sim = env.sim
            orig_step, orig_ref = sim.step, sim._servo_reference

            def timed_ref(orig_ref=orig_ref):
                t = time.perf_counter()
                orig_ref()
                t_ref[0] += time.perf_counter() - t
                t_ref[1] += 1

            def timed_step(ctrl=None, orig_step=orig_step):
                t = time.perf_counter()
                orig_step(ctrl)
                t_step.append(time.perf_counter() - t)
            sim.step = timed_step
            sim._servo_reference = timed_ref
            for _ in range(steps):
                env.step(env.action_space.sample())
            del sim.step, sim._servo_reference
        env.close()
        t = np.array(t_step) * 1e6
        ref = '%.1f us per call (%d calls)' % (t_ref[0] / t_ref[1] * 1e6, t_ref[1]) if t_ref[1] else 'n/a'
        lines.append('%-11s Simulator.step mean %.0f us, median %.0f us per control step (%d steps); reference update %s'
                     % (rule, t.mean(), np.median(t), len(t), ref))
    lines.append('# load: %s' % ' '.join('%.2f' % x for x in os.getloadavg()))
    _w(out, 'cost.txt', lines)


CHECKS = dict(response=check_response, chatter=check_chatter, hold=check_hold, cost=check_cost)


def main():
    global REFERENCE
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default=','.join(CHECKS))
    ap.add_argument('--reference', default=REFERENCE, help="card #84's output folder (for 'response')")
    args = ap.parse_args()
    REFERENCE = args.reference
    os.makedirs(args.out, exist_ok=True)
    for name in args.only.split(','):
        t = time.time()
        print('== %s' % name, flush=True)
        CHECKS[name](args.out)
        print('== %s done in %.1f s' % (name, time.time() - t), flush=True)


if __name__ == '__main__':
    main()
