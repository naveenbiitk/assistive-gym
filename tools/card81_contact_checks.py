"""Card #81: contact forces on the human, MuJoCo port vs upstream Assistive Gym (fb799c3 on Zackory's bullet3).

    python tools/card81_contact_checks.py --out DIR --only forces[,touch,probe] [--variant NAME[,NAME...]]
        [--reference DIR] [--upstream DIR]

--reference: card #84's output folder (resets.jsonl), default $ASSISTIVE_UPSTREAM_REFERENCE.
--upstream:  the output folder(s), comma-separated, of the hub's experiments/files/2026-12-10-card81-contact/upstream_contact.py
             (up_touch.csv for the touch replay).

Parts (files written into --out; an existing file is never overwritten):
  forces  forces_<variant>.csv, forces_steps_<variant>.csv, forces_summary_<variant>.txt
          100 seeds x 200 random steps with upstream's action stream (np.random.RandomState(s).uniform(-1, 1,
          (200, 7)), card #84's forces.csv protocol). Per step: the force on the human the env reports (read after
          the step by mj_forward, at the new state) and the force each of the 5 physics substeps applied (read by
          Simulator.on_substep after each mj_step: what Bullet's getContactPoints returns after stepSimulation),
          split by robot body and tool, the number of contacts, contacts per geom pair, and the force the end
          effector exerts on the tool (cfrc_int; upstream: the 500 N fixed constraint).
  replay  replay_<variant>.csv, replay_steps_<variant>.csv, replay_summary_<variant>.txt
          The forces protocol from upstream's own reset states (card #84 resets.jsonl, seeds 0-19: human draws, robot
          joint angles, target), so both simulators start from the same state and get the same actions. Compared
          per seed with upstream_contact.py's up_forces.csv (--upstream).
  touch   touch_<variant>.csv, touch_summary_<variant>.txt
          Card #84's scripted touch, replayed: from upstream's reset state of seeds 0-9 (card #84 resets.jsonl: human
          draws, robot joint angles, target), the port is sent exactly the actions upstream's IK sent
          (upstream_contact.py touch part, up_touch.csv). Forces per step (env read) and per substep.
  pairs   pairs_<variant>.txt
          The forces protocol, counting contacts per robot/tool-human geom pair by geom type (which colliders give
          two contacts with and without multi-contact CCD).
  probe   probe_<variant>.csv, probe_summary_<variant>.txt
          Prescribed motion on the upper arm of upstream's seed-0 person (female, no impairment) at its itch target:
          a free copy of the tool (tip first along the surface normal) or of Jaco link 6 (lying along the arm,
          pressing with its side) is set before every 0.02 s physics step to a pose on the normal and a velocity
          along it: from 1 cm away in at v to depth D past first touch, held 25 steps, back out. Same schedule,
          geometry, masses and inertia as upstream_contact.py's probe (the tool gets upstream's mass properties,
          TOOL_*). Right arm live (the env's servos; no joint clamp, as upstream's probe steps Bullet directly) or
          locked (armature 1e6 on its joints). Per physics step: normal force on the human, contacts and penetration
          of that step, then positions after it (as upstream reads them after stepSimulation).
          Free mode: the probe starts 1 cm away moving at v toward the arm and is then left to the simulator for 50
          steps with a constant 2 N push along -n at the point upstream pushes (its base inertial frame: the tool's
          handle centre, link 6's centre of mass), with the matching torque about the centre of mass.

Variants (--variant) change contact settings of the compiled model before anything is stepped; see apply_variant.
'default' is the env as built; 'stock' puts MuJoCo's default solref, solimp and friction back on the robot, tool and
human geoms (the env before card #81); 'chosen' applies assistive_mujoco.core.contact's settings again. Diagnostics
that are not contact settings: 'hkv<f>' / 'rkv<f>' scale the human's / robot's servo kv and kp by f, 'hlock' locks
the human's right arm (armature 1e6).

Servos (card #102): --servo-rule coupled (the env's default since card #102: Bullet's motors as bounded velocity rows
of MuJoCo's solver) or independent (card #85's per-joint actuators, which card #81's runs used). 'hkv' / 'rkv' scale
the independent rule's gains and need --servo-rule independent. The probe steps through Simulator.physics_step, which
is mj_step with the env's servo rule.
"""
import argparse
import csv
import gzip
import json
import os
import sys
import time
from collections import Counter

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import mujoco  # noqa: E402

from assistive_mujoco.core import scene  # noqa: E402
from assistive_mujoco.core.sim import SimulationUnstable, geoms_of_bodies  # noqa: E402
from assistive_mujoco.envs import human_creation as human_mod  # noqa: E402
from assistive_mujoco.envs.human_params import RIGHT_ARM_JOINTS  # noqa: E402
from assistive_mujoco.envs import scratch_itch as si  # noqa: E402
from assistive_mujoco.envs.agents.furniture import WHEELCHAIR_POS  # noqa: E402
from assistive_mujoco.envs.scratch_itch_envs import ScratchItchJacoEnv  # noqa: E402
from assistive_mujoco.envs.agents.tool import Scratcher as scratcher  # noqa: E402

try:
    from assistive_mujoco.core import contact as contact_mod  # noqa: E402  (card #81)
except ImportError:  # before the chosen settings existed
    contact_mod = None

REFERENCE = os.environ.get('ASSISTIVE_UPSTREAM_REFERENCE')
UPSTREAM = None


def _existing(path):
    """``path`` or, failing that, ``path + '.gz'`` (the hub keeps large CSVs gzipped); None if neither exists."""
    for p in (path, path + '.gz'):
        if os.path.exists(p):
            return p
    return None


def open_text(path):
    """Open a CSV for reading, plain or gzipped (``path`` or ``path + '.gz'``)."""
    found = _existing(path)
    if found is None:
        raise FileNotFoundError('%s (or %s.gz)' % (path, path))
    if found.endswith('.gz'):
        return gzip.open(found, 'rt', newline='')
    return open(found, newline='')


def upstream_file(name):
    """Path of an upstream_contact.py output file (plain or .gz) in one of the --upstream folders, or None."""
    for folder in (UPSTREAM or '').split(','):
        if folder:
            found = _existing(os.path.join(folder, name))
            if found is not None:
                return found
    return None

# probe protocol: identical to upstream_contact.py
SPEEDS = (0.05, 0.2, 0.5)          # m/s
DEPTHS = (0.002, 0.005, 0.010)     # m past first touch
GAP0 = 0.01
HOLD_STEPS = 25
AWAY_STEPS = 5
FREE_STEPS = 50                    # free mode: 1 s
PUSH = 2.0                         # free mode: constant push along -n at upstream's load point (see below), N
LINK6_MASS = 0.463
LINK6_COM = (0.0, 0.0497208855, -0.0028562765)
LINK6_INERTIA = (0.0004321316048, 9.26e-05, 0.0004321316048)
# The probe tool gets upstream's mass properties (card #81 run 3, review finding 1), so both simulators push the
# same body. Upstream's free tool_scratch.urdf has three links of 0.1 kg with their centres of mass at the handle
# centre (handle, and the shaft link, whose inertial origin is its joint frame) and at the tip (0.075 m along x).
# Bullet replaces the URDF's 1 kg m^2 tensors by its own from the collision shapes (card #84 bodies.csv: handle
# 4.16667e-5 x 3; shaft 1.126675e-5, 3.176683e-5, 3.176675e-5; tip 4e-6 x 3). Together: COM 0.025 m along x from
# the handle centre, inertia about it (Ixx, Iyy, Izz) = the sum of the three + 0.1 kg x (0.025^2 + 0.025^2 + 0.05^2)
# on y and z. The port's own tool puts the shaft's mass at the shaft's centre (COM 0.0417 m from the handle centre).
TOOL_MASS = 0.3
TOOL_COM = (0.025, 0.0, 0.0)
TOOL_INERTIA = (5.693342e-05, 4.524335e-04, 4.524334e-04)
# Upstream applies the free-mode push at the probe's base inertial frame (p.getBasePositionAndOrientation): for the
# tool that is the handle centre (the body frame origin here), for link 6 its centre of mass.


def schedule(v, depth, dt):
    out = []
    d = -GAP0
    while d < depth - 1e-12:
        out.append(('approach', d, v))
        d = min(depth, d + v * dt)
    out += [('hold', depth, 0.0)] * HOLD_STEPS
    d = depth
    while d > -GAP0 + 1e-12:
        out.append(('retract', d, -v))
        d = max(-GAP0, d - v * dt)
    out += [('away', -GAP0, 0.0)] * AWAY_STEPS
    return out


# --------------------------------------------------------------------------- variants
def apply_variant(model, name, geoms):
    """Contact settings to try, on a compiled model. ``geoms``: (robot + tool geoms, human geoms).
    Parts joined by '+'; 'default' changes nothing (the env as built); 'stock' undoes core/contact.py."""
    robot_tool, human = geoms[0], geoms[1]
    pair_geoms = list(robot_tool) + list(human)
    if name == 'default':
        return
    for part in name.split('+'):
        if part == 'stock':            # MuJoCo defaults on every geom core/contact.py sets (the env before card #81)
            for g in (contact_mod.contact_geoms(model) if contact_mod is not None else pair_geoms):
                model.geom_solref[g] = (0.02, 1.0)
                model.geom_solimp[g] = (0.9, 0.95, 0.001, 0.5, 2.0)
                model.geom_friction[g] = (1.0, 0.005, 0.0001)
        elif part == 'chosen':
            if contact_mod is None:
                raise ValueError('assistive_mujoco.core.contact not found')
            contact_mod.apply(model, pair_geoms)
        elif part.startswith('tc'):      # solref time constant on the pair geoms (refsafe off when < 2 dt)
            tc = float(part[2:])
            for g in pair_geoms:
                model.geom_solref[g, 0] = tc
            if tc < 2 * model.opt.timestep:
                model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_REFSAFE
        elif part.startswith('dr'):      # solref damping ratio
            for g in pair_geoms:
                model.geom_solref[g, 1] = float(part[2:])
        elif part.startswith('imp'):     # solimp dmin = dmax
            v = float(part[3:])
            for g in pair_geoms:
                model.geom_solimp[g, 0] = v
                model.geom_solimp[g, 1] = v
        elif part.startswith('fric'):    # sliding friction of robot, tool and human geoms (MuJoCo takes the larger)
            v = float(part[4:])
            for g in pair_geoms:
                model.geom_friction[g, 0] = v
        elif part.startswith(('hkv', 'rkv')):   # servo diagnostics: handled by servo_factors / after_reset
            pass
        elif part == 'hlock':            # human right arm locked: armature 1e6 on its joints
            for a in geoms[2] if len(geoms) > 2 else ():
                model.dof_armature[a] = 1e6
        elif part == 'nomulticcd':       # multi-contact CCD off (on in MuJoCo 3.17): mesh and cylinder pairs give one
            # contact; primitive colliders such as box-capsule still give up to 2 (run 3, pairs part)
            model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MULTICCD
        elif part == 'elliptic':
            model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        else:
            raise ValueError('unknown variant part %r' % part)


def _env_geoms(env):
    return env.robot_geoms + env.tool_geoms, env.human_geoms, list(env.human_dofadr)


def servo_factors(variant):
    """Diagnostic, not contact settings: 'hkv<f>' / 'rkv<f>' multiply kv and kp of the human's / robot's servos
    by f after every refresh_servo_damping (same velocity target, stiffer servo)."""
    fh = fr = 1.0
    for part in variant.split('+'):
        if part.startswith('hkv'):
            fh = float(part[3:])
        elif part.startswith('rkv'):
            fr = float(part[3:])
    return fh, fr


def wrap_servos(env, variant):
    fh, fr = servo_factors(variant)
    if (fh, fr) == (1.0, 1.0) or getattr(env, '_card81_servo_wrapped', False):
        return
    if env.servo_rule != 'independent':
        raise SystemExit("variant %r scales card #85's servo gains: run with --servo-rule independent" % variant)
    orig = env.refresh_servo_damping

    def refresh():
        orig()
        m = env.sim.model
        for ids, f in ((env.human_actuators, fh), (env.robot_actuators, fr)):
            ids = np.asarray(ids, dtype=int)
            m.actuator_gainprm[ids, 0] *= f
            m.actuator_biasprm[ids, 1] *= f
            m.actuator_biasprm[ids, 2] *= f
    env.refresh_servo_damping = refresh
    env._card81_servo_wrapped = True


def after_reset(env, variant):
    """Apply the variant to the current simulator's model (once per simulator) and record substep forces.
    Contact settings do not change the reset (poses, IK and clearance use geometry only); the reset's final
    mj_forward is repeated so contacts and forces belong to the variant."""
    sim = env.sim
    if getattr(sim, '_card81_variant', None) is None:
        apply_variant(sim.model, variant, _env_geoms(env))
        sim._card81_variant = variant
    wrap_servos(env, variant)
    env.refresh_servo_damping()
    sim.forward()
    sim._card81_substeps = []
    sim.on_substep = lambda: sim._card81_substeps.append(human_force_parts(env))


# --------------------------------------------------------------------------- forces on the human
def human_force_parts(env):
    """Normal force on the human from the current data.contact / efc_force, by source, plus the force the
    end effector exerts on the tool (|cfrc_int| linear part of the tool body)."""
    m, d = env.sim.model, env.sim.data
    human = set(env.human_geoms)
    tool = set(env.tool_geoms)
    robot = set(env.robot_geoms)
    out = dict(total=0.0, tool=0.0, robot=0.0, n=0, by_body={}, pairs=Counter(), min_dist=float('nan'))
    f6 = np.zeros(6)
    dists = []
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 in human:
            other = g2
        elif g2 in human:
            other = g1
        else:
            continue
        if (other not in tool and other not in robot) or c.efc_address < 0:
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        f = float(f6[0])
        out['total'] += f
        out['n'] += 1
        out['pairs'][(g1, g2)] += 1
        dists.append(float(c.dist))
        if other in tool:
            out['tool'] += f
            key = 'tool'
        else:
            out['robot'] += f
            key = m.body(int(m.geom_bodyid[other])).name.replace(env.robot.prefix, '')
        out['by_body'][key] = out['by_body'].get(key, 0.0) + f
    if dists:
        out['min_dist'] = min(dists)
    mujoco.mj_rnePostConstraint(m, d)
    out['weld_force'] = float(np.linalg.norm(d.cfrc_int[env.tool_body, 3:6]))
    return out


def open_new(out, name):
    path = os.path.join(out, name)
    if os.path.exists(path):
        raise SystemExit('%s exists; use a new --out folder' % path)
    return open(path, 'w', newline='')


def check_forces(out, variant, seeds=range(100), steps=200, prefix='forces', refs=None):
    env = ScratchItchJacoEnv()
    head = ['seed', 'gender', 'impairment', 'limit_scale', 'strength', 'init_human_clearance', 'peak_env_read_10_steps',
            'peak_env_read', 'peak_last_substep', 'peak_any_substep', 'peak_first_substep_step1', 'peak_env_tool_force',
            'steps_with_contact_on_human', 'max_contacts_on_human', 'max_contacts_per_pair', 'peak_weld_force',
            'unstable', 'episode_seconds']
    shead = ['seed', 'step', 'env_force_on_human', 'env_tool_force', 'last_substep_force', 'max_substep_force',
             'substep_forces', 'n_contacts_env', 'max_contacts_per_pair', 'min_dist_env', 'max_weld_force',
             'by_source_max_substep']
    with open_new(out, '%s_%s.csv' % (prefix, variant)) as fh, open_new(out, '%s_steps_%s.csv' % (prefix, variant)) as sh:
        w = csv.writer(fh)
        w.writerow(head)
        sw = csv.writer(sh)
        sw.writerow(shead)
        for s in seeds:
            t0 = time.time()
            if refs is None:
                _, info = env.reset(seed=s)
            else:
                reset_like_upstream(env, refs[s])
                info = dict(gender=env.gender, impairment=env.impairment, limit_scale=env.human_draws['limit_scale'],
                            strength=env.human_draws['strength'],
                            human_clearance=env.sim.min_distance(env.robot_geoms + env.tool_geoms, env.human_geoms, 1.0))
            after_reset(env, variant)
            actions = np.random.RandomState(s).uniform(-1, 1, size=(steps, 7)).astype(np.float32)
            p10 = pk = ptool = plast = pany = pfirst = pweld = 0.0
            nmax = ppair = contact = unstable = 0
            try:
                for k in range(steps):
                    env.sim._card81_substeps = []
                    _, _, _, _, step_info = env.step(actions[k])
                    f_env = float(step_info['total_force_on_human'])
                    subs = env.sim._card81_substeps
                    if len(subs) != env.N_SUBSTEPS:
                        raise SystemExit('expected %d substeps, got %d' % (env.N_SUBSTEPS, len(subs)))
                    tot = [x['total'] for x in subs]
                    endp = human_force_parts(env)
                    pk = max(pk, f_env)
                    ptool = max(ptool, float(env.tool_force))
                    plast = max(plast, tot[-1])
                    pany = max(pany, max(tot))
                    wmax = max(x['weld_force'] for x in subs)
                    pweld = max(pweld, wmax)
                    if k == 0:
                        pfirst = tot[0]
                    nmax = max(nmax, endp['n'], max(x['n'] for x in subs))
                    pp = max([max(x['pairs'].values()) for x in subs + [endp] if x['pairs']] or [0])
                    ppair = max(ppair, pp)
                    contact += int(f_env > 0)
                    if k < 10:
                        p10 = pk
                    if f_env > 0 or max(tot) > 0:
                        i = int(np.argmax(tot))
                        sw.writerow([s, k + 1, '%.4f' % f_env, '%.4f' % env.tool_force, '%.4f' % tot[-1], '%.4f' % max(tot),
                                     ' '.join('%.4f' % x for x in tot), endp['n'], pp, '%.5f' % endp['min_dist'],
                                     '%.4f' % wmax, json.dumps({kk: round(v, 4) for kk, v in subs[i]['by_body'].items()})])
            except SimulationUnstable:
                unstable = 1
            w.writerow([s, info['gender'], info['impairment'], '%.4f' % info['limit_scale'], '%.4f' % info['strength'],
                        '%.4f' % info['human_clearance'], '%.3f' % p10, '%.3f' % pk, '%.3f' % plast, '%.3f' % pany,
                        '%.3f' % pfirst, '%.3f' % ptool, contact, nmax, ppair, '%.3f' % pweld, unstable,
                        '%.2f' % (time.time() - t0)])
            fh.flush()
            sh.flush()
    env.close()
    if refs is None:
        summarize_forces(out, variant)
    else:
        summarize_replay(out, variant)


def geom_type_name(m, g):
    return mujoco.mjtGeom(int(m.geom_type[g])).name.replace('mjGEOM_', '').lower()


def check_pairs(out, variant, seeds=range(100), steps=200):
    """Contacts per geom pair on the human by geom type: the forces protocol (random actions, every substep), counting
    for each robot/tool-human geom pair in contact how many contacts MuJoCo made for it. Shows which colliders give
    more than one contact with and without multi-contact CCD (review finding 3)."""
    env = ScratchItchJacoEnv()
    hist = Counter()        # (robot/tool geom type, human geom type, contacts in the pair) -> pair-substeps
    multi = Counter()       # (robot/tool geom, human geom) with 2 or more contacts -> pair-substeps
    for s in seeds:
        env.reset(seed=s)
        after_reset(env, variant)
        m = env.sim.model          # one model per gender
        human = set(env.human_geoms)
        actions = np.random.RandomState(s).uniform(-1, 1, size=(steps, 7)).astype(np.float32)
        try:
            for k in range(steps):
                env.sim._card81_substeps = []
                env.step(actions[k])
                for sub in env.sim._card81_substeps:
                    for (g1, g2), cnt in sub['pairs'].items():
                        hg, og = (g1, g2) if g1 in human else (g2, g1)
                        hist[(geom_type_name(m, og), geom_type_name(m, hg), cnt)] += 1
                        if cnt >= 2:
                            multi[(m.geom(og).name or m.body(int(m.geom_bodyid[og])).name,
                                   m.geom(hg).name or m.body(int(m.geom_bodyid[hg])).name)] += 1
        except SimulationUnstable:
            pass
    env.close()
    lines = ['# contacts per robot/tool-human geom pair, variant %s; %d seeds x %d random steps, every substep'
             % (variant, len(seeds), steps),
             '# robot/tool geom type, human geom type, contacts in the pair: pair-substeps']
    for key in sorted(hist):
        lines.append('%s - %s, %d contact(s): %d' % (key + (hist[key],)))
    lines.append('# pairs with 2 or more contacts (geom or body names): pair-substeps')
    for key, c in multi.most_common():
        lines.append('%s - %s: %d' % (key + (c,)))
    with open_new(out, 'pairs_%s.txt' % variant) as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def check_replay(out, variant, seeds=range(20)):
    check_forces(out, variant, seeds=seeds, prefix='replay', refs=reference_resets())


def summarize_replay(out, variant):
    with open_text(os.path.join(out, 'replay_%s.csv' % variant)) as f:
        rows = list(csv.DictReader(f))
    with open_text(os.path.join(out, 'replay_steps_%s.csv' % variant)) as f:
        psteps = list(csv.DictReader(f))
    up, usteps = {}, None
    if upstream_file('up_forces.csv'):
        with open_text(upstream_file('up_forces.csv')) as f:
            up = {r['seed']: r for r in csv.DictReader(f)}
    if upstream_file('up_forces_steps.csv'):
        with open_text(upstream_file('up_forces_steps.csv')) as f:
            usteps = list(csv.DictReader(f))
    lines = ['# random actions (RandomState(s)) from upstream reset states, port variant %s / upstream; per seed:' % variant,
             '# peak env read, peak any substep, steps with force in any substep / substeps with force (matched rule, '
             'from the step CSVs; run 3 printed the env-read counts here, which differ between the simulators), peak tool '
             'force (env read); start clearance of the port robot from the person']
    tot = dict(pe=[], ue=[], ps=[], us=[], pc=[0, 0], uc=[0, 0])
    for r in rows:
        u = up.get(r['seed'])
        g = lambda d, k: float(d[k]) if d else float('nan')
        pm = matched_counts([x for x in psteps if x['seed'] == r['seed']])
        um = matched_counts([x for x in usteps if x['seed'] == r['seed']]) if usteps is not None and u else None
        lines.append('seed %s: %.2f / %.2f N; %.2f / %.2f N; %d / %s steps, %d / %s substeps; tool %.2f / %.2f N; '
                     'clearance %s m' % (
                         r['seed'], g(r, 'peak_env_read'), g(u, 'peak_env_read'), g(r, 'peak_any_substep'),
                         g(u, 'peak_any_substep'), pm[0], um[0] if um else '-', pm[2], um[2] if um else '-',
                         g(r, 'peak_env_tool_force'), g(u, 'peak_env_tool_force'), r['init_human_clearance']))
        if um:
            tot['pc'] = [tot['pc'][0] + pm[0], tot['pc'][1] + pm[2]]
            tot['uc'] = [tot['uc'][0] + um[0], tot['uc'][1] + um[2]]
        if u:
            tot['pe'].append(g(r, 'peak_env_read'))
            tot['ue'].append(g(u, 'peak_env_read'))
            tot['ps'].append(g(r, 'peak_any_substep'))
            tot['us'].append(g(u, 'peak_any_substep'))
    if tot['pe']:
        both = [(a, b) for a, b in zip(tot['ps'], tot['us']) if a > 0 and b > 0]
        lines.append('all: max peak env read %.2f / %.2f N; max peak any substep %.2f / %.2f N; seeds with contact %d / %d; '
                     'seeds with contact in both %d, median ratio of their substep peaks port/upstream %s' % (
                         max(tot['pe']), max(tot['ue']), max(tot['ps']), max(tot['us']),
                         sum(1 for x in tot['ps'] if x > 0), sum(1 for x in tot['us'] if x > 0), len(both),
                         ('%.2f' % np.median([a / b for a, b in both])) if both else 'n/a'))
        if usteps is not None:
            lines.append('all, matched rule: steps with force in any substep %d / %d; substeps with force %d / %d' % (
                tot['pc'][0], tot['uc'][0], tot['pc'][1], tot['uc'][1]))
    with open(os.path.join(out, 'replay_summary_%s.txt' % variant), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def matched_counts(steps, th=0.0):
    """Contact counts with one rule in both simulators (card #81 run 4, Codex review round 2, finding 1), from a step CSV
    of this tool or of upstream_contact.py: both record the force of each of the 5 physics substeps, read after the
    substep's solve, to 4 decimals. Returns (steps with force > th in any substep, steps with force > th in the last
    substep, substeps with force > th, seeds with force > th in any substep). The per-seed steps_with_contact_on_human
    column counts the env's own read instead, which is mj_forward after the step here and the last substep upstream."""
    subs = [(r['seed'], [float(x) for x in r['substep_forces'].split()]) for r in steps]
    return (sum(1 for _, x in subs if max(x) > th), sum(1 for _, x in subs if x[-1] > th),
            sum(sum(1 for v in x if v > th) for _, x in subs), len(set(sd for sd, x in subs if max(x) > th)))


def _stats(vals):
    v = np.asarray(vals, dtype=np.float64)
    return 'max %.2f N, median %.2f N, 90th percentile %.2f N' % (v.max(), np.median(v), np.percentile(v, 90))


def summarize_forces(out, variant):
    with open_text(os.path.join(out, 'forces_%s.csv' % variant)) as f:
        rows = list(csv.DictReader(f))
    with open_text(os.path.join(out, 'forces_steps_%s.csv' % variant)) as f:
        steps = list(csv.DictReader(f))
    col = lambda k: [float(r[k]) for r in rows]
    near = [r for r in rows if float(r['init_human_clearance']) < 0.05]
    lines = ['# MuJoCo port, variant %s, %d seeds x 200 random steps (RandomState(s) actions, as card #84)' % (variant, len(rows)),
             'env read (mj_forward after the step), peak per seed: ' + _stats(col('peak_env_read')),
             '  first 10 steps: max %.2f N' % max(col('peak_env_read_10_steps')),
             'last substep (as upstream reads), peak per seed: ' + _stats(col('peak_last_substep')),
             'any substep, peak per seed: ' + _stats(col('peak_any_substep')),
             'first physics substep of step 1 (after the first action, not the reset state), max over seeds: %.2f N'
             % max(col('peak_first_substep_step1')),
             'contact counts matched with upstream (substep forces, > 0 / > 0.1 N): steps with force in any substep '
             '%d / %d; in the last substep %d / %d; substeps with force %d / %d; seeds with force in any substep %d / %d'
             % tuple(v for pair in zip(matched_counts(steps), matched_counts(steps, 0.1)) for v in pair),
             'env read > 0 (mj_forward after the step; upstream counts its last substep, so not comparable): seeds %d, '
             'steps %d; seeds over 1000 N %d; unstable %d' % (
                 sum(1 for r in rows if int(r['steps_with_contact_on_human']) > 0),
                 sum(int(r['steps_with_contact_on_human']) for r in rows),
                 sum(1 for r in rows if float(r['peak_any_substep']) > 1000), sum(int(r['unstable']) for r in rows)),
             'peak tool force (all contacts of the tool, env read): %.2f N' % max(col('peak_env_tool_force')),
             'contacts on the human at once: max %d; contacts per geom pair: max %d' % (
                 max(int(r['max_contacts_on_human']) for r in rows), max(int(r['max_contacts_per_pair']) for r in rows)),
             'force end effector -> tool (weld), any substep: max %.2f N (upstream: fixed constraint limited to 500 N)' % max(col('peak_weld_force')),
             'seeds starting with the whole robot < 5 cm from the person: %d; their peak (env read) max %.2f N' % (
                 len(near), max([float(r['peak_env_read']) for r in near] or [0.0]))]
    src = {}
    for r in steps:
        for k, v in json.loads(r['by_source_max_substep']).items():
            if v > 0:
                src.setdefault(k, []).append(v)
    if src:
        lines.append('contact steps by source (substep with the largest force): ' + '; '.join(
            '%s %d steps, max %.2f N' % (k, len(v), max(v)) for k, v in sorted(src.items(), key=lambda kv: -len(kv[1]))))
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


def limb_frame(env):
    _, quat = env.sim.body_pose(env.limb)
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, quat)
    return rot.reshape(3, 3)


def surface_normal(env):
    """Outward normal of the limb capsule at the target (world frame), as card #84's touch."""
    n_local = np.array([env.target_on_arm[0], env.target_on_arm[1], 0.0])
    return limb_frame(env) @ (n_local / np.linalg.norm(n_local))


# --------------------------------------------------------------------------- touch (replay of upstream's actions)
def check_touch(out, variant, seeds=range(10)):
    refs = reference_resets()
    path = upstream_file('up_touch.csv')
    if path is None:
        raise SystemExit('needs upstream_contact.py touch output (--upstream)')
    with open_text(path) as f:
        up = list(csv.DictReader(f))
    env = ScratchItchJacoEnv()
    head = ['seed', 'phase', 'step', 'env_force_on_human', 'env_tool_force', 'last_substep_force', 'max_substep_force',
            'substep_forces', 'n_contacts_env', 'max_contacts_per_pair', 'max_weld_force', 'depth_along_normal_m',
            'max_abs_q_minus_upstream', 'up_env_force_on_human', 'up_max_substep_force', 'up_depth_along_normal_m']
    with open_new(out, 'touch_%s.csv' % variant) as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for s in seeds:
            rows = [r for r in up if int(r['seed']) == s]
            reset_like_upstream(env, refs[s])
            after_reset(env, variant)
            n = surface_normal(env)
            for r in rows:
                a = np.array([float(x) for x in r['action'].split()], dtype=np.float32)
                env.sim._card81_substeps = []
                env.step(a)
                subs = env.sim._card81_substeps
                tot = [x['total'] for x in subs]
                endp = human_force_parts(env)
                tool1, _ = env.sim.site_pose(env.tool_tip_site)
                q_up = np.array([float(x) for x in r['q_after'].split()])
                dq = np.abs((env.robot_joint_angles() - q_up + np.pi) % (2 * np.pi) - np.pi).max()
                pp = max([max(x['pairs'].values()) for x in subs + [endp] if x['pairs']] or [0])
                w.writerow([s, r['phase'], r['step'], '%.6g' % env.total_force_on_human, '%.6g' % env.tool_force,
                            '%.6g' % tot[-1], '%.6g' % max(tot), ' '.join('%.5g' % x for x in tot), endp['n'], pp,
                            '%.6g' % max(x['weld_force'] for x in subs),
                            '%.6g' % (-(tool1 - env.target_pos) @ n), '%.4g' % dq,
                            r['env_force_on_human'], r['max_substep_force'], r['depth_along_normal_m']])
    env.close()
    summarize_touch(out, variant)


def summarize_touch(out, variant):
    with open_text(os.path.join(out, 'touch_%s.csv' % variant)) as f:
        rows = list(csv.DictReader(f))
    lines = ['# card #84 touch: upstream actions replayed in the port from upstream reset states, variant %s' % variant,
             '# per seed: port / upstream. hold = mean of the 20 hold steps (env read). Steps with force: in any physics '
             'substep and in the last substep, the same rule in both (run 4; upstream_contact.py writes upstream\'s env '
             'read, which is its last substep, as up_env_force_on_human; run 3 printed the env reads here, and the '
             'port\'s is mj_forward after the step)']
    tot = [0, 0, 0, 0]
    for s in sorted(set(int(r['seed']) for r in rows)):
        rs = [r for r in rows if int(r['seed']) == s]
        g = lambda k: [float(r[k]) for r in rs]
        hold = [r for r in rs if r['phase'] == 'hold']
        cnt = [sum(1 for x in g(k) if x > 0) for k in ('max_substep_force', 'up_max_substep_force', 'last_substep_force',
                                                        'up_env_force_on_human')]
        tot = [a + b for a, b in zip(tot, cnt)]
        lines.append('seed %d: peak env read %.2f / %.2f N; peak substep %.2f / %.2f N; hold %.2f / %.2f N; '
                     'deepest tool tip %.4f / %.4f m; steps with force in any substep %d / %d, in the last substep '
                     '%d / %d; joint angles differ up to %.3f rad' % (
                         s, max(g('env_force_on_human')), max(g('up_env_force_on_human')), max(g('max_substep_force')),
                         max(g('up_max_substep_force')), np.mean([float(r['env_force_on_human']) for r in hold]),
                         np.mean([float(r['up_env_force_on_human']) for r in hold]), max(g('depth_along_normal_m')),
                         max(g('up_depth_along_normal_m')), cnt[0], cnt[1], cnt[2], cnt[3],
                         max(g('max_abs_q_minus_upstream'))))
    pk = [max(float(r['max_substep_force']) for r in rows if int(r['seed']) == s) for s in sorted(set(int(r['seed']) for r in rows))]
    upk = [max(float(r['up_max_substep_force']) for r in rows if int(r['seed']) == s) for s in sorted(set(int(r['seed']) for r in rows))]
    lines.append('all seeds: peak substep force %.2f / %.2f N; median over seeds of the peak %.2f / %.2f N; '
                 'median ratio port/upstream %.2f' % (max(pk), max(upk), np.median(pk), np.median(upk),
                                                     np.median([a / b for a, b in zip(pk, upk) if b > 0])))
    lines.append('all seeds, steps with force in any substep %d / %d, in the last substep %d / %d' % tuple(tot))
    with open(os.path.join(out, 'touch_summary_%s.txt' % variant), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


# --------------------------------------------------------------------------- probe
class ProbeEnv(ScratchItchJacoEnv):
    """ScratchItchJaco plus two free probe bodies far from the scene: a copy of the tool and of Jaco link 6."""

    @classmethod
    def build_model(cls, gender):
        robot = cls.robot_class()
        spec = scene.new_world(cls.TIME_STEP, (0, 0, cls.GRAVITY), name='card81_probe_%s' % gender)
        scene.add_floor(spec)
        spec.worldbody.add_light(pos=[0, -1, 3], dir=[0, 0.3, -1], diffuse=[0.8, 0.8, 0.8])
        scene.attach_asset(spec, 'wheelchair/wheelchair.xml', 'furniture/', WHEELCHAIR_POS)
        human_mod.add_human(spec, gender, RIGHT_ARM_JOINTS)
        base_pos, base_quat = cls.robot_base_pose(robot)
        robot.add_to_scene(spec, cls.task_name, base_pos, base_quat)
        scratcher.attach_to_robot(spec, robot, cls.task_name)
        target = spec.worldbody.add_body(name=si.TARGET_BODY, mocap=True)
        target.add_geom(name='target', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], rgba=[0, 1, 1, 1],
                        contype=0, conaffinity=0, group=1)
        # probe 1: the tool
        scene.attach_asset(spec, scratcher.ASSET, 'probe_tool/', pos=(5, 5, 1))   # a child of the world
        pt = spec.body('probe_tool/scratcher')
        pt.add_freejoint()
        pt.gravcomp = 1.0
        pt.explicitinertial = True        # upstream's mass properties (TOOL_*), not the geoms'
        pt.mass = TOOL_MASS
        pt.ipos = list(TOOL_COM)
        pt.iquat = [1, 0, 0, 0]
        pt.inertia = list(TOOL_INERTIA)
        # probe 2: link 6 (the robot's collision mesh, URDF mass and inertia)
        mesh = [m_.name for m_ in spec.meshes if m_.name.endswith('wrist_spherical_2')][0]
        p6 = spec.worldbody.add_body(name='probe_link6', pos=[-5, 5, 1])
        p6.add_freejoint()
        p6.explicitinertial = True
        p6.mass = LINK6_MASS
        p6.ipos = list(LINK6_COM)
        p6.iquat = [1, 0, 0, 0]
        p6.inertia = list(LINK6_INERTIA)
        p6.gravcomp = 1.0
        p6.add_geom(name='probe_link6_collision', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, density=0)
        model = spec.compile()
        if contact_mod is not None:
            contact_mod.apply(model)      # as ScratchItchEnv.build_model; the probes get the robot's settings
        return model


def _rot_x_to(xdir, zref):
    x = xdir / np.linalg.norm(xdir)
    y = np.cross(zref, x)
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])


def _mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).flatten())
    return q


def check_probe(out, variant, **_):
    refs = reference_resets()
    env = ProbeEnv()
    reset_like_upstream(env, refs[0])
    m, d = env.sim.model, env.sim.data
    B = mujoco.mjtObj.mjOBJ_BODY
    bodies = {'tool': mujoco.mj_name2id(m, B, 'probe_tool/scratcher'), 'link6': mujoco.mj_name2id(m, B, 'probe_link6')}
    pgeoms = {k: geoms_of_bodies(m, [b]) for k, b in bodies.items()}
    # the probes stand in for the robot and tool: a variant changes their geoms as it changes the robot's
    apply_variant(m, variant, (env.robot_geoms + env.tool_geoms + pgeoms['tool'] + pgeoms['link6'], env.human_geoms,
                               list(env.human_dofadr)))
    for g in env.robot_geoms + env.tool_geoms:      # the mounted robot and tool collide with nothing
        m.geom_contype[g] = 0
        m.geom_conaffinity[g] = 0
    P = env.target_pos.copy()
    n = surface_normal(env)
    zref = limb_frame(env)[:, 2]
    R_tool = _rot_x_to(-n, zref)
    y6 = zref - (zref @ n) * n
    y6 /= np.linalg.norm(y6)
    R6 = np.column_stack([-n, y6, np.cross(-n, y6)])
    far = {'tool': np.array([5.0, 5.0, 1.0]), 'link6': np.array([-5.0, 5.0, 1.0])}
    qadr = {k: m.jnt_qposadr[m.body_jntadr[b]] for k, b in bodies.items()}
    vadr = {k: m.jnt_dofadr[m.body_jntadr[b]] for k, b in bodies.items()}
    quats = {'tool': _mat2quat(R_tool), 'link6': _mat2quat(R6)}
    frame = {'tool': lambda s: P + n * s - R_tool @ np.array([0.075, 0.0, 0.0]),
             'link6': lambda s: P + n * (0.12 + s) - 0.05 * y6}
    human = set(env.human_geoms)

    # the point upstream pushes at and reports positions of: its base inertial frame (tool: the handle centre,
    # the body frame origin here; link 6: the centre of mass)
    ref_local = {'tool': np.zeros(3), 'link6': m.body_ipos[bodies['link6']].copy()}

    def ref_at(name, s):
        R = R_tool if name == 'tool' else R6
        return frame[name](s) + R @ ref_local[name]

    def ref_now(name):
        b = bodies[name]
        return d.xpos[b] + d.xmat[b].reshape(3, 3) @ ref_local[name]

    def push(name):
        """Constant PUSH along -n at the reference point: force, plus its torque about the centre of mass."""
        b = bodies[name]
        F = -n * PUSH
        d.xfrc_applied[b, :3] = F
        d.xfrc_applied[b, 3:] = np.cross(ref_now(name) - d.xipos[b], F)

    def place(name, s, v):
        for k in bodies:
            a, b = qadr[k], vadr[k]
            if k == name:
                d.qpos[a:a + 3] = frame[k](s)
                d.qpos[a + 3:a + 7] = quats[k]
                d.qvel[b:b + 3] = -n * v
            else:
                d.qpos[a:a + 3] = far[k]
                d.qpos[a + 3:a + 7] = (1, 0, 0, 0)
                d.qvel[b:b + 3] = 0
            d.qvel[b + 3:b + 6] = 0

    def dist(name):
        mujoco.mj_kinematics(m, d)
        return env.sim.min_distance(pgeoms[name], env.human_geoms, 0.2)

    def touch_offset(name):
        hi = 0.05
        place(name, hi, 0.0)
        if dist(name) <= 0:
            raise SystemExit('%s touches at the start' % name)
        lo = hi
        while dist(name) > 0:
            lo -= 0.001
            place(name, lo, 0.0)
        a, b = lo, lo + 0.001
        for _ in range(40):
            mid = 0.5 * (a + b)
            place(name, mid, 0.0)
            if dist(name) > 0:
                b = mid
            else:
                a = mid
        return b

    arm_qadr = list(env.human_qadr)
    place('tool', 0.05, 0.0)
    mujoco.mj_forward(m, d)
    saved = (d.qpos.copy(), d.qvel.copy(), d.act.copy(), d.ctrl.copy(), d.time, d.qacc_warmstart.copy())
    q_arm0 = d.qpos[arm_qadr].copy()
    meta = {'variant': variant, 'target_pos': P.tolist(), 'normal': n.tolist(), 'tool_quat_wxyz': quats['tool'].tolist(),
            'link6_quat_wxyz': quats['link6'].tolist(),
            'tool_mass_com_inertia': [float(m.body_mass[bodies['tool']])] + m.body_ipos[bodies['tool']].tolist()
            + m.body_inertia[bodies['tool']].tolist(),
            'link6_mass_com_inertia': [float(m.body_mass[bodies['link6']])] + m.body_ipos[bodies['link6']].tolist()
            + m.body_inertia[bodies['link6']].tolist()}
    for k in bodies:
        meta['touch_offset_' + k] = touch_offset(k)
    armature0 = m.dof_armature.copy()
    local = np.array(env.target_on_arm)
    with open_new(out, 'probe_%s.csv' % variant) as fh:
        w = csv.writer(fh)
        w.writerow(['sim', 'probe', 'arm', 'mode', 'speed', 'depth', 'step', 'phase', 'depth_cmd', 'vel_cmd',
                    'force_on_human', 'force_on_limb', 'n_contacts', 'n_positive', 'min_dist', 'human_bodies',
                    'limb_point_moved_m', 'arm_q_moved_rad', 'com_past_touch_m'])
        for arm_mode in ('live', 'locked'):
            m.dof_armature[:] = armature0
            if arm_mode == 'locked':
                for a in env.human_dofadr:
                    m.dof_armature[a] = 1e6
            for name in ('tool', 'link6'):
                s0 = meta['touch_offset_' + name]
                body = bodies[name]
                for mode in ('prescribed', 'free'):
                    for v in SPEEDS:
                        for depth in (DEPTHS if mode == 'prescribed' else (0.0,)):
                            d.qpos[:], d.qvel[:], d.act[:], d.ctrl[:] = saved[0], saved[1], saved[2], saved[3]
                            d.time = saved[4]
                            d.qacc_warmstart[:] = saved[5]
                            d.xfrc_applied[:] = 0
                            if mode == 'prescribed':
                                plan = schedule(v, depth, m.opt.timestep)
                            else:
                                place(name, s0 + GAP0, v)
                                plan = [('free', float('nan'), float('nan'))] * FREE_STEPS
                            ref_touch = ref_at(name, s0)
                            for k, (phase, dep, vel) in enumerate(plan, start=1):
                                if mode == 'prescribed':
                                    place(name, s0 - dep, vel)
                                else:
                                    mujoco.mj_kinematics(m, d)     # positions of the state the step starts from
                                    push(name)
                                env.sim.physics_step()      # mj_step with the env's servo rule (card #102)
                                ftot = flimb = 0.0
                                nc = npos = 0
                                dists, hb = [], set()
                                f6 = np.zeros(6)
                                for i in range(d.ncon):
                                    c = d.contact[i]
                                    g1, g2 = int(c.geom1), int(c.geom2)
                                    if g1 in pgeoms[name] and g2 in human:
                                        hg = g2
                                    elif g2 in pgeoms[name] and g1 in human:
                                        hg = g1
                                    else:
                                        continue
                                    if c.efc_address < 0:
                                        continue
                                    mujoco.mj_contactForce(m, d, i, f6)
                                    ftot += f6[0]
                                    nc += 1
                                    npos += int(f6[0] > 0)
                                    dists.append(c.dist)
                                    hb.add(m.body(int(m.geom_bodyid[hg])).name)
                                    if m.geom_bodyid[hg] == env.limb:
                                        flimb += f6[0]
                                # positions after the step, as upstream reads them after stepSimulation (mj_step
                                # leaves xpos at the state it started from); contacts above are the step's own
                                mujoco.mj_kinematics(m, d)
                                Rl = limb_frame(env)
                                Pnow = d.xpos[env.limb] + Rl @ local
                                w.writerow(['port', name, arm_mode, mode, v, depth, k, phase, '%.5f' % dep, '%.4f' % vel,
                                            '%.5f' % ftot, '%.5f' % flimb, nc, npos,
                                            '%.6f' % (min(dists) if dists else float('nan')), ' '.join(sorted(hb)),
                                            '%.6f' % np.linalg.norm(Pnow - P),
                                            '%.6f' % np.abs(d.qpos[arm_qadr] - q_arm0).max(),
                                            '%.6f' % ((ref_now(name) - ref_touch) @ -n)])
                            d.xfrc_applied[:] = 0
    m.dof_armature[:] = armature0
    with open(os.path.join(out, 'probe_meta_%s.json' % variant), 'w') as f:
        json.dump(meta, f, indent=1)
    env.close()
    summarize_probe(out, variant)


def summarize_probe(out, variant):
    with open_text(os.path.join(out, 'probe_%s.csv' % variant)) as f:
        rows = list(csv.DictReader(f))
    up = []
    if upstream_file('up_probe.csv'):
        with open_text(upstream_file('up_probe.csv')) as f:
            up = list(csv.DictReader(f))
    key = lambda r: (r['probe'], r['arm'], r['mode'], r['speed'], r['depth'])
    keys = sorted(set(key(r) for r in rows), key=lambda k: (k[2], k[0], k[1], float(k[3]), float(k[4])))
    f = lambda rs, ph=None: [float(r['force_on_human']) for r in rs if ph is None or r['phase'] in ph]
    lines = ['# probe, port variant %s / upstream' % variant,
             '# prescribed: peak = largest force before the hold ends; hold = mean over the last 10 of 25 hold steps;'
             ' impulse = sum of force x dt over approach and hold',
             '# free: the first 10 steps (0.2 s) are the impact: largest force, impulse (sum of force x dt), deepest point'
             ' (reference point past first touch along -n, m; the reference point is where upstream pushes and reads'
             ' positions: the tool\'s handle centre, link 6\'s centre of mass); then the mean force and depth over the last'
             ' 10 of 50 steps (push 2 N; link 6 rolls off the round arm in both simulators, so its last steps are not a'
             ' resting contact); arm moved = largest movement of the arm\'s touched point over the 50 steps (1 s), m',
             '# contacts = most contacts at once']
    for k in keys:
        a = [r for r in rows if key(r) == k]
        b = [r for r in up if key(r) == k]
        dt = 0.02
        if k[2] == 'prescribed':
            stat = lambda rs: (max(f(rs, ('approach', 'hold'))), float(np.mean(f(rs, ('hold',))[-10:])),
                               sum(f(rs, ('approach', 'hold'))) * dt, max(int(r['n_contacts']) for r in rs))
            fmt = '%s %s %s v %s D %s | peak %.2f / %.2f N; hold %.3f / %.3f N; impulse %.4f / %.4f N s; contacts %d / %d'
        else:
            depth = lambda rs: [float(r['com_past_touch_m']) for r in rs]
            stat = lambda rs: (max(f(rs)[:10]), sum(f(rs)[:10]) * dt, max(depth(rs)[:10]), float(np.mean(f(rs)[-10:])),
                               float(np.mean(depth(rs)[-10:])), max(int(r['n_contacts']) for r in rs[:10]),
                               max(float(r['limb_point_moved_m']) for r in rs))
            fmt = ('%s %s %s v %s | impact peak %.2f / %.2f N; impulse %.4f / %.4f N s; deepest %.4f / %.4f m; '
                   'last 10 steps: force %.3f / %.3f N, depth %.4f / %.4f m; contacts %d / %d; arm moved %.5f / %.5f m')
        sa = stat(a)
        sb = stat(b) if b else (float('nan'),) * len(sa)
        vals = [x for pair in zip(sa, sb) for x in pair]
        hdr = (k[0], k[1], k[2], k[3]) + ((k[4],) if k[2] == 'prescribed' else ())
        lines.append(fmt % (hdr + tuple(vals)))
    with open(os.path.join(out, 'probe_summary_%s.txt' % variant), 'w') as fo:
        fo.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


CHECKS = dict(forces=check_forces, replay=check_replay, touch=check_touch, probe=check_probe, pairs=check_pairs)


def main():
    global REFERENCE, UPSTREAM
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default='forces')
    ap.add_argument('--variant', default='default', help='comma-separated variants, each run in turn')
    ap.add_argument('--seeds', type=int, default=None, help="number of seeds (default: each part's own)")
    ap.add_argument('--reference', default=REFERENCE, help="card #84's output folder")
    ap.add_argument('--summarize', action='store_true', help='only rewrite the summaries from existing CSVs')
    ap.add_argument('--upstream', default=None, help="upstream_contact.py's output folder(s), comma-separated")
    ap.add_argument('--servo-rule', default='coupled', choices=ScratchItchJacoEnv.SERVO_RULES,
                    help="the env's servo rule (card #102); card #81's runs used 'independent'")
    args = ap.parse_args()
    REFERENCE, UPSTREAM = args.reference, args.upstream
    ScratchItchJacoEnv.SERVO_RULE = args.servo_rule      # every env of this run, the probe's included
    os.makedirs(args.out, exist_ok=True)
    summaries = dict(forces=summarize_forces, replay=summarize_replay, touch=summarize_touch, probe=summarize_probe,
                     pairs=lambda *a: None)
    for variant in args.variant.split(','):
        for name in args.only.split(','):
            if args.summarize:
                summaries[name](args.out, variant)
                continue
            t = time.time()
            print('== %s (%s)' % (name, variant), flush=True)
            kw = {} if args.seeds is None else dict(seeds=range(args.seeds))
            CHECKS[name](args.out, variant, **kw)
            print('== %s (%s) done in %.1f s' % (name, variant, time.time() - t), flush=True)


if __name__ == '__main__':
    main()
