"""Numbers for card #85 (ScratchItchJaco on upstream Assistive Gym physics), MuJoCo port.

    python tools/upstream_physics_checks.py --out runs/2026-12-09-card85/checks [--only masses,inertia,gravity,servo,chatter,forces,resets,speed,response,upstream_forces] [--reference DIR] [--servo-rule independent|coupled]

Card #102: the env's servos default to the 'coupled' rule (Bullet's motors as rows of MuJoCo's solver). This script
runs card #85's 'independent' rule unless --servo-rule coupled is given, so it reproduces card #85's numbers; its
servo, chatter and response checks belong to that rule (tools/servo_checks.py has them for the coupled one).

Writes into --out:
  masses.txt     robot, human and tool masses and gravcomp, port vs upstream's numbers
  inertia.txt    right-arm and tool inertia: port (shapes as solids) vs PyBullet's (link frame, bounding box)
  gravity.txt    hand and end-effector drift over 2 s of zero actions, with and without gravcomp
  servo.csv      each Jaco joint alone, +1 action for 3 steps: MuJoCo vs a one-joint Bullet velocity-motor model
  chatter.txt    servo oscillation within control steps for three ways of choosing kv (30 seeds x 200 steps)
  forces.csv     per seed (0-99): peak force on the human over 10 and 200 random steps, contact steps, peak tool force,
                 sampled at each control step's end; the reset state's force; the same runs sampled after every
                 physics substep (first substep of step 1, its other substeps, later steps, the peak's step and
                 substep); the live human joints' clamps and excursions past their limits (run 4)
  forces_summary.txt
  resets.csv     per seed (0-999): draws, IK success, whole-robot, moving-arm, link 1 and link 2 clearance from the
                 person, force in the reset state, reset time
  resets_summary.txt
  friction.txt   geom frictions, the friction of the reset state's hand-robot contacts, and upstream's per-link
                 friction from card #84's bodies.csv (needs --reference)
  speed.txt      single-process steps per second, random actions incl. resets (same protocol as card #67)
  response.txt   free-space arm response vs upstream (card #84's arm_response.csv, --reference or
                 $ASSISTIVE_UPSTREAM_REFERENCE) for the port, the port with Bullet's robot inertias,
                 and other servo-damping rules, each with its chatter count (10 seeds x 100 steps)
  response_steps.csv  the port's joint angles and speeds beside upstream's, every sequence step
  forces_vs_upstream.txt  the force statistics of forces.csv beside the same statistics of card #84's
                 upstream forces.csv (needs the 'forces' output and --reference)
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
from assistive_mujoco.envs import human_creation as human_mod  # noqa: E402
from assistive_mujoco.envs.human_params import human_params  # noqa: E402
from assistive_mujoco.envs.agents.jaco import KINOVA_ROS_LIMITS  # noqa: E402
from assistive_mujoco.envs.scratch_itch_envs import ScratchItchJacoEnv  # noqa: E402
from assistive_mujoco.envs.agents.tool import Scratcher as scratcher  # noqa: E402


def _w(out, name, lines):
    with open(os.path.join(out, name), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def _draws(impairment='none', gender='male', limit_scale=1.0, strength=1.0):
    return dict(gender=gender, impairment=impairment, limit_scale=limit_scale, strength=strength, tremors=np.zeros(10))


# --------------------------------------------------------------------------- masses
def check_masses(out):
    import xml.etree.ElementTree as ET
    lines = ['# masses (kg) and gravcomp in the compiled ScratchItchJaco model; upstream numbers from fb799c3',
             '# (Jaco URDF inertial masses; human m * fraction from human_creation.py; tool_scratch.urdf 3 x 0.1)']
    urdf = ET.parse(os.path.join(REPO, 'legacy/assistive_gym/envs/assets/jaco/j2s7s300_gym.urdf')).getroot()
    for gender in ('male', 'female'):
        m = ScratchItchJacoEnv.compiled_model(gender)
        lines.append('## %s' % gender)
        for link in urdf.findall('link'):
            mass = link.find('inertial/mass')
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'robot/' + link.get('name'))
            if mass is None or bid < 0:
                continue
            lines.append('robot %-28s urdf %.4f port %.4f gravcomp %g' % (link.get('name'), float(mass.get('value')),
                                                                        m.body_mass[bid], m.body_gravcomp[bid]))
        params = human_params(gender)
        tot = 0.0
        for b in params.bodies:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, human_mod.PREFIX + b.name)
            tot += m.body_mass[bid]
            lines.append('human %-14s upstream %.4f (%.4f m) port %.4f gravcomp %g joints %d' % (
                b.name, b.mass_fraction * params.mass, b.mass_fraction, m.body_mass[bid], m.body_gravcomp[bid],
                m.body_jntnum[bid]))
        lines.append('human total port %.4f, upstream m = %.1f' % (tot, params.mass))
        tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, scratcher.BODY)
        lines.append('tool scratcher port %.4f (upstream 3 links x 0.1 = 0.3) gravcomp %g' % (m.body_mass[tid], m.body_gravcomp[tid]))
    lines.append('Kinova ROS description limits (not simulated): effort %s N m, velocity %s deg/s' % (
        KINOVA_ROS_LIMITS['effort_nm'], KINOVA_ROS_LIMITS['velocity_deg_s']))
    _w(out, 'masses.txt', lines)


def check_inertia(out):
    lines = ['# right-arm bodies and tool: port (MuJoCo, collision shapes as uniform solids, scaled to the reference mass)',
             '# vs PyBullet (createMultiBody of human_creation.py: COM at the link frame, inertia of the shape bounding box)']
    try:
        import importlib.util
        import pybullet as p
    except ImportError:
        lines.append('pybullet not installed: reference side not computed')
        p = None
    for gender in ('male', 'female'):
        m = ScratchItchJacoEnv.compiled_model(gender)
        ref = {}
        if p is not None:
            cid = p.connect(p.DIRECT)
            spec = importlib.util.spec_from_file_location('hc', os.path.join(REPO, 'legacy/assistive_gym/envs/human_creation.py'))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            body = mod.HumanCreation(cid, np_random=np.random.default_rng(0)).create_human(static=False, limit_scale=1.0, gender=gender)
            for link in (2, 5, 7, 9):
                di = p.getDynamicsInfo(body, link, physicsClientId=cid)
                ref[link] = (di[0], di[2], di[3])
            p.disconnect(cid)
        for b in human_params(gender).bodies:
            if b.pybullet_link not in (2, 5, 7, 9):
                continue
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, human_mod.PREFIX + b.name)
            line = '%s %-14s port mass %.4f com %s inertia %s' % (gender, b.name, m.body_mass[bid], np.round(m.body_ipos[bid], 4),
                                                                np.round(m.body_inertia[bid], 6))
            if b.pybullet_link in ref:
                mass, inertia, com = ref[b.pybullet_link]
                line += ' | pybullet link %d mass %.4f com %s inertia %s' % (b.pybullet_link, mass, np.round(com, 4), np.round(inertia, 6))
            lines.append(line)
    m = ScratchItchJacoEnv.compiled_model('male')
    tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, scratcher.BODY)
    lines.append('tool port mass %.4f com %s inertia %s | urdf 3 links x (0.1 kg, inertia 1 1 1 kg m^2)' % (
        m.body_mass[tid], np.round(m.body_ipos[tid], 4), np.round(m.body_inertia[tid], 7)))
    _w(out, 'inertia.txt', lines)


# --------------------------------------------------------------------------- gravity
def check_gravity(out, steps=20):
    lines = ['# 2 s of zero actions (targets = measured angles, as upstream take_step), male, no impairment, seed 1']
    for comp in (True, False):
        env = ScratchItchJacoEnv()
        env.reset(seed=1, options={'human_draws': _draws()})
        m, d = env.sim.model, env.sim.data
        if not comp:
            m.body_gravcomp[:] = 0.0
        hand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, human_mod.PREFIX + 'right_hand')
        h0, e0 = d.xpos[hand].copy(), d.site_xpos[env.ee_site].copy()
        for _ in range(steps):
            env.step(np.zeros(7, dtype=np.float32))
        lines.append('gravcomp %s: right hand moved %.6f m (dz %+.4f), end effector moved %.6f m (dz %+.4f)' % (
            'on (port)' if comp else 'off', np.linalg.norm(d.xpos[hand] - h0), d.xpos[hand][2] - h0[2],
            np.linalg.norm(d.site_xpos[env.ee_site] - e0), d.site_xpos[env.ee_site][2] - e0[2]))
        env.close()
    _w(out, 'gravity.txt', lines)


# --------------------------------------------------------------------------- servo
def _bullet_motor(q0, target, inertia, rate, force, dt, substeps):
    """One joint under Bullet's POSITION_CONTROL motor: each substep the velocity goes to
    rate * (target - q) as far as an impulse of force * dt allows, then q += v dt."""
    q, v = q0, 0.0
    for _ in range(substeps):
        dv = np.clip(rate * (target - q) - v, -force * dt / inertia, force * dt / inertia)
        v += dv
        q += v * dt
    return q, v


def check_servo(out, seed=1, steps=3):
    """Each Jaco joint alone, action +1 (target = measured + 0.25 rad) for 3 steps from the seed's
    start pose, against the same joint under Bullet's motor model (_bullet_motor) with the inertia
    the joint feels at the start, and against the unlimited first-order motor."""
    rows = []
    for j in range(7):
        env = ScratchItchJacoEnv()
        env.reset(seed=seed, options={'human_draws': _draws()})
        m, d = env.sim.model, env.sim.data
        full = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, full)
        dof = env.robot_dofadr[j]
        inertia = 1.0 / np.linalg.inv(full)[dof, dof]
        a = np.zeros(7, dtype=np.float32)
        a[j] = 1.0
        q_init = env.robot_joint_angles()[j]
        qb, vb, qf = q_init, 0.0, q_init
        rate, force = env.robot.servo_rate, env.robot.motor_force_limit
        for k in range(steps):
            env.step(a)
            # Bullet one-joint model and the unlimited first-order motor, each from its own state
            target_b = qb + 0.25
            for _ in range(env.n_substeps):
                dv = np.clip(rate * (target_b - qb) - vb, -force * env.time_step / inertia, force * env.time_step / inertia)
                vb += dv
                qb += vb * env.time_step
            qf = qf + 0.25 * (1 - (1 - rate * env.time_step) ** env.n_substeps)
            rows.append(dict(joint=j + 1, step=k + 1, inertia_kgm2='%.5f' % inertia,
                             mujoco_rad='%.5f' % (env.robot_joint_angles()[j] - q_init),
                             bullet_model_rad='%.5f' % (qb - q_init), unlimited_first_order_rad='%.5f' % (qf - q_init),
                             contacts_with_robot=sum(1 for _ in env.sim.contacts(env.robot_geoms + env.tool_geoms))))
        env.close()
    with open(os.path.join(out, 'servo.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


# --------------------------------------------------------------------------- chatter
def _damping_variant(env, variant):
    """Replace refresh_servo_damping by the variants tried on card #85 (the port uses 'invdiag_step')."""
    original = env.refresh_servo_damping

    def refresh():
        if variant == 'invdiag_step':
            return original()
        if env.iteration != 0:
            return  # '_reset' variants: kv fixed after the reset's call (iteration 0)
        m, d = env.sim.model, env.sim.data
        full = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, full)
        diag = np.diag(full) if variant == 'diag_reset' else 1.0 / np.diag(np.linalg.inv(full))
        kv = env.SERVO_DAMPING * diag[env.servo_dofs] / env.time_step
        kp = env.servo_rate[env.servo_ids] * kv
        m.actuator_gainprm[env.servo_ids, 0] = kp
        m.actuator_biasprm[env.servo_ids, 1] = -kp
        m.actuator_biasprm[env.servo_ids, 2] = -kv
    env.refresh_servo_damping = refresh


def check_chatter(out, seeds=range(30), steps=200):
    lines = ['# double velocity reversals (+,-,+ over 3 substeps, |v| > 0.05 rad/s) within control steps, and the',
             '# fastest joint speed, %d seeds x %d random steps; kv = I/dt with I from:' % (len(seeds), steps),
             '#   diag_reset: M_jj at reset; invdiag_reset: 1/(M^-1)_jj at reset; invdiag_step (port): 1/(M^-1)_jj every step']
    for variant in ('diag_reset', 'invdiag_reset', 'invdiag_step'):
        env = ScratchItchJacoEnv()
        _damping_variant(env, variant)
        osc_r = np.zeros(7, dtype=int)
        osc_h = np.zeros(10, dtype=int)
        vmax_r = np.zeros(7)
        vmax_h = np.zeros(10)
        unstable = 0
        for seed in seeds:
            env.reset(seed=seed)
            env.action_space.seed(seed)
            sim = env.sim
            m, d = sim.model, sim.data
            subs = []

            def recording_step(ctrl=None, sim=sim, m=m, d=d, subs=subs):
                sim.check_settings()
                vs = []
                for _ in range(sim.n_substeps):
                    mujoco.mj_step(m, d)
                    vs.append(d.qvel.copy())
                mujoco.mj_forward(m, d)
                subs.append(np.array(vs))
            sim.step = recording_step
            try:
                for _ in range(steps):
                    env.step(env.action_space.sample())
            except SimulationUnstable:
                unstable += 1
            del sim.step
            for vs in subs:
                sg = np.sign(vs) * (np.abs(vs) > 0.05)
                fl = sg[1:] * sg[:-1] < 0
                dbl = (fl[1:] & fl[:-1]).sum(0)
                osc_r += dbl[env.robot_dofadr]
                osc_h += dbl[env.human_dofadr]
                vmax_r = np.maximum(vmax_r, np.abs(vs[:, env.robot_dofadr]).max(0))
                vmax_h = np.maximum(vmax_h, np.abs(vs[:, env.human_dofadr]).max(0))
        env.close()
        lines.append('%-14s robot reversals %s (total %d), max |v| %s rad/s' % (variant, osc_r.tolist(), osc_r.sum(), np.round(vmax_r, 2).tolist()))
        lines.append('%-14s human reversals %s (total %d), max |v| %s rad/s; unstable episodes %d' % (
            '', osc_h.tolist(), osc_h.sum(), np.round(vmax_h, 2).tolist(), unstable))
    _w(out, 'chatter.txt', lines)


# --------------------------------------------------------------------------- forces
def check_forces(out, seeds=range(100), long_steps=200):
    """Force on the person and the tool, sampled three ways in the same runs, each reported on
    its own (card #85 review 2, finding 2):

    * reset state: the force ``reset()`` computes (``mj_forward`` of the initial pose, with the
      reset's servo targets), before any action;
    * every physics substep (the forces that acted during it, via ``Simulator.on_substep``).
      The first substep of step 1 starts from the reset state's positions, but MuJoCo
      recomputes its forces with the first action's servo targets, so its value is not the
      reset state's (seed 0, run 4: 38.46 N at reset; 38.36 N in the first substep of the
      first random action, 38.46 N with a zero action; run 3, before the joint clamp: 35.72
      and 35.61 N);
    * at the end of each control step (``info['total_force_on_human']``, the force of the new
      state, as the reward and card #84's upstream numbers use it).

    The same runs record the live human joints against their limits (run 4): how often
    ``Simulator.clamp_joints`` set one back (upstream ``enforce_joint_limits``), how far past
    the limit it was before the clamp, and the largest excursion after it (0 if the clamp
    works) in substeps and at step ends. Since run 5 the env clamps a tremor human only, as
    upstream does; on the other seeds the "after the clamp" excursion is the soft limits' own,
    and the summary reports the two groups apart."""
    env = ScratchItchJacoEnv()
    rows = []
    for s in seeds:
        _, info = env.reset(seed=s)
        env.action_space.seed(s)
        reset_force = env.total_force_on_human
        sub = []                                   # per substep: (control step, force on human, tool force)
        m, d = env.sim.model, env.sim.data
        jids = np.array(env.human_joint_ids)
        lo, hi = m.jnt_range[jids, 0].copy(), m.jnt_range[jids, 1].copy()
        excursion = lambda: float(np.max(np.maximum(lo - d.qpos[env.human_qadr], d.qpos[env.human_qadr] - hi)))
        lim = dict(clamps=0, raw=0.0, after=0.0, stepend=0.0)
        clamp_active = int(env.sim._clamp is not None)
        clamp = env.sim.clamp_joints

        def counting_clamp():
            lim['raw'] = max(lim['raw'], excursion())
            n = clamp()
            lim['clamps'] += n
            return n
        env.sim.clamp_joints = counting_clamp

        def record():
            fh, ft, _, _ = env.get_total_force()
            sub.append((env.iteration, fh, ft))
            lim['after'] = max(lim['after'], excursion())
        env.sim.on_substep = record
        p10 = pk = ptool = 0.0
        contact_steps = 0
        unstable = 0
        vmax = 0.0
        try:
            for k in range(long_steps):
                _, _, _, _, step_info = env.step(env.action_space.sample())
                fh = step_info['total_force_on_human']
                pk = max(pk, fh)
                ptool = max(ptool, env.tool_force)
                contact_steps += fh > 0
                vmax = max(vmax, float(np.abs(env.sim.data.qvel).max()))
                lim['stepend'] = max(lim['stepend'], excursion())
                if k < 10:
                    p10 = pk
        except SimulationUnstable:
            unstable = 1
        env.sim.on_substep = None
        del env.sim.clamp_joints
        sub = np.array(sub)
        first = sub[sub[:, 0] == 1]
        later = sub[sub[:, 0] > 1]
        i_peak = int(np.argmax(sub[:, 1]))
        rows.append([s, info['gender'], info['impairment'], '%.3f' % info['limit_scale'], '%.4f' % info['human_clearance'],
                     '%.3f' % p10, '%.3f' % pk, contact_steps, '%.3f' % ptool, env.task_success, '%.3f' % vmax, unstable,
                     '%.3f' % reset_force, '%.3f' % first[0, 1], '%.3f' % (first[1:, 1].max() if len(first) > 1 else 0.0),
                     '%.3f' % (later[:, 1].max() if len(later) else 0.0),
                     '%.3f' % sub[:, 1].max(),
                     ('%d.%d' % (int(sub[i_peak, 0]), i_peak % env.n_substeps + 1)) if sub[i_peak, 1] > 0 else '', '%.3f' % sub[:, 2].max(),
                     int((sub[:, 1] > 0).sum()),
                     lim['clamps'], '%.5f' % lim['raw'], '%.6f' % lim['after'], '%.6f' % lim['stepend'], clamp_active])
    env.close()
    head = ['seed', 'gender', 'impairment', 'limit_scale', 'init_human_clearance', 'peak_force_10_steps',
            'peak_force_%d_steps' % long_steps, 'steps_with_contact_on_human', 'peak_tool_force', 'scratch_rewards',
            'max_abs_qvel', 'unstable',
            # the reset state, then every physics substep (5 per control step), each on its own
            'reset_state_force', 'first_substep_force', 'substep_peak_step_1_substeps_2_5',
            'substep_peak_steps_2_%d' % long_steps, 'substep_peak',
            'substep_peak_at_step.substep', 'substep_peak_tool_force', 'substeps_with_contact_on_human',
            # live human joints against their limits (run 4)
            'human_joint_clamps', 'human_max_excursion_before_clamp_rad', 'human_max_excursion_after_clamp_rad',
            'human_max_excursion_step_end_rad', 'human_clamp_active']
    with open(os.path.join(out, 'forces.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)
    col = lambda i: np.array([float(r[i]) for r in rows])
    pk, p10, tool, cs = col(6), col(5), col(8), col(7)
    reset_f, sub1, sub1_rest, sub_later, sub_all, sub_tool = col(12), col(13), col(14), col(15), col(16), col(18)
    clamps, raw, after, stepend, active = col(20), col(21), col(22), col(23), col(24) > 0
    clear = col(4)
    conflict = clear < 0.05
    touching = clear <= 0
    arg = lambda a: int(np.argmax(a)) + seeds[0]
    lines = ['mujoco ScratchItchJaco-v0, upstream physics (card #85), seeds %d-%d, random actions (action_space.sample, '
             'seeded per episode)' % (seeds[0], seeds[-1]),
             '# step end: total force on the person in the state after each control step (as the reward and card #84 '
             'read it upstream)',
             'step end, 10 steps: max %.2f N, seeds over 1000 N %d' % (p10.max(), (p10 >= 1000).sum()),
             'step end, %d steps: max %.2f N (seed %d), median %.2f N, 90th percentile %.2f N, seeds over 1000 N %d' % (
                 long_steps, pk.max(), arg(pk), np.median(pk), np.percentile(pk, 90), (pk >= 1000).sum()),
             'step end: seeds with any contact on the human %d; contact steps total %d; peak tool force %.2f N' % (
                 (cs > 0).sum(), cs.sum(), tool.max()),
             '# reset state: the force reset() computes for the initial pose, before any action',
             'reset state: max %.2f N (seed %d)' % (reset_f.max(), arg(reset_f)),
             '# every physics substep (5 per control step): the forces that acted during it',
             'substeps, all %d steps: max %.2f N (seed %d), seeds over 1000 N %d; peak tool force %.2f N' % (
                 long_steps, sub_all.max(), arg(sub_all), (sub_all >= 1000).sum(), sub_tool.max()),
             'first substep of step 1 (from the reset state\'s positions, forces recomputed with the first action): '
             'max %.2f N (seed %d)' % (sub1.max(), arg(sub1)),
             'substeps 2-5 of step 1: max %.2f N (seed %d)' % (sub1_rest.max(), arg(sub1_rest)),
             'substeps of steps 2-%d: max %.2f N (seed %d), median of seed peaks %.2f N' % (
                 long_steps, sub_later.max(), arg(sub_later), np.median(sub_later)),
             'all samples (reset state, every substep, step ends): max %.2f N' % max(reset_f.max(), sub_all.max(), pk.max()),
             'seeds starting with the whole robot within 5 cm of the person %d, touching it %d; first-substep force '
             'on the others max %.2f N' % (conflict.sum(), touching.sum(),
                                           sub1[~touching].max() if (~touching).any() else 0.0),
             '# live human joints (10, right arm) against their limit_scale-scaled limits; clamp = upstream '
             'enforce_joint_limits after every substep, for a tremor human only (as upstream, run 5)',
             'clamped seeds (tremor) %d: clamps %d in %d seeds; largest excursion past a limit before the clamp %.5f rad; '
             'after the clamp, in every substep %.6f rad; at step ends %.6f rad' % (
                 active.sum(), clamps[active].sum(), (clamps[active] > 0).sum(),
                 raw[active].max() if active.any() else 0.0, after[active].max() if active.any() else 0.0,
                 stepend[active].max() if active.any() else 0.0),
             'unclamped seeds (soft limits alone) %d: clamps %d; seeds past a limit after a substep %d; largest excursion '
             'in every substep %.5f rad (seed %d); at step ends %.5f rad' % (
                 (~active).sum(), clamps[~active].sum(), (after[~active] > 0).sum(),
                 after[~active].max() if (~active).any() else 0.0,
                 int(seeds[0] + np.flatnonzero(~active)[np.argmax(after[~active])]) if (~active).any() else -1,
                 stepend[~active].max() if (~active).any() else 0.0),
             'scratch rewards (all seeds) %d; unstable episodes %d; max |qvel| %.2f rad/s' % (
                 sum(r[9] for r in rows), sum(r[11] for r in rows), max(float(r[10]) for r in rows))]
    _w(out, 'forces_summary.txt', lines)


# --------------------------------------------------------------------------- resets
def check_resets(out, seeds=range(1000)):
    """Initial poses (ScratchItchEnv._initial_pose): IK success, the whole robot's clearance
    from the person, per shoulder link, the force in the reset state and the reset time."""
    env = ScratchItchJacoEnv()
    rows = []
    for s in seeds:
        t = time.time()
        _, info = env.reset(seed=s)
        dt = time.time() - t
        m = env.sim.model
        moving = env.sim.min_distance(env.robot_moving_geoms + env.tool_geoms, env.human_geoms, 1.0)
        link = lambda n: env.sim.min_distance([g for g in env.robot_geoms if m.geom_bodyid[g] == mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_BODY, env.robot.n(n))], env.human_geoms, 1.0)
        rows.append([s, info['gender'], info['impairment'], '%.4f' % info['limit_scale'], '%.4f' % info['strength'],
                     int(info['ik_success']), info['ik_restarts'], '%.5f' % info['human_clearance'], '%.5f' % moving,
                     '%.5f' % link('j2s7s300_link_1'), '%.5f' % link('j2s7s300_link_2'),
                     '%.4f' % env.total_force_on_human, '%.4f' % dt])
    env.close()
    with open(os.path.join(out, 'resets.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed', 'gender', 'impairment', 'limit_scale', 'strength', 'ik_success', 'ik_restarts',
                     'whole_robot_clearance', 'moving_parts_clearance', 'link_1_clearance', 'link_2_clearance',
                     'force_on_human_at_reset', 'reset_seconds'])
        w.writerows(rows)
    col = lambda i: np.array([float(r[i]) for r in rows])
    clear, moving, l1, l2, force, secs = col(7), col(8), col(9), col(10), col(11), col(12)
    ls = col(3)
    reached = col(5) > 0
    imp = np.array([r[2] for r in rows])
    near = clear < 0.05
    touch = clear <= 0
    lines = ['seeds %d-%d: IK reached its target on %d; reset time mean %.3f s, max %.2f s; mean on resets with the whole '
             'robot within 5 cm %.3f s' % (seeds[0], seeds[-1], reached.sum(), secs.mean(), secs.max(),
                                           secs[near].mean() if near.any() else 0.0),
             'impairments: ' + ', '.join('%s %d' % (k, (imp == k).sum()) for k in ('none', 'limits', 'weakness', 'tremor')),
             'moving parts (links 3-7, gripper, tool) clearance from the person: min %.4f m (rule: >= 0.05)' % moving.min(),
             'whole robot >= 5 cm from the person: %d resets; within 5 cm but contact-free: %d; touching or inside: %d '
             '(target reached on %d of these)' % ((~near).sum(), (near & ~touch).sum(), touch.sum(), (touch & reached).sum()),
             'within 5 cm: all limits impairment: %s; their limit_scale %.3f-%.3f; limits resets with limit_scale < 90/128: '
             '%d' % (bool(np.all(imp[near] == 'limits')), ls[near].min() if near.any() else float('nan'),
                     ls[near].max() if near.any() else float('nan'), ((imp == 'limits') & (ls < 90 / 128)).sum()),
             'touching: link 1 touches on %d, link 2 on %d, other parts on %d; deepest penetration %.4f m' % (
                 (touch & (l1 <= 0)).sum(), (touch & (l2 <= 0)).sum(),
                 (touch & (l1 > 0) & (l2 > 0)).sum(), clear.min()),
             'force on the person in the reset state: max %.3f N (seed %d); on contact-free resets max %.3f N' % (
                 force.max(), int(np.argmax(force)) + seeds[0], force[~touch].max() if (~touch).any() else 0.0)]
    _w(out, 'resets_summary.txt', lines)


# --------------------------------------------------------------------------- friction
def check_friction(out, seed=0):
    """Sliding friction of the port's geoms, of a compiled hand-robot contact (seed 0 starts
    with the hand touching link 1), and upstream's per-link lateral friction from card #84's
    bodies.csv (Bullet combines a pair as the product, btManifoldResult::calculateCombinedFriction)."""
    env = ScratchItchJacoEnv()
    env.reset(seed=seed)
    m, d = env.sim.model, env.sim.data
    groups = dict(robot=env.robot_geoms, tool=env.tool_geoms, human=env.human_geoms, furniture=env.furniture_geoms,
                  floor=[env.floor_geom])
    lines = ['# port (MuJoCo %s): geom friction (sliding, torsional, rolling), condim; seed %d reset' % (
        mujoco.__version__, seed)]
    for name, geoms in groups.items():
        vals = sorted({(tuple(np.round(m.geom_friction[g], 6)), int(m.geom_condim[g]), int(m.geom_priority[g]))
                       for g in geoms})
        lines.append('%s (%d geoms): %s' % (name, len(geoms), '; '.join('friction %s condim %d priority %d' % v
                                                                         for v in vals)))
    pairs = []
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in env.human_geoms) != (g2 in env.human_geoms) and ({g1, g2} & set(env.robot_geoms + env.tool_geoms)):
            name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
            pairs.append('%s - %s: contact friction %s, dist %.4f m' % (name(g1), name(g2), np.round(c.friction[:3], 6),
                                                                       c.dist))
    lines.append('contacts between the person and the robot or tool in the reset state: %d' % len(pairs))
    lines += ['  ' + p for p in pairs]
    env.close()
    # MuJoCo's rule for a pair of geoms of equal priority, on a two-sphere model (0.5 and 0.25)
    probe = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="sphere" size="0.1" friction="0.5 0.005 0.0001"/>'
        '<body pos="0 0 0.15"><freejoint/><geom type="sphere" size="0.1" friction="0.25 0.005 0.0001"/></body>'
        '</worldbody></mujoco>')
    pd = mujoco.MjData(probe)
    mujoco.mj_forward(probe, pd)
    lines.append('MuJoCo pair rule, spheres with sliding friction 0.5 and 0.25: %d contact(s), contact friction %s '
                 '(the larger of the two)' % (pd.ncon, np.round(pd.contact[0].friction[:3], 6) if pd.ncon else None))
    ref = os.path.join(REFERENCE or '', 'bodies.csv')
    if REFERENCE and os.path.exists(ref):
        with open(ref) as f:
            rows = [r for r in csv.DictReader(f) if r['seed'] == '0']
        lines.append('# upstream fb799c3 (card #84 bodies.csv, seed 0): lateral, rolling, spinning friction per body')
        for body in sorted({r['body'] for r in rows}):
            vals = sorted({(r['lateral_friction'], r['rolling_friction'], r['spinning_friction']) for r in rows
                           if r['body'] == body})
            lines.append('%s: %s' % (body, '; '.join('lateral %s rolling %s spinning %s' % v for v in vals)))
        lines.append('# Bullet pair friction = product of the two (Zackory bullet3 0e932fd, '
                     'src/BulletCollision/CollisionDispatch/btManifoldResult.cpp:56-66, used at line 139): '
                     'robot, tool or human pairs 0.5 x 0.5 = 0.25')
    _w(out, 'friction.txt', lines)


# --------------------------------------------------------------------------- speed
def check_speed(out, n_steps=2000):
    env = ScratchItchJacoEnv()
    env.reset(seed=0)
    env.action_space.seed(0)
    t = time.time()
    resets = 0
    for _ in range(n_steps):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            env.reset()
            resets += 1
    dt = time.time() - t
    env.close()
    _w(out, 'speed.txt', ['mujoco ScratchItchJaco-v0 (upstream physics, card #85): %d steps (%d resets included) in %.1f s = '
                          '%.1f steps/s, one process' % (n_steps, resets, dt, n_steps / dt)])


# --------------------------------------------------------------------------- response vs upstream
REFERENCE = os.environ.get('ASSISTIVE_UPSTREAM_REFERENCE')


def _kv_rule(env, source, factor):
    """kv = factor * I / dt every control step, I = 1/(M^-1)_jj ('free', the port's rule at factor 1)
    or M_jj ('locked'); kp = rate kv."""
    def refresh():
        m, d = env.sim.model, env.sim.data
        full = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, full)
        inertia = np.diag(full) if source == 'locked' else 1.0 / np.diag(np.linalg.inv(full))
        kv = factor * inertia[env.servo_dofs] / env.time_step
        kp = env.servo_rate[env.servo_ids] * kv
        m.actuator_gainprm[env.servo_ids, 0] = kp
        m.actuator_biasprm[env.servo_ids, 1] = -kp
        m.actuator_biasprm[env.servo_ids, 2] = -kv
    env.refresh_servo_damping = refresh


def _bullet_inertia(env, bodies):
    """Write upstream's robot link inertias (Bullet's, from the collision shapes) into the model."""
    m = env.sim.model
    for r in bodies:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'robot/' + r['link_name'])
        if bid < 0:
            continue
        m.body_inertia[bid] = [float(r['inertia_diag_' + a]) for a in 'xyz']
        m.body_ipos[bid] = [float(r['inertial_pos_' + a]) for a in 'xyz']
        x, y, z, w = (float(r['inertial_orn_' + a]) for a in 'xyzw')
        m.body_iquat[bid] = [w, x, y, z]


def _replay(env, rows, draws, setup=None, log=None, label=''):
    """One card #84 sequence from upstream's seed-0 start; compares until upstream's first contact."""
    env.reset(seed=0, options={'human_draws': draws})
    if setup:
        setup(env)
    d = env.sim.data
    q0 = np.array([float(rows[0]['q_%d' % i]) for i in range(7)])
    d.qpos[env.robot_qadr] = q0
    d.qvel[:] = 0
    d.ctrl[env.robot_actuators] = q0
    env.sim.forward()
    env.refresh_servo_damping()
    worst, n = 0.0, 0
    for r in rows[1:]:
        if float(r['total_force_on_human']) > 0 or float(r['tool_force']) > 0:
            break
        env.step(np.array([float(r['action_%d' % i]) for i in range(7)], dtype=np.float32))
        q_ref = np.array([float(r['q_%d' % i]) for i in range(7)])
        q = env.robot_joint_angles()
        worst = max(worst, float(np.max(np.abs(q - q_ref))))
        n += 1
        if log is not None:
            v = d.qvel[env.robot_dofadr]
            log.append(dict(variant=label, sequence=r['sequence'], step=r['step'],
                            **{'q_%d' % i: '%.6f' % q[i] for i in range(7)},
                            **{'q_ref_%d' % i: r['q_%d' % i] for i in range(7)},
                            **{'qd_%d' % i: '%.6f' % v[i] for i in range(7)},
                            **{'qd_ref_%d' % i: r['qd_%d' % i] for i in range(7)}))
    return worst, n


def _chatter_count(env, seeds=range(10), steps=100):
    reversals, vmax, unstable = 0, 0.0, 0
    for seed in seeds:
        env.reset(seed=seed)
        env.action_space.seed(seed)
        sim = env.sim
        m, d = sim.model, sim.data
        subs = []

        def recording_step(ctrl=None, sim=sim, m=m, d=d, subs=subs):
            vs = []
            for _ in range(sim.n_substeps):
                mujoco.mj_step(m, d)
                vs.append(d.qvel.copy())
            mujoco.mj_forward(m, d)
            subs.append(np.array(vs))
        sim.step = recording_step
        try:
            for _ in range(steps):
                env.step(env.action_space.sample())
        except SimulationUnstable:
            unstable += 1
        del sim.step
        cols = np.r_[env.robot_dofadr, env.human_dofadr]
        for vs in subs:
            sg = np.sign(vs) * (np.abs(vs) > 0.05)
            fl = sg[1:] * sg[:-1] < 0
            reversals += int((fl[1:] & fl[:-1])[:, cols].sum())
            vmax = max(vmax, float(np.abs(vs[:, env.robot_dofadr]).max()))
    return reversals, vmax, unstable


def check_response(out):
    if not REFERENCE or not os.path.exists(os.path.join(REFERENCE, 'arm_response.csv')):
        _w(out, 'response.txt', ['# skipped: no card #84 reference folder (--reference or $ASSISTIVE_UPSTREAM_REFERENCE)'])
        return
    path = os.path.join(REFERENCE, 'arm_response.csv')
    with open(path, 'rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    seqs = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            seqs.setdefault(r['sequence'], []).append(r)
    with open(os.path.join(REFERENCE, 'resets.jsonl')) as f:
        rec0 = next(r for r in map(json.loads, f) if int(r['seed']) == 0)
    with open(os.path.join(REFERENCE, 'bodies.csv')) as f:
        bodies = [r for r in csv.DictReader(f) if int(r['seed']) == 0 and r['body'] == 'robot' and int(r['link_index']) >= 0]
    draws = dict(gender=rec0['gender'], impairment=rec0['impairment'], limit_scale=rec0['limit_scale'],
                 strength=rec0['strength'], tremors=np.asarray(rec0['tremors_rad']))
    lines = ['# free-space arm response vs upstream fb799c3 (card #84 %s, sha256 %s)' % (path, digest),
             '# upstream seed-0 start pose and human draws; each sequence compared until upstream first reports contact',
             '# worst = largest |q_port - q_upstream| over the 7 joints and the compared steps (rad), n = steps compared',
             '# chatter = double velocity reversals within control steps, 10 seeds x 100 random steps (robot + human),',
             '#   and the fastest robot joint speed (rad/s); the port: 3 reversals in card #85 runs',
             '# variant: kv rule, I = 1/(M^-1)_jj (free) or M_jj (locked), kv = factor I / dt every control step']
    log = []
    variants = [('port (free x1, URDF inertias)', None, None),
                ('port with Bullet robot inertias', None, lambda e: _bullet_inertia(e, bodies)),
                ('free x2', ('free', 2.0), None), ('free x4', ('free', 4.0), None),
                ('locked x1', ('locked', 1.0), None), ('locked x2', ('locked', 2.0), None)]
    for label, rule, setup in variants:
        env = ScratchItchJacoEnv()
        if rule:
            _kv_rule(env, *rule)
        res = {name: _replay(env, rows, draws, setup, log if rule is None else None, label) for name, rows in seqs.items()}
        if setup is None:
            rev, vmax, unstable = _chatter_count(env)
            chat = 'chatter %d reversals, robot max |v| %.2f rad/s, unstable %d' % (rev, vmax, unstable)
        else:
            chat = 'chatter n/a (inertia swap applies to the replay only)'
        env.close()
        lines.append('%-34s %s | %s' % (label, '  '.join('%s worst %.4f (n %d)' % (k, w, n) for k, (w, n) in res.items()),
                                        chat))
    # Inertia each joint's servo accelerates against while its force is at the limit: force x control
    # period / (change of joint speed between the first two steps of the joint's +1 pulse), beside the
    # port's locked (M_jj) and free (1/(M^-1)_jj) inertias at the start pose
    rows = seqs['joint_steps']
    port = {r['step']: r for r in log if r['variant'].startswith('port (') and r['sequence'] == 'joint_steps'}
    env = ScratchItchJacoEnv()
    env.reset(seed=0, options={'human_draws': draws})
    m, d = env.sim.model, env.sim.data
    d.qpos[env.robot_qadr] = [float(rows[0]['q_%d' % i]) for i in range(7)]
    mujoco.mj_forward(m, d)
    full = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, full)
    locked = np.diag(full)[env.robot_dofadr]
    free = 1.0 / np.diag(np.linalg.inv(full))[env.robot_dofadr]
    force = env.robot.motor_force_limit
    period = env.time_step * env.n_substeps
    env.close()
    lines.append('# joint_steps: inertia implied by the speed gained between the first two steps of each joint\'s pulse,')
    lines.append('# force %.1f N m x %.1f s / dv (meaningful only while the force is at its limit), and the port\'s inertias' % (
        force, period))
    for j in range(7):
        k = next(i for i, r in enumerate(rows) if float(r['action_%d' % j]) != 0)
        s1, s2 = rows[k]['step'], rows[k + 1]['step']
        dv_up = float(rows[k + 1]['qd_%d' % j]) - float(rows[k]['qd_%d' % j])
        dv_port = (float(port[s2]['qd_%d' % j]) - float(port[s1]['qd_%d' % j])) if s1 in port and s2 in port else float('nan')
        lines.append('joint %d (steps %s->%s): implied upstream %.4f, port %.4f kg m^2 | port locked M_jj %.4f, free '
                     '1/(M^-1)_jj %.4f' % (j + 1, s1, s2, force * period / dv_up if dv_up else float('nan'),
                                           force * period / dv_port if dv_port else float('nan'), locked[j], free[j]))
    with open(os.path.join(out, 'response_steps.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)
    _w(out, 'response.txt', lines)


def _force_stats(rows, peak10, peak200, contact, tool):
    p200 = np.array([float(r[peak200]) for r in rows])
    return ('seeds %d; 10 steps: max %.2f N; 200 steps: max %.2f N, median %.2f N, 90th percentile %.2f N, seeds over '
            '1000 N %d; seeds with contact on the human %d; peak tool force %.2f N' % (
                len(rows), max(float(r[peak10]) for r in rows), p200.max(), np.median(p200), np.percentile(p200, 90),
                int((p200 > 1000).sum()), sum(1 for r in rows if int(r[contact]) > 0), max(float(r[tool]) for r in rows)))


def check_upstream_forces(out):
    ref = os.path.join(REFERENCE or '', 'forces.csv')
    port = os.path.join(out, 'forces.csv')
    if not REFERENCE or not os.path.exists(ref) or not os.path.exists(port):
        _w(out, 'forces_vs_upstream.txt', ['# skipped: needs %s and card #84 forces.csv (--reference)' % port])
        return
    with open(ref, 'rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    with open(ref) as f:
        up = list(csv.DictReader(f))
    with open(port) as f:
        mine = list(csv.DictReader(f))
    _w(out, 'forces_vs_upstream.txt', [
        '# random actions, 200-step episodes, one per seed; the random streams differ between the two',
        '# upstream fb799c3 on Zackory bullet3: card #84 %s (sha256 %s)' % (ref, digest),
        'upstream: ' + _force_stats(up, 'peak_force_10_steps', 'peak_force_200_steps', 'steps_with_contact_on_human',
                                    'peak_tool_force'),
        'port:     ' + _force_stats(mine, 'peak_force_10_steps', 'peak_force_200_steps', 'steps_with_contact_on_human',
                                    'peak_tool_force')])


CHECKS = dict(masses=check_masses, inertia=check_inertia, gravity=check_gravity, servo=check_servo, chatter=check_chatter,
              forces=check_forces, resets=check_resets, speed=check_speed, response=check_response,
              friction=check_friction,
              upstream_forces=check_upstream_forces)


def main():
    global REFERENCE
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default=','.join(CHECKS))
    ap.add_argument('--reference', default=REFERENCE, help="card #84's output folder (for 'response')")
    ap.add_argument('--servo-rule', default='independent', choices=ScratchItchJacoEnv.SERVO_RULES,
                    help="card #85's numbers come from 'independent' (its servos); the env's default since card #102 "
                         "is 'coupled', for which servo, chatter and response are in tools/servo_checks.py")
    args = ap.parse_args()
    REFERENCE = args.reference
    ScratchItchJacoEnv.SERVO_RULE = args.servo_rule
    servo_specific = {'servo', 'chatter', 'response'} & set(args.only.split(','))
    if args.servo_rule == 'coupled' and servo_specific:
        raise SystemExit('%s step MuJoCo directly and tune card #85 servo gains; use tools/servo_checks.py for the '
                         'coupled rule' % ', '.join(sorted(servo_specific)))
    os.makedirs(args.out, exist_ok=True)
    for name in args.only.split(','):
        t = time.time()
        print('== %s' % name)
        CHECKS[name](args.out)
        print('== %s done in %.1f s' % (name, time.time() - t))


if __name__ == '__main__':
    main()
