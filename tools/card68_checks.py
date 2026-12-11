"""Numbers for card #68 (Sawyer, Baxter, PR2, Panda and Stretch in ScratchItch), MuJoCo port.

    python tools/card68_checks.py --out DIR [--only fk,limits,resets,rollouts,...] [--robots jaco,pr2,...]
                                  [--reset-seeds 20] [--rollout-seeds 5]

Robots: jaco, pr2, baxter, sawyer, panda, stretch (the registered ScratchItch envs) and pr2_right,
baxter_right (the same scenes with the right arm, ``robot_kwargs={'arm': 'right'}``, not registered;
card #68 review, finding 1).

Writes into --out:
  fk.csv / fk.txt   every robot link frame, the base frame (the base link's centre-of-mass frame) and
                    the tool's pose in the ScratchItch scene, at 20 random settings of the driven joints,
                    MuJoCo vs PyBullet (needs pybullet; the joints no servo drives at the env's frozen pose)
  limits.csv        each driven joint: MuJoCo range, PyBullet's URDF limits, servo force limit and rate
  resets.csv / resets.txt  per robot and seed: reset time, initial-pose samples, TOC goals reached, IK result
                    (empty for the Stretch: no IK runs at its reset), end effector to target distance,
                    whole-robot clearance from the person, base pose
  rollouts.csv / rollouts.txt  per robot and seed: 200 random-action steps; NaN, peak force on the person at
                    control-step ends and after every physics substep (Simulator.on_substep), joint
                    excursion past a limit, fixed-base drift, Stretch base height and tilt, time
  stretch_reach.csv / .txt  the Stretch's reach (it runs no IK at reset): position IK of the end effector to the
                    4 TOC goals from each reset, base fixed and base planar pose free (ScratchItchEnv.mobile_reach)
  stretch_contact.csv / .txt  the Stretch under zero actions, base contact condim 1 (port) vs condim 3
  self_penetration.csv / .txt  Sawyer and Panda resets with and without the self-penetration rule
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import mujoco  # noqa: E402

from assistive_mujoco.envs.assets.build import ROBOT_URDFS  # noqa: E402
from assistive_mujoco.core.scene import attach_asset  # noqa: E402
from assistive_mujoco.core.transforms import multiply_transforms, quat_from_euler, xyzw_to_wxyz  # noqa: E402
from assistive_mujoco.envs.agents import robot as robot_mod  # noqa: E402
from assistive_mujoco.envs import scratch_itch_envs as sie  # noqa: E402

from assistive_mujoco.envs.assets.build import ROBOT_RIGHT_ARMS  # noqa: E402

ENVS = {'jaco': sie.ScratchItchJacoEnv, 'pr2': sie.ScratchItchPR2Env, 'baxter': sie.ScratchItchBaxterEnv,
        'sawyer': sie.ScratchItchSawyerEnv, 'panda': sie.ScratchItchPandaEnv, 'stretch': sie.ScratchItchStretchEnv}
# the right arm of the PR2 and the Baxter (not registered envs)
for _name in ROBOT_RIGHT_ARMS:
    ENVS[_name + '_right'] = type(ENVS[_name].__name__.replace('Env', 'RightArmEnv'), (ENVS[_name],),
                                  {'robot_kwargs': {'arm': 'right'}})
REF_ASSETS = os.path.join(REPO, 'assistive_gym', 'envs', 'assets')
# the Jaco's URDF and tool link (card #67); the others from assets/build.py
URDFS = dict(ROBOT_URDFS, jaco=('jaco/j2s7s300_gym.urdf', 'j2s7s300_end_effector', 'j2s7s300_end_effector'))
URDFS.update({_name + '_right': (ROBOT_URDFS[_name][0],) + ROBOT_RIGHT_ARMS[_name] for _name in ROBOT_RIGHT_ARMS})
TASK = 'scratch_itch'
FORCE_LIMIT = 1000.0   # N, the card #44 threshold
CHECKS = ('fk', 'limits', 'resets', 'rollouts', 'stretch_contact', 'self_penetration', 'stretch_reach')


def _w(out, name, lines):
    with open(os.path.join(out, name), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def _csv(out, name, rows):
    with open(os.path.join(out, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _rot_angle(q_a, q_b):
    """Angle (rad) between two orientations given as MuJoCo (w, x, y, z) quaternions."""
    dq = np.zeros(4)
    mujoco.mju_mulQuat(dq, np.array([q_a[0], -q_a[1], -q_a[2], -q_a[3]]), np.asarray(q_b, dtype=np.float64))
    return float(2 * np.arctan2(np.linalg.norm(dq[1:]), abs(dq[0])))


def _frozen_values(robot):
    """The env's fixed angles of the joints no servo drives (robot.frozen_pose on the bare asset;
    the Jaco freezes its three finger joints at the task's gripper opening)."""
    if not hasattr(robot, 'frozen_pose'):
        return dict(zip(robot.finger_joints, robot.gripper_pos[TASK]))
    spec = mujoco.MjSpec()
    attach_asset(spec, robot.asset, robot.prefix)
    probe = spec.compile()
    return {k[len(robot.prefix):]: v for k, v in robot.frozen_pose(probe, TASK).items()}


def _pybullet_robot(p, cid, name):
    flags = p.URDF_USE_INERTIA_FROM_FILE if name.startswith('pr2') else 0   # upstream's flags (inertial frames only)
    body = p.loadURDF(os.path.join(REF_ASSETS, URDFS[name][0]), useFixedBase=True, flags=flags, physicsClientId=cid)
    joints = {}
    links = {}
    for j in range(p.getNumJoints(body, physicsClientId=cid)):
        info = p.getJointInfo(body, j, physicsClientId=cid)
        joints[info[1].decode()] = (j, info[2], info[8], info[9])
        links[info[12].decode()] = j
    return body, joints, links


def check_fk(out, robots, settings=20):
    import pybullet as p
    cid = p.connect(p.DIRECT)
    rows = []
    lines = ['FK parity in the ScratchItch scene, %d random settings of the driven joints per robot (seed 0 reset).' % settings,
             'MuJoCo body frames vs PyBullet link frames; base: PyBullet base pose (centre-of-mass frame) vs',
             'robot_base_frame(); tool: PyBullet tool-link centre-of-mass frame x upstream offsets vs the tool body.',
             '%-13s %6s %14s %14s %14s %14s %14s %14s' % ('robot', 'links', 'link pos (m)', 'link rot (rad)',
                                                        'base pos (m)', 'base rot (rad)', 'tool pos (m)', 'tool rot (rad)')]
    for name in robots:
        env = ENVS[name]()
        env.reset(seed=0)
        m, d = env.sim.model, env.sim.data
        r = env.robot
        body, joints, links = _pybullet_robot(p, cid, name)
        frozen = _frozen_values(r)
        rng = np.random.default_rng(68)
        root = env.robot_base_id
        worst = dict(link_pos=0.0, link_rot=0.0, base_pos=0.0, base_rot=0.0, tool_pos=0.0, tool_rot=0.0)
        servo_jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, r.n(j)) for j in r.servo_joints]
        for k in range(settings):
            for jn, jid in zip(r.servo_joints, servo_jids):
                lo, hi = (m.jnt_range[jid] if m.jnt_limited[jid] else (-np.pi, np.pi))
                d.qpos[m.jnt_qposadr[jid]] = rng.uniform(lo, hi)
            mujoco.mj_kinematics(m, d)
            # PyBullet: the same root link pose, driven joints from MuJoCo, the rest frozen as the env does
            # resetBasePositionAndOrientation places the base's centre-of-mass frame: root link frame x inertial frame
            root_xyzw = [d.xquat[root][1], d.xquat[root][2], d.xquat[root][3], d.xquat[root][0]]
            dyn = p.getDynamicsInfo(body, -1, physicsClientId=cid)
            com_pos, com_orn = p.multiplyTransforms(d.xpos[root].tolist(), root_xyzw, dyn[3], dyn[4])
            p.resetBasePositionAndOrientation(body, com_pos, com_orn, physicsClientId=cid)
            for jn, (j, jtype, lo, hi) in joints.items():
                if jtype == p.JOINT_FIXED:
                    continue
                if jn in r.servo_joints:
                    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, r.n(jn))
                    v = d.qpos[m.jnt_qposadr[jid]]
                else:
                    v = frozen.get(jn, 0.0)
                p.resetJointState(body, j, v, physicsClientId=cid)
            nlinks = 0
            for lname, j in links.items():
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, r.n(lname))
                if bid < 0:
                    continue   # merged by the importer (none expected with fusestatic=false)
                nlinks += 1
                ls = p.getLinkState(body, j, computeForwardKinematics=True, physicsClientId=cid)
                worst['link_pos'] = max(worst['link_pos'], float(np.linalg.norm(np.array(ls[4]) - d.xpos[bid])))
                worst['link_rot'] = max(worst['link_rot'], _rot_angle(xyzw_to_wxyz(ls[5]), d.xquat[bid]))
            bp, bq = p.getBasePositionAndOrientation(body, physicsClientId=cid)
            ep, eq = env.robot_base_frame()
            worst['base_pos'] = max(worst['base_pos'], float(np.linalg.norm(np.array(bp) - ep)))
            worst['base_rot'] = max(worst['base_rot'], _rot_angle(xyzw_to_wxyz(bq), eq))
            tl = p.getLinkState(body, links[URDFS[name][1]], computeForwardKinematics=True, physicsClientId=cid)   # this arm's tool link
            tp, tq = multiply_transforms(np.array(tl[0]), xyzw_to_wxyz(tl[1]), r.tool_pos_offset[TASK],
                                         quat_from_euler(r.tool_orient_offset[TASK]))
            worst['tool_pos'] = max(worst['tool_pos'], float(np.linalg.norm(tp - d.xpos[env.tool_body])))
            worst['tool_rot'] = max(worst['tool_rot'], _rot_angle(tq, d.xquat[env.tool_body]))
        p.removeBody(body, physicsClientId=cid)
        rows.append(dict(robot=name, links=nlinks, settings=settings, **{k: '%.3e' % v for k, v in worst.items()}))
        lines.append('%-13s %6d %14.3e %14.3e %14.3e %14.3e %14.3e %14.3e' % (
            name, nlinks, worst['link_pos'], worst['link_rot'], worst['base_pos'], worst['base_rot'],
            worst['tool_pos'], worst['tool_rot']))
        env.close()
    p.disconnect(cid)
    _csv(out, 'fk.csv', rows)
    _w(out, 'fk.txt', lines)


def check_limits(out, robots):
    import pybullet as p
    cid = p.connect(p.DIRECT)
    rows = []
    for name in robots:
        env = ENVS[name]()
        env.reset(seed=0)
        m = env.sim.model
        r = env.robot
        _, joints, _ = _pybullet_robot(p, cid, name)
        for k, jn in enumerate(r.servo_joints):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, r.n(jn))
            a = env.robot_actuators[k]
            _, jtype, lo, hi = joints[jn]
            limited = bool(m.jnt_limited[jid])
            rows.append(dict(robot=name, joint=jn, mujoco_limited=int(limited),
                             mujoco_lower='%.6f' % m.jnt_range[jid, 0] if limited else '', mujoco_upper='%.6f' % m.jnt_range[jid, 1] if limited else '',
                             pybullet_lower='%.6f' % lo, pybullet_upper='%.6f' % hi, pybullet_limited=int(lo < hi),
                             limit_diff='%.1e' % (max(abs(m.jnt_range[jid, 0] - lo), abs(m.jnt_range[jid, 1] - hi)) if limited else 0.0),
                             ctrllimited=int(m.actuator_ctrllimited[a]), force_limit='%g' % m.actuator_forcerange[a, 1],
                             servo_rate='%g' % env.servo_rate[a], gravcomp='%g' % m.body_gravcomp[m.jnt_bodyid[jid]]))
        env.close()
    p.disconnect(cid)
    _csv(out, 'limits.csv', rows)
    flag = [r for r in rows if r['mujoco_limited'] != r['pybullet_limited']]
    worst = max(rows, key=lambda r: float(r['limit_diff']))
    _w(out, 'limits.txt', ['%d driven joints; %d with a different limited flag; largest limit difference %s (%s %s)'
                           % (len(rows), len(flag), worst['limit_diff'], worst['robot'], worst['joint'])])


def check_resets(out, robots, seeds):
    rows = []
    lines = ['resets: seeds 0-%d per robot' % (len(seeds) - 1),
             '%-13s %9s %9s %8s %16s %8s %12s %12s %10s' % ('robot', 'mean s', 'max s', 'samples', 'goals reached',
                                                             'IK', 'ee err mean', 'ee err max', 'clear min')]
    for name in robots:
        env = ENVS[name]()
        per = []
        for seed in seeds:
            t0 = time.perf_counter()
            obs, info = env.reset(seed=seed)
            dt = time.perf_counter() - t0
            d = env.sim.data
            ee_err = float(np.linalg.norm(d.site_xpos[env.ee_site] - env.target_ee_pos))
            yaw = float(np.degrees(2 * np.arctan2(info['robot_base_quat'][2], info['robot_base_quat'][3])))
            row = dict(robot=name, seed=seed, reset_s='%.3f' % dt, init_pose_samples=info['init_pose_samples'],
                       toc_goals_reached='' if info['toc_goals_reached'] is None else info['toc_goals_reached'],
                       ik_success='' if info['ik_success'] is None else int(info['ik_success']),
                       ik_restarts=info['ik_restarts'], ee_target_err='%.4f' % ee_err,
                       human_clearance='%.4f' % info['human_clearance'],
                       base_x='%.4f' % info['robot_base_pos'][0], base_y='%.4f' % info['robot_base_pos'][1],
                       base_z='%.4f' % info['robot_base_pos'][2], base_yaw_deg='%.2f' % yaw,
                       obs_finite=int(np.all(np.isfinite(obs))))
            rows.append(row)
            per.append((dt, info['init_pose_samples'], info['toc_goals_reached'], ee_err, info['human_clearance'],
                        info['ik_success']))
        env.close()
        t = np.array([x[0] for x in per])
        goals = [x[2] for x in per if x[2] is not None]
        hist = '-' if not goals else ' '.join('%d:%d' % (g, goals.count(g)) for g in sorted(set(goals)))
        ee = np.array([x[3] for x in per])
        iks = [x[5] for x in per]
        ik = 'skipped' if all(v is None for v in iks) else '%d/%d' % (sum(bool(v) for v in iks), len(iks))
        lines.append('%-13s %9.2f %9.2f %8d %16s %8s %12.4f %12.4f %10.4f' % (
            name, t.mean(), t.max(), max(x[1] for x in per), hist, ik, ee.mean(), ee.max(), min(x[4] for x in per)))
    lines.append('goals reached: TOC goals reached (count:seeds); IK: resets whose IK reached its target (wheelchair: 1 cm')
    lines.append('and quat distance; TOC: the start goal within 3 cm, always), "skipped" for the mobile Stretch, which runs')
    lines.append('no IK at reset (its ee err is the distance from the random placement; reach: stretch_reach.txt).')
    _csv(out, 'resets.csv', rows)
    _w(out, 'resets.txt', lines)


def check_rollouts(out, robots, seeds, steps=200):
    from assistive_mujoco.core.sim import SimulationUnstable
    rows = []
    lines = ['rollouts: %d random-action steps, seeds 0-%d per robot' % (steps, len(seeds) - 1),
             '%-13s %8s %8s %12s %12s %12s %12s %12s %10s' % ('robot', 'unstable', 'nonfinite', 'F end (N)', 'F sub (N)',
                                                            'limit exc', 'base drift', 'z range', 'steps/s')]
    for name in robots:
        env = ENVS[name]()
        agg = []
        for seed in seeds:
            obs, info = env.reset(seed=seed)
            env.action_space.seed(seed)
            m, d = env.sim.model, env.sim.data
            b0, q0 = env.robot_base_frame()
            b0 = b0.copy()
            lo, hi = env.robot_lower, env.robot_upper
            peak, exc, drift, zs, tilt, nonfinite, unstable = 0.0, 0.0, 0.0, [b0[2]], 0.0, 0, 0
            sub = []   # force on the person after every physics substep (card #68 review, finding 3)
            env.sim.on_substep = lambda: sub.append(env.get_total_force()[0])
            t0 = time.perf_counter()
            n = 0
            try:
                for _ in range(steps):
                    obs, rew, term, trunc, info = env.step(env.action_space.sample())
                    n += 1
                    if not (np.all(np.isfinite(obs)) and np.isfinite(rew) and np.all(np.isfinite(d.qpos))):
                        nonfinite += 1
                    peak = max(peak, info['total_force_on_human'])
                    q = env.robot_joint_angles()
                    exc = max(exc, float(np.max(np.maximum(lo - q, q - hi))))
                    bp, bq = env.robot_base_frame()
                    drift = max(drift, float(np.linalg.norm(bp[:2] - b0[:2])))
                    zs.append(bp[2])
                    R = np.zeros(9)
                    mujoco.mju_quat2Mat(R, bq)
                    tilt = max(tilt, float(np.degrees(np.arccos(np.clip(R[8], -1, 1)))))
            except SimulationUnstable:
                unstable = 1
            finally:
                env.sim.on_substep = None
            sps = n / (time.perf_counter() - t0)
            sub_peak = max(sub, default=0.0)
            rows.append(dict(robot=name, seed=seed, steps=n, substeps=len(sub), unstable=unstable, nonfinite_steps=nonfinite,
                             peak_force_step_end='%.2f' % peak, peak_force_substep='%.2f' % sub_peak,
                             max_limit_excursion='%.4f' % max(exc, 0.0),
                             base_xy_drift='%.4f' % drift, base_z_min='%.4f' % min(zs), base_z_max='%.4f' % max(zs),
                             base_tilt_max_deg='%.2f' % tilt, steps_per_s='%.1f' % sps,
                             impairment=env.impairment))
            agg.append((unstable, nonfinite, peak, sub_peak, exc, drift, max(zs) - min(zs), sps))
        env.close()
        a = np.array(agg)
        lines.append('%-13s %8d %8d %12.2f %12.2f %12.4f %12.4f %12.4f %10.1f' % (
            name, a[:, 0].sum(), a[:, 1].sum(), a[:, 2].max(), a[:, 3].max(), max(a[:, 4].max(), 0.0), a[:, 5].max(),
            a[:, 6].max(), a[:, 7].mean()))
    lines.append('F end: largest total force on the person read at control-step ends (info, what the reward sees);')
    lines.append('F sub: largest after any physics substep (Simulator.on_substep), over all steps and seeds;')
    lines.append('card #44 threshold %g N;' % FORCE_LIMIT)
    lines.append('limit exc: largest measured joint angle past a joint limit (rad or m; soft limits);')
    lines.append('base drift: largest horizontal move of the base frame from its reset pose (0 for a fixed base);')
    lines.append('z range: base frame height range (m).')
    _csv(out, 'rollouts.csv', rows)
    _w(out, 'rollouts.txt', lines)


def check_stretch_contact(out, seeds=range(6), steps=200):
    """The Stretch under zero actions with the base's frictionless contact as condim 1 (the port) and
    as friction 0 in a 3-D pyramidal cone (condim 3, before the card #68 fix)."""
    from assistive_mujoco.core.sim import SimulationUnstable
    lines = ['Stretch, %d zero-action steps per seed: base contact condim 1 (port) vs condim 3 with friction 0' % steps,
             '%-8s %5s %-10s %16s %10s %12s %10s' % ('variant', 'seed', 'result', 'base xy drift m', 'z dev m', 'max tilt deg',
                                                    'lift sag m')]
    rows = []
    for variant in ('condim1', 'condim3'):
        for seed in seeds:
            env = sie.ScratchItchStretchEnv()
            env.reset(seed=seed)
            m, d = env.sim.model, env.sim.data
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, env.robot.n('base_link'))
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == bid and (m.geom_contype[g] or m.geom_conaffinity[g]):
                    m.geom_condim[g] = 1 if variant == 'condim1' else 3
            b0 = env.robot_base_frame()[0].copy()
            lift0 = float(d.qpos[env.lift_qadr])
            drift = zdev = tilt = 0.0
            result = 'ok'
            try:
                for _ in range(steps):
                    env.step(np.zeros(5, dtype=np.float32))
                    bp, bq = env.robot_base_frame()
                    drift = max(drift, float(np.linalg.norm(bp[:2] - b0[:2])))
                    zdev = max(zdev, abs(float(bp[2] - b0[2])))
                    R = np.zeros(9)
                    mujoco.mju_quat2Mat(R, bq)
                    tilt = max(tilt, float(np.degrees(np.arccos(np.clip(R[8], -1, 1)))))
            except SimulationUnstable:
                result = 'unstable'
            sag = lift0 - float(d.qpos[env.lift_qadr])
            env.close()
            rows.append(dict(variant=variant, seed=seed, result=result, base_xy_drift_max='%.4f' % drift,
                             base_z_dev_max='%.4f' % zdev, tilt_max_deg='%.2f' % tilt, lift_sag_end='%.4f' % sag))
            lines.append('%-8s %5d %-10s %16.4f %10.4f %12.2f %10.4f' % (variant, seed, result, drift, zdev, tilt, sag))
    lines.append('unstable: MuJoCo reported unstable accelerations (the state was reset; drift up to then)')
    _csv(out, 'stretch_contact.csv', rows)
    _w(out, 'stretch_contact.txt', lines)


def check_self_penetration(out, seeds=range(20)):
    """Sawyer and Panda resets with and without the card #68 rule that drops start poses where the robot
    penetrates itself: deepest robot-robot contact at reset, initial-pose samples, largest robot joint
    speed over the first 5 zero-action steps."""
    from assistive_mujoco.core.sim import SimulationUnstable
    lines = ['Self-penetration at reset, seeds 0-%d: with the rule (port) and without it' % (len(seeds) - 1),
             '%-8s %-8s %12s %16s %14s %16s' % ('robot', 'rule', 'penetrating', 'deepest (m)', 'max samples', 'max |qdot| 5 steps')]
    rows = []
    for name in ('sawyer', 'panda'):
        for rule in ('on', 'off'):
            env = ENVS[name]()
            if rule == 'off':
                env.robot.self_penetration = lambda: False
            agg = []
            for seed in seeds:
                env.reset(seed=seed)
                m, d = env.sim.model, env.sim.data
                robot = set(env.robot_geoms)
                mujoco.mj_collision(m, d)
                deepest = min([c.dist for c in d.contact[:d.ncon] if c.geom1 in robot and c.geom2 in robot], default=0.0)
                env.sim.forward()
                samples = env.init_pose_samples
                qd = 0.0
                try:
                    for _ in range(5):
                        env.step(np.zeros(env.action_space.shape, dtype=np.float32))
                        qd = max(qd, float(np.abs(d.qvel[env.robot_dofadr]).max()))
                except SimulationUnstable:
                    qd = float('inf')
                rows.append(dict(robot=name, rule=rule, seed=seed, deepest_self_contact='%.4f' % deepest,
                                 init_pose_samples=samples, max_joint_speed_5_steps='%.3f' % qd))
                agg.append((deepest, samples, qd))
            env.close()
            lines.append('%-8s %-8s %12d %16.4f %14d %16.2f' % (name, rule, sum(a[0] < 0 for a in agg), min(a[0] for a in agg),
                                                              max(a[1] for a in agg), max(a[2] for a in agg)))
    _csv(out, 'self_penetration.csv', rows)
    _w(out, 'self_penetration.txt', lines)


def check_stretch_reach(out, seeds=range(20)):
    """The Stretch runs no IK at reset (upstream's mobile branch draws a random base and lift), so its reach
    is checked apart (card #68 review, finding 2): from each reset, position IK of the end effector to the 4
    goals the TOC search uses for the other robots (the start goal (-0.6, 0, 0.8) +- 5 cm, and the person's
    right shoulder, elbow and wrist), over the lift, arm extension and wrist yaw with the base where reset put
    it, and with the base's planar pose free too (ScratchItchEnv.mobile_reach). Reached: within 3 cm (the
    TOC threshold)."""
    goal_names = ('start', 'shoulder', 'elbow', 'wrist')
    env = sie.ScratchItchStretchEnv()
    rows = []
    for seed in seeds:
        env.reset(seed=seed)
        d = env.sim.data
        goals = [env.target_ee_pos.copy()] + [d.xpos[b].copy() for b in (env.shoulder_id, env.elbow_id, env.wrist_id)]
        for gname, g in zip(goal_names, goals):
            for base in ('fixed', 'free'):
                err = env.mobile_reach(g, base_free=(base == 'free'))
                rows.append(dict(seed=seed, goal=gname, base=base, error='%.4f' % err, reached=int(err < robot_mod.TOC_IK_THRESHOLD)))
    env.close()
    lines = ['Stretch reach, seeds 0-%d: position IK of the end effector from each reset (ScratchItchEnv.mobile_reach),' % (len(seeds) - 1),
             'lift + arm extension + wrist yaw; base fixed where reset put it, or its planar pose (x, y, yaw) free too.',
             'reached: error < %.2f m (the TOC threshold); seeds reached out of %d, and the largest error.' % (robot_mod.TOC_IK_THRESHOLD, len(seeds)),
             '%-10s %16s %16s' % ('goal', 'base fixed', 'base free')]
    for gname in goal_names:
        cells = []
        for base in ('fixed', 'free'):
            sel = [r for r in rows if r['goal'] == gname and r['base'] == base]
            cells.append('%d (max %.3f m)' % (sum(r['reached'] for r in sel), max(float(r['error']) for r in sel)))
        lines.append('%-10s %16s %16s' % (gname, cells[0], cells[1]))
    _csv(out, 'stretch_reach.csv', rows)
    _w(out, 'stretch_reach.txt', lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default=','.join(CHECKS))
    ap.add_argument('--robots', default=','.join(ENVS))
    ap.add_argument('--reset-seeds', type=int, default=20)
    ap.add_argument('--rollout-seeds', type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    robots = args.robots.split(',')
    only = args.only.split(',')
    t0 = time.time()
    if 'fk' in only:
        check_fk(args.out, robots)
    if 'limits' in only:
        check_limits(args.out, robots)
    if 'resets' in only:
        check_resets(args.out, robots, range(args.reset_seeds))
    if 'rollouts' in only:
        check_rollouts(args.out, robots, range(args.rollout_seeds))
    if 'stretch_contact' in only:
        check_stretch_contact(args.out)
    if 'self_penetration' in only:
        check_self_penetration(args.out)
    if 'stretch_reach' in only:
        check_stretch_reach(args.out, range(args.reset_seeds))
    print('done in %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
