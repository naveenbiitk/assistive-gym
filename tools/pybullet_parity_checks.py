"""Card #67: numbers for the MuJoCo port's experiment note, compared with the PyBullet reference.

    python tools/pybullet_parity_checks.py --out runs/2026-12-09-card67/checks [--only meshes,fk,human,servo,servo_step,ik,forces,forces_ref,speed,summary] [--ppo-run DIR]

Writes one file per check into --out:
  meshes.txt      Jaco collision boxes in PyBullet with the URDF's .dae meshes vs the .STL twins the MJCF uses
  fk.txt          Jaco link frames, MuJoCo vs PyBullet, 20 random joint settings (worst position / angle error)
  human.txt       seated human link frames, MuJoCo vs PyBullet, male and female
  servo.csv       same start pose and the same constant action for 10 steps in both simulators (no contact):
                  joint angles after each step, and the end-effector position difference
  servo_step.csv  MuJoCo arm servo alone: each joint's response to a 0.25 rad target step (the largest one
                  action can ask for), for kv 150 (used) and kv 200, against the first-order response of
                  PyBullet's motor; plus random-action rollouts with the arm armature removed
  ik.csv          initial-pose IK per seed (MuJoCo): target, success, restarts, reset time
  forces.csv      per seed: peak force on the human over 10 and over 200 random steps (MuJoCo)
  forces_pybullet.csv  the same protocol on the PyBullet reference (ScratchItchJaco-v1)
  forces_summary.txt  counts and peaks from forces.csv and forces_pybullet.csv (check `summary`)
  <ppo-run>/episode_summary.txt  training episodes and evaluation of a PPO run (check `summary` with --ppo-run)
  speed.txt       single-env steps per second with random actions (MuJoCo, and PyBullet if installed)
The PyBullet side runs the fork's own reference code (assistive_gym) where it can.
"""
import argparse
import csv
import importlib.util
import os
import sys
import time

import numpy as np
import mujoco

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(1, os.path.join(REPO, 'legacy'))  # assistive_gym (card #74)

from assistive_mujoco.core.scene import asset_path  # noqa: E402
from assistive_mujoco.core.transforms import quat_from_euler, xyzw_to_wxyz  # noqa: E402
from assistive_mujoco.envs.human_params import SITTING_POSE, human_params  # noqa: E402
from assistive_mujoco.envs.scratch_itch_envs import ScratchItchJacoEnv  # noqa: E402

REF_ASSETS = os.path.join(REPO, 'legacy', 'assistive_gym', 'envs', 'assets')


def rot_angle(q_a, q_b):
    dq = np.zeros(4)
    mujoco.mju_mulQuat(dq, np.array([q_a[0], -q_a[1], -q_a[2], -q_a[3]]), np.asarray(q_b, dtype=np.float64))
    return 2 * np.arctan2(np.linalg.norm(dq[1:]), abs(dq[0]))


def check_meshes(out, n_poses=20):
    """The MJCF replaces each COLLADA mesh by its STL twin. Load the reference URDF in PyBullet twice,
    once as is and once with the .dae names changed to .STL, and compare every link's collision AABB."""
    import re
    import tempfile
    import pybullet as p
    src = os.path.join(REF_ASSETS, 'jaco', 'j2s7s300_gym.urdf')
    with tempfile.TemporaryDirectory() as tmp:
        os.symlink(os.path.join(REF_ASSETS, 'jaco', 'meshes'), os.path.join(tmp, 'meshes'))
        stl = os.path.join(tmp, 'j2s7s300_stl.urdf')
        with open(src) as f_in, open(stl, 'w') as f_out:
            f_out.write(re.sub(r'\.dae"', '.STL"', f_in.read()))
        cid = p.connect(p.DIRECT)
        a = p.loadURDF(src, useFixedBase=True, physicsClientId=cid)
        b = p.loadURDF(stl, useFixedBase=True, basePosition=[0, 0, 0], physicsClientId=cid)
        p.setCollisionFilterGroupMask(b, -1, 0, 0, physicsClientId=cid)
        rng = np.random.default_rng(67)
        worst, n = 0.0, 0
        for _ in range(n_poses):
            for j in range(p.getNumJoints(a, physicsClientId=cid)):
                info = p.getJointInfo(a, j, physicsClientId=cid)
                if info[2] == p.JOINT_REVOLUTE:
                    q = rng.uniform(info[8], info[9])
                    p.resetJointState(a, j, q, physicsClientId=cid)
                    p.resetJointState(b, j, q, physicsClientId=cid)
            p.performCollisionDetection(physicsClientId=cid)
            for j in range(-1, p.getNumJoints(a, physicsClientId=cid)):
                box_a = np.array(p.getAABB(a, j, physicsClientId=cid))
                box_b = np.array(p.getAABB(b, j, physicsClientId=cid))
                worst = max(worst, float(np.abs(box_a - box_b).max()))
                n += 1
        p.disconnect(cid)
    with open(os.path.join(out, 'meshes.txt'), 'w') as f:
        f.write('Jaco URDF in PyBullet with .dae vs .STL collision meshes, %d random joint settings (seed 67), '
                'all links incl. base\n' % n_poses)
        f.write('link AABBs compared %d\nworst AABB corner difference %.3e m\n' % (n, worst))
    print('meshes', worst)


def check_fk(out):
    import pybullet as p
    cid = p.connect(p.DIRECT)
    body = p.loadURDF(os.path.join(REF_ASSETS, 'jaco', 'j2s7s300_gym.urdf'), useFixedBase=True, physicsClientId=cid)
    model = mujoco.MjModel.from_xml_path(asset_path('jaco', 'jaco.xml'))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(67)
    worst_p, worst_r, n = 0.0, 0.0, 0
    for _ in range(20):
        for j in range(p.getNumJoints(body, physicsClientId=cid)):
            info = p.getJointInfo(body, j, physicsClientId=cid)
            if info[2] == p.JOINT_REVOLUTE:
                q = rng.uniform(info[8], info[9])
                p.resetJointState(body, j, q, physicsClientId=cid)
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, info[1].decode())
                data.qpos[model.jnt_qposadr[jid]] = q
        mujoco.mj_kinematics(model, data)
        for j in range(p.getNumJoints(body, physicsClientId=cid)):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, p.getJointInfo(body, j, physicsClientId=cid)[12].decode())
            st = p.getLinkState(body, j, computeForwardKinematics=True, physicsClientId=cid)
            worst_p = max(worst_p, np.linalg.norm(np.array(st[4]) - data.xpos[bid]))
            worst_r = max(worst_r, rot_angle(xyzw_to_wxyz(st[5]), data.xquat[bid]))
            n += 1
    p.disconnect(cid)
    with open(os.path.join(out, 'fk.txt'), 'w') as f:
        f.write('Jaco link frames (15 links incl. fixed ones), 20 random joint settings within limits, seed 67\n')
        f.write('comparisons %d\nworst position error %.3e m\nworst orientation error %.3e rad\n' % (n, worst_p, worst_r))
    print('fk', worst_p, worst_r)


def check_human(out):
    import pybullet as p
    spec = importlib.util.spec_from_file_location('ref_hc', os.path.join(REPO, 'legacy', 'assistive_gym', 'envs', 'human_creation.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lines = ['seated human (ScratchItch pose), link frames MuJoCo vs PyBullet']
    for gender in ('male', 'female'):
        cid = p.connect(p.DIRECT)
        hc = mod.HumanCreation(cid, np_random=np.random.default_rng(0))
        body = hc.create_human(static=True, limit_scale=1.0, gender=gender)
        p.resetBasePositionAndOrientation(body, [0, 0.03, 0.89 if gender == 'male' else 0.86], [0, 0, 0, 1], physicsClientId=cid)
        params = human_params(gender)
        index = {j.name: j.pybullet_index for b in params.bodies for j in b.joints}
        pose = {index[k]: v for k, v in SITTING_POSE.items()}
        for j in range(p.getNumJoints(body, physicsClientId=cid)):
            p.resetJointState(body, j, pose.get(j, 0.0), 0, physicsClientId=cid)
        model = ScratchItchJacoEnv.compiled_model(gender)
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        wp, wr = 0.0, 0.0
        for b in params.bodies:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'human/' + b.name)
            if b.pybullet_link < 0:
                pos, orn = p.getBasePositionAndOrientation(body, physicsClientId=cid)
            else:
                st = p.getLinkState(body, b.pybullet_link, computeForwardKinematics=True, physicsClientId=cid)
                pos, orn = st[4], st[5]
            wp = max(wp, np.linalg.norm(np.array(pos) - data.xpos[bid]))
            wr = max(wr, rot_angle(xyzw_to_wxyz(orn), data.xquat[bid]))
        lines.append('%s: %d links, worst position error %.3e m, worst orientation error %.3e rad' % (gender, len(params.bodies), wp, wr))
        p.disconnect(cid)
    with open(os.path.join(out, 'human.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def check_servo(out, seed=0, steps=10):
    """Action meaning: both simulators start from the MuJoCo env's initial pose for `seed` and get the
    same constant action. PyBullet side: the reference Jaco alone at the same base pose, the reference's
    take_step logic (gain 0.1, force 200, 0.02 s x 5, gravity -9.81). No contacts in either run."""
    import pybullet as p
    env = ScratchItchJacoEnv()
    env.reset(seed=seed)
    q0 = env.robot_joint_angles()
    action = np.array([0.6, -0.4, 0.5, 0.8, -0.7, 0.3, 0.5])
    cid = p.connect(p.DIRECT)
    p.setTimeStep(0.02, physicsClientId=cid)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    body = p.loadURDF(os.path.join(REF_ASSETS, 'jaco', 'j2s7s300_gym.urdf'), useFixedBase=True,
                      basePosition=[-0.35, -0.3, 0.36], baseOrientation=p.getQuaternionFromEuler([0, 0, -np.pi / 2]),
                      flags=p.URDF_USE_SELF_COLLISION, physicsClientId=cid)
    arm = list(range(1, 8))
    lo = np.array([p.getJointInfo(body, j, physicsClientId=cid)[8] for j in arm])
    hi = np.array([p.getJointInfo(body, j, physicsClientId=cid)[9] for j in arm])
    for j, q in zip(arm, q0):
        p.resetJointState(body, j, q, physicsClientId=cid)
    for j in (9, 11, 13):  # gripper open position for scratch_itch, held by motors as in the reference
        p.resetJointState(body, j, 1.0, physicsClientId=cid)
        p.setJointMotorControl2(body, j, p.POSITION_CONTROL, targetPosition=1.0, positionGain=0.05, force=500, physicsClientId=cid)
    rows = []
    for k in range(1, steps + 1):
        # reference take_step
        q = np.array([s[0] for s in p.getJointStates(body, arm, physicsClientId=cid)])
        a = np.clip(action, -1, 1) * 0.05
        for _ in range(5):
            below, above = q + a < lo, q + a > hi
            a[below] = 0
            a[above] = 0
            q[below], q[above] = lo[below], hi[above]
            q += a
        p.setJointMotorControlArray(body, arm, p.POSITION_CONTROL, targetPositions=q, positionGains=[0.1] * 7,
                                    forces=[200.0] * 7, physicsClientId=cid)
        for _ in range(5):
            p.stepSimulation(physicsClientId=cid)
        q_pb = np.array([s[0] for s in p.getJointStates(body, arm, physicsClientId=cid)])
        ee_pb = np.array(p.getLinkState(body, 8, computeForwardKinematics=True, physicsClientId=cid)[4])
        obs, _, _, _, info = env.step(action.astype(np.float32))
        q_mj = env.robot_joint_angles()
        ee_mj = env.sim.site_pose(env.ee_site)[0]
        rows.append([k, round(k * 0.1, 2)] + list(q - q0) + list(q_pb - q0) + list(q_mj - q0) +
                    [float(np.abs(q_pb - q_mj).max()), float(np.linalg.norm(ee_pb - ee_mj)), info['total_force_on_human'],
                     len(p.getContactPoints(body, physicsClientId=cid))])
    p.disconnect(cid)
    env.close()
    header = (['step', 't_s'] + ['target_delta_%d' % i for i in range(1, 8)] + ['pybullet_delta_%d' % i for i in range(1, 8)] +
              ['mujoco_delta_%d' % i for i in range(1, 8)] + ['max_abs_joint_diff_rad', 'ee_pos_diff_m', 'mujoco_force_on_human',
                                                              'pybullet_contacts'])
    with open(os.path.join(out, 'servo.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    for r in rows:
        print('servo step %d: max joint diff %.4f rad, ee diff %.4f m' % (r[0], r[-4], r[-3]))


def _set_servo(env, kv, armature=None):
    m = env.sim.model
    kp = env.robot.servo_rate * kv
    m.actuator_gainprm[:, 0] = kp
    m.actuator_biasprm[:, 1] = -kp
    m.actuator_biasprm[:, 2] = -kv
    if armature is not None:
        m.dof_armature[env.robot_dofadr] = armature


def check_servo_step(out, step=0.25, seed=0):
    """Each arm joint alone gets a target `step` rad away from the seed-0 start (towards the inside of its
    range); fraction of the step reached after 1, 4, 10 and 20 substeps (5, 20, 50, 100 ms) and the
    largest overshoot of the joint velocity over the first-order value. PyBullet's motor gives
    1 - exp(-5 t). Then 5 random-action episodes with armature 0 on the arm joints."""
    from assistive_mujoco.core.sim import SimulationUnstable
    rows = []
    for kv in (150.0, 200.0):
        env = ScratchItchJacoEnv()
        env.reset(seed=seed)
        _set_servo(env, kv)
        m, d = env.sim.model, env.sim.data
        for j in range(7):
            env.reset(seed=seed)
            q0 = d.qpos[env.robot_qadr].copy()
            lo, hi = m.jnt_range[env.robot_joint_ids[j]] if m.jnt_limited[env.robot_joint_ids[j]] else (-np.inf, np.inf)
            sign = 1.0 if q0[j] + step <= hi else -1.0
            tgt = q0.copy()
            tgt[j] += sign * step
            d.ctrl[:] = tgt
            frac, peak_v, sat = {}, 0.0, 0
            for k in range(1, 21):
                mujoco.mj_step(m, d)
                f = sign * (d.qpos[env.robot_qadr[j]] - q0[j]) / step
                v = sign * d.qvel[env.robot_dofadr[j]]
                peak_v = max(peak_v, v / (5.0 * step))
                sat += abs(d.actuator_force[j]) >= env.robot.motor_force_limit - 1e-6
                if k in (1, 4, 10, 20):
                    frac[k] = f
            rows.append([kv, j + 1, '%.3f' % frac[1], '%.3f' % frac[4], '%.3f' % frac[10], '%.3f' % frac[20],
                         '%.2f' % peak_v, sat])
        env.close()
    first_order = [1 - np.exp(-5 * t) for t in (0.005, 0.02, 0.05, 0.1)]
    rows.append(['pybullet_first_order', 'all'] + ['%.3f' % x for x in first_order] + ['1.00', ''])
    # random actions with the arm armature removed
    lines = []
    for s in range(5):
        env = ScratchItchJacoEnv()
        env.reset(seed=s)
        _set_servo(env, env.robot.servo_kv, armature=0.0)
        env.action_space.seed(s)
        msg = 'stable for 200 steps'
        for k in range(200):
            try:
                env.step(env.action_space.sample())
            except SimulationUnstable:
                msg = 'unstable (BADQACC) in control step %d, t = %.1f s' % (k + 1, (k + 1) * 0.1)
                break
        lines.append('armature 0, kv %g, seed %d: %s' % (env.robot.servo_kv, s, msg))
        env.close()
    with open(os.path.join(out, 'servo_step.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['kv', 'joint', 'frac_5ms', 'frac_20ms', 'frac_50ms', 'frac_100ms',
                    'peak_velocity_over_first_order', 'substeps_at_force_limit'])
        w.writerows(rows)
    with open(os.path.join(out, 'servo_armature0.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    for r in rows:
        print(r)
    print('\n'.join(lines))


def check_ik(out, seeds=range(60)):
    env = ScratchItchJacoEnv()
    with open(os.path.join(out, 'ik.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed', 'gender', 'target_x', 'target_y', 'target_z', 'ik_success', 'restarts', 'reset_s'])
        for s in seeds:
            t = time.time()
            _, info = env.reset(seed=s)
            w.writerow([s, info['gender']] + ['%.6f' % v for v in env.target_ee_pos] +
                       [int(info['ik_success']), info['ik_restarts'], '%.3f' % (time.time() - t)])
    env.close()


def check_forces(out, seeds=range(100), long_steps=200):
    env = ScratchItchJacoEnv()
    with open(os.path.join(out, 'forces.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed', 'peak_force_10_steps', 'peak_force_%d_steps' % long_steps, 'steps_with_contact_on_human',
                    'peak_tool_force', 'scratch_rewards'])
        for s in seeds:
            env.reset(seed=s)
            env.action_space.seed(s)
            p10 = pk = 0.0
            ptool = 0.0
            contact_steps = 0
            for k in range(long_steps):
                _, _, _, _, info = env.step(env.action_space.sample())
                fh = info['total_force_on_human']
                pk = max(pk, fh)
                ptool = max(ptool, env.tool_force)
                contact_steps += fh > 0
                if k < 10:
                    p10 = pk
            w.writerow([s, '%.3f' % p10, '%.3f' % pk, contact_steps, '%.3f' % ptool, env.task_success])
    env.close()


def check_forces_ref(out, seeds=range(100), long_steps=200):
    """The same protocol on the PyBullet reference (ScratchItchJaco-v1)."""
    import gymnasium as gym
    import assistive_gym  # noqa: F401
    env = gym.make('ScratchItchJaco-v1').unwrapped
    with open(os.path.join(out, 'forces_pybullet.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed', 'peak_force_10_steps', 'peak_force_%d_steps' % long_steps, 'steps_with_contact_on_human',
                    'peak_tool_force', 'scratch_rewards'])
        for s in seeds:
            env.reset(seed=s)
            env.action_space.seed(s)
            p10 = pk = ptool = 0.0
            contact_steps = 0
            for k in range(long_steps):
                _, _, _, _, info = env.step(env.action_space.sample())
                fh = info['total_force_on_human']
                pk = max(pk, fh)
                ptool = max(ptool, env.tool_force)
                contact_steps += fh > 0
                if k < 10:
                    p10 = pk
            w.writerow([s, '%.3f' % p10, '%.3f' % pk, contact_steps, '%.3f' % ptool, env.task_success])
            f.flush()
    env.close()


def check_summary(out, ppo_run=None):
    """Summaries of files written by the other checks and by a PPO run (no simulation)."""
    import glob
    import pandas as pd
    lines = ['random-action protocol: reset(seed=s), action_space.seed(s), 200 steps of uniform random actions, seeds 0-99']
    for name, fname in (('mujoco ScratchItchJaco-v0', 'forces.csv'),
                        ('pybullet ScratchItchJaco-v1 (fork 2461ad5 code in this checkout)', 'forces_pybullet.csv')):
        d = pd.read_csv(os.path.join(out, fname))
        c10, c200 = d.columns[1], d.columns[2]
        lines += ['%s (%s, %d seeds)' % (name, fname, len(d)),
                  '  peak force on human, first 10 steps: max %.1f N, seeds > 0: %d, seeds > 1000 N: %d'
                  % (d[c10].max(), (d[c10] > 0).sum(), (d[c10] > 1000).sum()),
                  '  peak force on human, 200 steps:       max %.1f N, median %.1f N, seeds > 0: %d, seeds > 1000 N: %d'
                  % (d[c200].max(), d[c200].median(), (d[c200] > 0).sum(), (d[c200] > 1000).sum()),
                  '  steps with contact on human per episode: mean %.1f, max %d'
                  % (d.steps_with_contact_on_human.mean(), d.steps_with_contact_on_human.max()),
                  '  peak tool force: max %.1f N, seeds > 0: %d; episodes with a scratch: %d'
                  % (d.peak_tool_force.max(), (d.peak_tool_force > 0).sum(), (d.scratch_rewards > 0).sum())]
    with open(os.path.join(out, 'forces_summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    if ppo_run is None:
        return
    fs = sorted(glob.glob(os.path.join(ppo_run, 'monitor', '*.monitor.csv')))
    d = pd.concat([pd.read_csv(f, skiprows=1) for f in fs]).sort_values('t').reset_index(drop=True)
    ev = pd.read_csv(os.path.join(ppo_run, 'eval_5ep_seed100000.csv'))
    lines = ['source: %s/monitor/*.monitor.csv (%d workers), sorted by wall time t' % (ppo_run, len(fs)),
             'training episodes: %d, steps in completed episodes: %d' % (len(d), d.l.sum()),
             'episode return: min %.2f, max %.2f, median %.2f' % (d.r.min(), d.r.max(), d.r.median()),
             'episodes with return < -1e4: %d' % (d.r < -1e4).sum(),
             'median return first 20 episodes: %.2f; last 20: %.2f' % (d.r[:20].median(), d.r[-20:].median()),
             'eval (5 episodes, seeds 100000-100004): mean %.2f, population std %.2f, sample std %.2f, task success %d/5'
             % (ev['return'].mean(), ev['return'].std(ddof=0), ev['return'].std(ddof=1), (ev.task_success > 0).sum())]
    with open(os.path.join(ppo_run, 'episode_summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def check_speed(out, n_steps=2000):
    lines = []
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
    lines.append('mujoco ScratchItchJaco-v0: %d steps (%d resets included) in %.1f s = %.1f steps/s, one process' % (n_steps, resets, dt, n_steps / dt))
    env.close()
    try:
        import gymnasium as gym
        import assistive_gym  # noqa: F401
        penv = gym.make('ScratchItchJaco-v1').unwrapped
        penv.reset(seed=0)
        penv.action_space.seed(0)
        t = time.time()
        resets = 0
        for i in range(n_steps):
            _, _, term, trunc, _ = penv.step(penv.action_space.sample())
            if term or trunc:
                penv.reset()
                resets += 1
        dt = time.time() - t
        lines.append('pybullet ScratchItchJaco-v1: %d steps (%d resets included) in %.1f s = %.1f steps/s, one process' % (n_steps, resets, dt, n_steps / dt))
        penv.close()
    except Exception as e:  # noqa: BLE001
        lines.append('pybullet reference not run: %r' % (e,))
    with open(os.path.join(out, 'speed.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


CHECKS = dict(meshes=check_meshes, fk=check_fk, human=check_human, servo=check_servo, servo_step=check_servo_step, ik=check_ik, forces=check_forces,
              forces_ref=check_forces_ref, summary=check_summary, speed=check_speed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default=','.join(CHECKS))
    ap.add_argument('--ppo-run', default=None, help='PPO run folder for the summary check')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in args.only.split(','):
        t = time.time()
        if name == 'summary':
            check_summary(args.out, args.ppo_run)
        else:
            CHECKS[name](args.out)
        print('%s done in %.1f s' % (name, time.time() - t), flush=True)


if __name__ == '__main__':
    main()
