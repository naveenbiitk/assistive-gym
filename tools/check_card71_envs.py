"""Card #71: sweep of BedBathing and ArmManipulation, per robot.

    python tools/check_card71_envs.py [--seeds 20] [--steps 200] [--out <file.csv>] [ids ...]

For every env and seed: a seeded reset, then random actions (``RandomState(seed)``) for ``--steps``
control steps. One row per episode: reset time, pose-search samples, the robot's and tool's distance
from the person at reset, the largest total force on the person and on the tool(s), the largest
joint speed of the robot, the time per step, wiped points or the best arm distance, and what went
wrong (``InitialPoseError``, ``SimulationUnstable``, a non-finite observation). Forces are those of
the state after each control step, not of the physics substeps between.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import gymnasium as gym                      # noqa: E402
import assistive_mujoco                      # noqa: E402
from assistive_mujoco.core.sim import SimulationUnstable          # noqa: E402
from assistive_mujoco.envs.agents.robot import InitialPoseError   # noqa: E402

FIELDS = ('env', 'seed', 'gender', 'impairment', 'status', 'reset_s', 'pose_samples', 'clearance_m',
          'reset_force_n', 'max_force_n', 'max_tool_force_n', 'max_robot_speed', 'step_ms', 'result')


def episode(env, env_id, seed, steps):
    u = env.unwrapped
    row = dict.fromkeys(FIELDS, '')
    row.update(env=env_id.split('/')[1], seed=seed, status='ok')
    try:
        t = time.time()
        obs, info = env.reset(seed=seed)
        row.update(reset_s=round(time.time() - t, 2), gender=u.gender, impairment=u.impairment,
                   pose_samples=info['init_pose_samples'], clearance_m=round(info['human_clearance'], 4),
                   reset_force_n=round(u.total_force_on_human, 2))
        rng = np.random.RandomState(seed)
        force, tool, speed, finite = 0.0, 0.0, 0.0, bool(np.isfinite(obs).all())
        t = time.time()
        for k in range(steps):
            obs, reward, _, _, info = env.step(rng.uniform(-1, 1, size=env.action_space.shape[0]).astype(np.float32))
            finite = finite and bool(np.isfinite(obs).all()) and np.isfinite(reward)
            force = max(force, u.total_force_on_human)
            if hasattr(u, 'tool_force'):
                tool = max(tool, u.tool_force)
            else:
                tool = max(tool, u.tool_right_force, u.tool_left_force)
            speed = max(speed, float(np.abs(u.sim.data.qvel[u.robot.dofadr]).max()))
        row.update(step_ms=round((time.time() - t) / steps * 1000, 2), max_force_n=round(force, 1),
                   max_tool_force_n=round(tool, 1), max_robot_speed=round(speed, 2),
                   result=info.get('wiped_points', round(info.get('best_arm_distance', 0.0), 3)))
        if not finite:
            row['status'] = 'non-finite'
    except (InitialPoseError, SimulationUnstable) as e:
        row['status'] = '%s: %s' % (type(e).__name__, e)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('ids', nargs='*')
    ap.add_argument('--seeds', type=int, default=20)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--out')
    args = ap.parse_args()
    ids = args.ids or list(assistive_mujoco.BED_BATHING_IDS + assistive_mujoco.ARM_MANIPULATION_IDS)
    rows = []
    for env_id in ids:
        env = gym.make(env_id if '/' in env_id else 'assistive_mujoco/%s-v0' % env_id)
        mine = [episode(env, env.spec.id, seed, args.steps) for seed in range(args.seeds)]
        env.close()
        rows += mine
        ok = [r for r in mine if r['status'] == 'ok']
        bad = [(r['seed'], r['status'][:80]) for r in mine if r['status'] != 'ok']
        if ok:
            column = lambda k: np.array([r[k] for r in ok], dtype=float)
            print('%-26s ok %2d/%d  reset %.2f s  step %.1f ms  reset force max %.1f N  peak force median %.1f max %.1f N  '
                  'tool max %.0f N  robot speed max %.1f  %s'
                  % (env.spec.id.split('/')[1], len(ok), len(mine), np.median(column('reset_s')),
                     np.median(column('step_ms')), column('reset_force_n').max(), np.median(column('max_force_n')),
                     column('max_force_n').max(), column('max_tool_force_n').max(), column('max_robot_speed').max(),
                     bad or ''), flush=True)
        else:
            print(env_id, bad, flush=True)
    if args.out:
        with open(args.out, 'w', newline='') as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
