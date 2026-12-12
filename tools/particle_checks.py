"""Card #70: Feeding and Drinking on MuJoCo against upstream Assistive Gym (fb799c3), and their speed.

    python tools/particle_checks.py --reference DIR --out DIR [--only parity,paired,held,speed] [--time-step S]
        [--water rolling|frictionless] [--tasks feeding,drinking] [--robots Jaco,...]

--reference  output folder of the hub's experiments/files/2026-12-10-card70-upstream-ref/make_reference.py
             (resets.jsonl; paired and parity use its seeds), default $ASSISTIVE_UPSTREAM_REFERENCE_CARD70.
--out        files are written here; an existing file is never overwritten. Each run also writes
             provenance_<parts>.txt: commit, uncommitted files, MuJoCo version and the command.
--time-step  Feeding's physics step in s (the control step stays 0.1 s): why it is not upstream's 0.02.
--water      Drinking's water other than the port's (translation only, with friction): rolling = free
             bodies, as upstream's; frictionless = translation only without friction. Speed and behaviour.

Parts:
  parity  parity.csv  each upstream reset replayed (human draws, robot base and joints): the largest difference
                      of end effector, tool, mouth target and observation, per task and robot
  paired  paired.csv  from upstream's reset states (and its particles' places in the tool frame, its bowl), 200
                      random actions of np.random.RandomState(seed), seeds 0-4: one line per episode with the
                      columns of upstream's robot_episodes.csv
  held    held.csv    the port's own resets, seeds 0-4: particles within 1 cm of the tool after reset and after
                      50 zero-action steps
  speed   speed.txt   env steps per second (random actions, one process) and the particle count
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np
import gymnasium as gym
import mujoco

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import assistive_mujoco  # noqa: F401  (registers the ids)
from assistive_mujoco.core.transforms import multiply_transforms, xyzw_to_wxyz
from assistive_mujoco.envs.drinking import DrinkingEnv
from assistive_mujoco.envs.feeding import FeedingEnv

ROBOTS = ('Jaco', 'PR2', 'Baxter', 'Sawyer', 'Stretch', 'Panda')
TASKS = ('feeding', 'drinking')
DRAWS = ('gender', 'impairment', 'limit_scale', 'strength', 'tremors')
MARKS = (10, 25, 50, 100, 200)


def make(task, robot):
    return gym.make('assistive_mujoco/%s%s-v0' % (task.capitalize(), robot))


def open_new(out, name):
    path = os.path.join(out, name)
    if os.path.exists(path):
        raise SystemExit('refusing to overwrite %s' % path)
    return open(path, 'w', newline='' if name.endswith('.csv') else None)


def references(directory):
    with open(os.path.join(directory, 'resets.jsonl')) as fh:
        return [json.loads(line) for line in fh]


def replay_reset(env, r):
    """The env put into upstream's reset state ``r``: same draws, robot base and joints."""
    u = env.unwrapped
    draws = {k: r[k] for k in DRAWS}
    draws['head_angles'] = r['head_joints'][1:]
    env.reset(seed=r['seed'], options={'human_draws': draws})
    u.robot.set_base_pos_orient(np.array(r['base_pos']), xyzw_to_wxyz(r['base_quat']))
    u.sim.data.qpos[u.robot_qadr] = r['robot_joints']
    u.hold_initial_pose()
    u.sim.forward()
    u.update_targets()
    return u


def bowl_origin(r):
    """Where upstream's bowl is, as ``Bowl.place`` takes it: the record has PyBullet's base position,
    which is the centre of mass, 3 cm above the origin of the (upright) bowl."""
    return np.array(r['bowl_pos']) - [0.0, 0.0, 0.03]


def part_parity(args):
    refs = references(args.reference)
    with open_new(args.out, 'parity.csv') as fh:
        w = csv.writer(fh)
        w.writerow(['task', 'robot', 'seeds', 'ee_m', 'tool_m', 'tool_deg', 'target_m', 'obs_max'])
        for task in TASKS:
            for robot in ROBOTS:
                env, worst, rows = make(task, robot), np.zeros(5), [r for r in refs if (r['task'], r['robot']) == (task, robot)]
                for r in rows:
                    u = replay_reset(env, r)
                    obs, ref = u._get_obs().astype(np.float64), np.array(r['obs'])
                    n = len(obs)
                    for lo, hi in ((3, 7), (n - 5, n - 1)):      # tool and head quaternions: either sign
                        if np.dot(obs[lo:hi], ref[lo:hi]) < 0:
                            obs[lo:hi] *= -1
                    tool_pos, tool_quat = u.sim.site_pose(u.tool_tip_site)
                    angle = 2 * np.arccos(min(1.0, abs(float(np.dot(tool_quat, xyzw_to_wxyz(r['tool_quat']))))))
                    worst = np.maximum(worst, [np.linalg.norm(u.sim.site_pose(u.ee_site)[0] - r['ee_pos']),
                                               np.linalg.norm(tool_pos - r['tool_pos']), np.rad2deg(angle),
                                               np.linalg.norm(u.target_pos - r['target_pos']), np.abs(obs - ref).max()])
                w.writerow([task, robot, len(rows)] + ['%.3g' % v for v in worst])
                print(task, robot, ' '.join('%.3g' % v for v in worst), flush=True)
                env.close()


def part_paired(args):
    refs = {(r['task'], r['robot'], r['seed']): r for r in references(args.reference)}
    with open_new(args.out, 'paired.csv') as fh:
        w = csv.writer(fh)
        w.writerow(['task', 'robot', 'seed', 'held_1cm_at_reset'] + ['left_%d' % m for m in MARKS]
                   + ['task_success', 'force_max', 'force_mean', 'steps_with_force'])
        for task in args.tasks:
            for robot in args.robots:
                env = make(task, robot)
                for seed in range(5):
                    r = refs[task, robot, seed]
                    u = replay_reset(env, r)
                    if task == 'feeding':
                        u.bowl.place(bowl_origin(r))
                        u.sim.kinematics()
                    tool_pos, tool_quat = u.sim.site_pose(u.tool_tip_site)
                    u.particles.place([multiply_transforms(tool_pos, tool_quat, p, [1, 0, 0, 0])[0]
                                       for p in r['particles_tool_frame']])
                    u.sim.forward()
                    held = held_count(u)
                    rng = np.random.RandomState(seed)
                    left, forces = {}, []
                    for step in range(1, 201):
                        *_, info = env.step(rng.uniform(-1, 1, env.action_space.shape[0]).astype(np.float32))
                        forces.append(info['total_force_on_human'])
                        if step in MARKS:
                            left[step] = info['particles_in_play']
                    w.writerow([task, robot, seed, held] + [left[m] for m in MARKS]
                               + [u.task_success, '%.9g' % max(forces), '%.9g' % np.mean(forces),
                                  sum(f > 0 for f in forces)])
                    fh.flush()
                    print(task, robot, seed, held, left[200], '%.3g' % max(forces), flush=True)
                env.close()


def held_count(u, distance=0.01):
    positions = u.particles.positions()
    return sum(1 for k in range(u.particles.count) if not u.far_from_tool(k, positions[k], distance))


def part_held(args):
    with open_new(args.out, 'held.csv') as fh:
        w = csv.writer(fh)
        w.writerow(['task', 'robot', 'seed', 'particles', 'held_at_reset', 'held_after_50_zero_steps'])
        for task in args.tasks:
            for robot in args.robots:
                env = make(task, robot)
                u = env.unwrapped
                for seed in range(5):
                    env.reset(seed=seed)
                    at_reset = held_count(u)
                    for _ in range(50):
                        env.step(np.zeros(env.action_space.shape, dtype=np.float32))
                    w.writerow([task, robot, seed, u.particles.count, at_reset, held_count(u)])
                    fh.flush()
                    print(task, robot, seed, at_reset, held_count(u), flush=True)
                env.close()


def part_speed(args):
    with open_new(args.out, 'speed.txt') as fh:
        fh.write('assistive_mujoco, one process, 200 random steps (0.1 s each) after reset(seed=0); load average %s\n'
                 % (os.getloadavg(),))
        for task in args.tasks:
            for robot in args.robots:
                env = make(task, robot)
                u = env.unwrapped
                env.reset(seed=0)                                  # builds the model
                t0 = time.perf_counter()
                env.reset(seed=0)
                reset_s = time.perf_counter() - t0
                env.action_space.seed(0)
                actions = [env.action_space.sample() for _ in range(200)]
                t0 = time.perf_counter()
                for a in actions:
                    env.step(a)
                rate = len(actions) / (time.perf_counter() - t0)
                line = ('%-8s %-7s %2d particles, physics step %g s x %2d: %6.1f env steps/s, reset %.2f s\n'
                        % (task, robot, u.particles.count, u.time_step, u.n_substeps, rate, reset_s))
                fh.write(line)
                fh.flush()
                print(line, end='', flush=True)
                env.close()


PARTS = {'parity': part_parity, 'paired': part_paired, 'held': part_held, 'speed': part_speed}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--reference', default=os.environ.get('ASSISTIVE_UPSTREAM_REFERENCE_CARD70'))
    ap.add_argument('--only', default=','.join(PARTS))
    ap.add_argument('--tasks', default=','.join(TASKS))
    ap.add_argument('--robots', default=','.join(ROBOTS))
    ap.add_argument('--time-step', type=float)
    ap.add_argument('--water', choices=('rolling', 'frictionless'))
    args = ap.parse_args()
    args.tasks, args.robots = args.tasks.split(','), args.robots.split(',')
    names = args.only.split(',')
    if args.reference is None and {'parity', 'paired'} & set(names):
        ap.error('parity and paired need --reference')
    if args.time_step is not None:
        FeedingEnv.TIME_STEP, FeedingEnv.N_SUBSTEPS = args.time_step, int(round(0.1 / args.time_step))
    if args.water == 'rolling':                          # before the first model is built
        DrinkingEnv.PARTICLES_ROTATE = True
    elif args.water == 'frictionless':
        DrinkingEnv.FRICTIONLESS_PARTICLES = True
    os.makedirs(args.out, exist_ok=True)
    git = lambda *a: subprocess.run(['git', '-C', REPO] + list(a), capture_output=True, text=True).stdout.strip()
    with open_new(args.out, 'provenance_%s.txt' % '_'.join(names)) as fh:
        fh.write('commit %s\nstatus %r\nmujoco %s\nargs %s\n'
                 % (git('rev-parse', 'HEAD'), git('status', '--short'), mujoco.__version__, ' '.join(sys.argv[1:])))
    for name in names:
        print('==', name, flush=True)
        PARTS[name](args)


if __name__ == '__main__':
    main()
