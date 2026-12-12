"""Checks and measurements of Dressing on MuJoCo (card #72). Run from the repo root:

    python tools/dressing_checks.py pull    [--seeds N] [--robot Jaco] [--out FILE]
    python tools/dressing_checks.py drive   [--seeds N] [--robot Jaco] [--out FILE]
    python tools/dressing_checks.py variants [--seeds N] [--out FILE]
    python tools/dressing_checks.py rollout [--seeds N] [--first-seed S] [--steps 200] [--robot all] [--out FILE]
    python tools/dressing_checks.py speed   [--robot Jaco] [--out FILE]
    python tools/dressing_checks.py resets  [--seeds N] [--first-seed S] [--robot all] [--out FILE]

``pull`` moves the cloth's anchor along a scripted path (the hand end, the forearm, the elbow, up
the upper arm) while the robot holds still, so it tests the cloth and the reward terms, not the
robot's reach. ``drive`` has the robot follow the same path with actions, from IK. ``variants``
repeats ``pull`` (``--driven``: ``drive``) with one design choice of the sleeve changed at a time.
``--hold-mass`` changes the grip (``Sleeve.HOLD_MASS``; ``pin``: upstream's rigid anchor) for any command.

Cloth force on the person, everywhere in this file: the sum over the sleeve's contacts with the person of
the contacts' force norms, in N. ``rollout`` reports it two ways: ``at control steps`` is the value
``env.step`` reports (read from the state each control step ends in, which can miss a force that acted
during its ten physics substeps) and ``over substeps`` is the largest value of any physics substep
(``Simulator.on_substep``; the reading adds a little to the time per step, so ``rollout`` is not a speed
measurement: ``speed`` is). Cloth speed is the largest Euclidean norm of a vertex's velocity, read at
control steps like the edge stretch.
"""
import argparse
import itertools
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from assistive_mujoco.envs import dressing_envs  # noqa: E402
from assistive_mujoco.envs.agents.robot import InitialPoseError  # noqa: E402
from assistive_mujoco.envs.agents.sleeve import Sleeve  # noqa: E402
from assistive_mujoco.envs.human_params import human_params  # noqa: E402

ROBOTS = ('Jaco', 'PR2', 'Baxter', 'Sawyer', 'Stretch', 'Panda')
# N: the cloth force on the person, read over the physics substeps, that a random 200-step episode must stay
# under. A blow-up detector, not a safe force: nothing in the design limits the force. Chosen after the
# episodes of seeds 0-9 (largest 143.46 N over substeps; the test stream's Stretch seed 5: 212.18 N at
# control steps, 219.63 N over substeps), and fixed on 2026-12-12 before the independent sweep of
# INDEPENDENT_SEEDS was run (hub files/2026-12-12-card72-review1/threshold.md; card #72, review round 1).
CLOTH_FORCE_LIMIT = 300.0
INDEPENDENT_SEEDS = range(100, 120)


def make(robot='Jaco', **kwargs):
    return getattr(dressing_envs, 'Dressing%sEnv' % robot)(**kwargs)


def arm_points(env):
    return [env.sim.data.xpos[b].copy() for b in (env.shoulder_id, env.elbow_id, env.wrist_id)]


def dressing_path(shoulder, elbow, wrist, hand_radius, start, height=0.09, up_upper_arm=0.24, past_elbow=-0.03):
    """Waypoints of the point the sleeve is held at: from ``start`` to ``height`` above the arm's axis
    just beyond the hand, along the forearm to the elbow, round it and ``up_upper_arm`` towards the
    shoulder. The gripper is :attr:`Sleeve.HOLD_OFFSET` from that point."""
    unit = lambda v: v / np.linalg.norm(v)
    forearm = unit(elbow - wrist)
    upper = unit(shoulder - elbow)
    z = np.array([0.0, 0.0, 1.0])
    over_forearm = unit(z - np.dot(z, forearm) * forearm)
    over_upper = unit(z - np.dot(z, upper) * upper)
    hand_end = wrist - forearm * 2 * hand_radius
    return [np.asarray(start, dtype=np.float64),
            hand_end - forearm * 0.03 + over_forearm * height,
            elbow + forearm * past_elbow + over_forearm * height,
            elbow + over_upper * height + upper * 0.02,
            elbow + over_upper * height + upper * up_upper_arm]


def waypoint_positions(path, step):
    """One position per control step along ``path``, ``step`` metres apart or less."""
    out = []
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.extend(a + (b - a) * (k + 1) / n for k in range(n))
    return out


def pull(env, seed=0, height=0.09, step=0.005, options=None, record=None, **path_kwargs):
    """Reset and drag the anchor along :func:`dressing_path` with zero actions. Returns one dict per
    control step (the env's info plus the dressing progress); ``record(env, row)`` is called with each."""
    target = {}
    follow = type(env)._follow_gripper

    def scripted():
        if target:
            env.sleeve.move_anchor(target['pos'])
        else:
            follow(env)
    env._follow_gripper = scripted
    try:
        env.reset(seed=seed, options=options)
        shoulder, elbow, wrist = arm_points(env)
        radius = human_params(env.gender).hand_radius
        offset = np.array(env.sleeve.HOLD_OFFSET)
        start = env.start_ee_pos.copy()
        rows = []
        zero = np.zeros(env.action_space.shape)
        path = dressing_path(shoulder, elbow, wrist, radius, start + offset, height, **path_kwargs)
        for held in waypoint_positions(path, step):
            pos, before = held - offset, target.get('pos', start)     # the gripper's positions
            # move in equal parts over the control step's physics steps
            sub = {'k': 0}

            def moving(before=before, pos=pos):
                sub['k'] += 1
                env.sleeve.move_anchor(before + (pos - before) * min(1.0, sub['k'] / env.n_substeps))
            env.sim.substep_hooks[-1] = moving
            target['pos'] = pos
            obs, reward, _, _, info = env.step(zero)
            row = dict(info, obs=obs, reward=reward, progress=info['reward_terms']['dressing'] / env.config('dressing_reward_weight'))
            rows.append(row)
            if record is not None:
                record(env, row)
        return rows
    finally:
        del env._follow_gripper


def drive(env, seed=0, height=0.09, step=0.005, options=None, record=None, keep_orientation=True,
          **path_kwargs):
    """As :func:`pull`, but the robot does the moving: each control step, IK for the end effector's
    next waypoint (from the current pose; ``keep_orientation``: at the start orientation) and the
    action that takes the joints there, clipped to the action space. A scripted controller, to see
    whether the task can be done with the robot's reach and servos."""
    env.reset(seed=seed, options=options)
    shoulder, elbow, wrist = arm_points(env)
    radius = human_params(env.gender).hand_radius
    start, quat = env.sim.site_pose(env.ee_site)
    gain = env.ACTION_SCALE * env.ACTION_REPEAT * np.asarray(env.action_scale())
    rows = []
    offset = np.array(env.sleeve.HOLD_OFFSET)
    path = dressing_path(shoulder, elbow, wrist, radius, start + offset, height, **path_kwargs)
    targets = [held - offset for held in waypoint_positions(path, step)]     # the gripper's positions
    targets += [targets[-1]] * max(0, env.EPISODE_STEPS - len(targets))     # hold at the end of the path
    for pos in targets[:env.EPISODE_STEPS]:
        d = env.sim.data
        qpos = d.qpos.copy()
        q = d.qpos[env.robot_qadr].copy()
        q_goal, _, _ = env.ik.solve(pos, quat if keep_orientation else None, q, max_iters=30)
        d.qpos[:] = qpos
        env.sim.forward()
        obs, reward, _, _, info = env.step(np.clip((q_goal - q) / gain, -1, 1))
        ee = env.sim.data.site_xpos[env.ee_site]
        row = dict(info, obs=obs, reward=reward, progress=info['reward_terms']['dressing'] / env.config('dressing_reward_weight'),
                   lag=float(np.linalg.norm(ee - pos)))
        rows.append(row)
        if record is not None:
            record(env, row)
    return rows


def summary(rows):
    return {'steps': len(rows), 'forearm_steps': sum(r['forearm_in_sleeve'] for r in rows),
            'upperarm_steps': sum(r['upperarm_in_sleeve'] for r in rows),
            'best_progress': max(r['progress'] for r in rows), 'final_progress': rows[-1]['progress'],
            'success': rows[-1]['task_success'],
            'max_cloth_force_N': max(r['cloth_force_on_human_newtons'] for r in rows)}


def cmd_pull(args, out):
    env = make(args.robot)
    for seed in range(args.seeds):
        t = time.time()
        rows = pull(env, seed, height=args.height)
        s = summary(rows)
        out('seed %d %s %s: %s (%.1f s)' % (seed, env.gender, env.impairment,
            ' '.join('%s=%s' % (k, round(v, 3) if isinstance(v, float) else v) for k, v in s.items()), time.time() - t))
    env.close()


def cmd_drive(args, out):
    for robot in ROBOTS if args.robot == 'all' else (args.robot,):
        env = make(robot)
        if env.robot.placement == 'mobile':
            out('%s: not run (a mobile base: the scripted controller needs the arm IK it does not have)' % robot)
            env.close()
            continue
        successes = 0
        for seed in range(args.seeds):
            t = time.time()
            rows = drive(env, seed, height=args.height)
            s = summary(rows)
            successes += s['success']
            out('%s seed %d %s %s: %s max_total_force_N=%.2f lag_mean=%.3f lag_max=%.3f (%.1f s)' % (
                robot, seed, env.gender, env.impairment,
                ' '.join('%s=%s' % (k, round(v, 3) if isinstance(v, float) else v) for k, v in s.items()),
                max(r['total_force_on_human_newtons'] for r in rows), np.mean([r['lag'] for r in rows]),
                max(r['lag'] for r in rows), time.time() - t))
        out('%s: success %d of %d' % (robot, successes, args.seeds))
        env.close()


_VARIANT = itertools.count()


def variant_env(timestep=None, **sleeve):
    """The Jaco's env with a sleeve whose class attributes are ``sleeve`` and, if given, another
    physics step (the control step stays 0.1 s). A new class with a new name each time: compiled
    models are cached by the env class's name, and one name would share one model."""
    sleeve_class = type('VariantSleeve', (Sleeve,), sleeve)
    attrs = {'sleeve_class': sleeve_class}
    if timestep is not None:
        attrs.update(TIME_STEP=timestep, N_SUBSTEPS=int(round(0.1 / timestep)))
    return type('VariantEnv%d' % next(_VARIANT), (dressing_envs.DressingJacoEnv,), attrs)()


# the design choices of the sleeve, one change each against the env as registered
VARIANTS = (
    ('as registered', {}),
    ('physics step 0.02 s (the port\'s)', {'timestep': 0.02}),
    ('physics step 0.005 s', {'timestep': 0.005}),
    ('no bending tendons', {'BEND_STIFFNESS': 0.0, 'BEND_DAMPING': 0.0}),
    ('edge impedance 0.9 (MuJoCo\'s default)', {'EDGE_SOLIMP': (0.9, 0.95, 0.001, 0.5, 2.0)}),
    ('edge impedance 0.995', {'EDGE_SOLIMP': (0.995, 0.999, 0.001, 0.5, 2.0)}),
    ('five held vertices (two rings)', {'HELD': (11, 0, 1, 23, 12)}),
    ('rigid anchor (upstream\'s)', {'HOLD_MASS': None}),
    ('grip points of 0.001 kg', {'HOLD_MASS': 0.001}),
    ('grip points of 0.02 kg', {'HOLD_MASS': 0.02}),
    ('narrower sleeve (0.085 / 0.065 m)', {'BASE_RADIUS': 0.085, 'CUFF_RADIUS': 0.065}),
)


def cmd_variants(args, out):
    for name, overrides in VARIANTS:
        env = variant_env(**overrides)
        successes, best, force, stretch, steps = 0, [], [], [], 0
        t = time.time()
        for seed in range(args.seeds):
            peak = [0.0]
            rows = (drive if args.driven else pull)(
                env, seed, height=args.height,
                record=lambda e, r: peak.__setitem__(0, max(peak[0], edge_stretch(e))))
            s = summary(rows)
            steps += len(rows)
            successes += s['success']
            best.append(round(s['best_progress'], 2))
            force.append(round(s['max_cloth_force_N']))
            stretch.append(round(peak[0], 1))
        out('%-38s success %d/%d best_progress %s max_cloth_force_N %s max_edge_stretch %s (%.1f steps/s)' % (
            name, successes, args.seeds, best, force, stretch, steps / (time.time() - t)))
        env.close()


class SubstepPeak:
    """The largest cloth force on the person over the physics substeps (N): install as
    ``env.sim.on_substep`` after a reset (a reset makes a new simulator), which sees the contact forces
    that acted during each substep."""

    def __init__(self, env):
        self.env, self.peak = env, 0.0

    def __call__(self):
        force = sum(float(np.linalg.norm(f)) for _, _, f, _ in self.env.sleeve.contacts(self.env.human_geoms))
        self.peak = max(self.peak, force)


def vertex_speed(env):
    """The fastest cloth vertex's speed: the largest Euclidean norm of a vertex's velocity (m/s)."""
    return float(np.linalg.norm(env.sim.data.qvel[env.sleeve.dofadr], axis=-1).max())


def run_random_episode(env, seed, steps=200):
    """Reset with ``seed`` and take ``steps`` random actions (``RandomState(seed)``). Returns the episode's
    largest values: total force on the person, cloth force at control steps, cloth force over substeps,
    cloth speed (Euclidean per vertex), edge stretch, plus the seconds the reset and the steps took."""
    t = time.time()
    env.reset(seed=seed)
    reset_seconds = time.time() - t
    watch = SubstepPeak(env)
    env.sim.on_substep = watch
    rng = np.random.RandomState(seed)
    force = cloth = speed = stretch = 0.0
    t = time.time()
    try:
        for _ in range(steps):
            obs, reward, _, _, info = env.step(rng.uniform(-1, 1, env.action_space.shape))
            assert np.isfinite(obs).all() and np.isfinite(reward)
            force = max(force, info['total_force_on_human_newtons'])
            cloth = max(cloth, info['cloth_force_on_human_newtons'])
            speed = max(speed, vertex_speed(env))
            stretch = max(stretch, edge_stretch(env))
    finally:
        env.sim.on_substep = None
    return dict(force=force, cloth=cloth, substep=watch.peak, speed=speed, stretch=stretch, seconds=time.time() - t,
                reset_seconds=reset_seconds)


def cmd_rollout(args, out):
    robots = ROBOTS if args.robot == 'all' else (args.robot,)
    over = 0
    for robot in robots:
        env = make(robot)
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            r = run_random_episode(env, seed, args.steps)
            over += r['substep'] >= CLOTH_FORCE_LIMIT
            out('%s seed %d %s %s: reset %.2f s, %d steps %.1f steps/s with the substep reading, max force %.2f N (cloth at control steps %.2f N, '
                'cloth over substeps %.2f N), max cloth vertex speed at control steps %.2f m/s, max edge stretch %.3f' % (
                    robot, seed, env.gender, env.impairment, r['reset_seconds'], args.steps, args.steps / r['seconds'],
                    r['force'], r['cloth'], r['substep'], r['speed'], r['stretch']))
        env.close()
    out('episodes with a cloth force over substeps of %.0f N or more (CLOTH_FORCE_LIMIT): %d' % (CLOTH_FORCE_LIMIT, over))


def edge_stretch(env):
    """Largest relative length change of the flex's edges in the current state."""
    m, d, f = env.sim.model, env.sim.data, env.sleeve.flex_id
    adr, num = m.flex_edgeadr[f], m.flex_edgenum[f]
    rest = m.flexedge_length0[adr:adr + num]
    return float(np.abs(d.flexedge_length[adr:adr + num] / rest - 1).max())


def cmd_speed(args, out):
    for robot in ROBOTS if args.robot == 'all' else (args.robot,):
        env = make(robot)
        resets, steps = [], 0
        elapsed = 0.0
        rng = np.random.RandomState(0)
        for seed in range(args.seeds):
            t = time.time()
            env.reset(seed=seed)
            resets.append(time.time() - t)
            t = time.time()
            for _ in range(args.steps):
                env.step(rng.uniform(-1, 1, env.action_space.shape))
            elapsed += time.time() - t
            steps += args.steps
        out('%s: %.1f env steps/s over %d steps (random actions, one process); reset mean %.2f s, max %.2f s; load %s'
            % (robot, steps / elapsed, steps, np.mean(resets), np.max(resets),
               ' '.join('%.2f' % x for x in os.getloadavg())))
        env.close()


def cmd_resets(args, out):
    for robot in ROBOTS if args.robot == 'all' else (args.robot,):
        env = make(robot)
        failed, times, clearance, goals, speed, force, on_arm, genders = [], [], [], [], [], [], [], []
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            t = time.time()
            try:
                _, info = env.reset(seed=seed)
            except InitialPoseError:
                failed.append(seed)
                continue
            times.append(time.time() - t)
            clearance.append(info['human_clearance'])
            if info['toc_goals_reached'] is not None:
                goals.append(info['toc_goals_reached'])
            speed.append(vertex_speed(env))
            force.append(env.cloth_force_newtons)
            on_arm.append(bool(env.sleeve_state['forearm_in_sleeve']))
            genders.append(env.gender)
        in_sleeve = {g: '%d of %d' % (sum(a for a, h in zip(on_arm, genders) if h == g), genders.count(g))
                     for g in sorted(set(genders))}
        out('%s: %d of %d resets failed %s; reset mean %.2f s, max %.2f s; clearance min %.3f m; goals reached %s; '
            'after the settle: fastest cloth vertex %.2f m/s, cloth force max %.2f N; forearm already in the '
            'sleeve %s' % (
                robot, len(failed), args.seeds, failed, np.mean(times), np.max(times), np.min(clearance),
                '%s of 4' % {g: goals.count(g) for g in sorted(set(goals))} if goals else '-', max(speed), max(force),
                in_sleeve))
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['pull', 'drive', 'variants', 'rollout', 'speed', 'resets'])
    parser.add_argument('--robot', default='Jaco', choices=ROBOTS + ('all',))
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--first-seed', type=int, default=0, help='rollout, resets: the first of --seeds seeds')
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--height', type=float, default=0.09, help='anchor above the arm axis in pull (m)')
    parser.add_argument('--driven', action='store_true', help='variants: the robot follows the path (drive)')
    parser.add_argument('--hold-mass', default=None, help="Sleeve.HOLD_MASS in kg, or 'pin' (the rigid anchor)")
    parser.add_argument('--out', default=None, help='also write the lines to this file (must not exist)')
    args = parser.parse_args(argv)
    if args.hold_mass is not None:
        Sleeve.HOLD_MASS = None if args.hold_mass == 'pin' else float(args.hold_mass)
    handle = open(args.out, 'x') if args.out else None

    def out(line):
        print(line, flush=True)
        if handle:
            handle.write(line + '\n')
            handle.flush()
    out('# dressing_checks.py %s' % ' '.join(argv if argv is not None else sys.argv[1:]))
    {'pull': cmd_pull, 'drive': cmd_drive, 'variants': cmd_variants, 'rollout': cmd_rollout,
     'speed': cmd_speed, 'resets': cmd_resets}[args.command](args, out)


if __name__ == '__main__':
    main()
