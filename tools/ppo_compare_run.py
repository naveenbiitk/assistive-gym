"""Card #73: train, evaluate and describe the physics of ScratchItchJaco with one code path for both simulators.

    python tools/ppo_compare_run.py train   --config configs/card73_ppo_scratchitch_jaco_<sim>.yaml --seed 0 --out <new dir> [--timesteps N]
                                       [--resume-from <run>/checkpoints/ppo_<steps>_steps.zip --part K] [--stop-after-updates N]
    python tools/ppo_compare_run.py checkpoint <run folder>...     # newest usable checkpoint of the folders (prints its path)
    python tools/ppo_compare_run.py check-eval <eval>.csv... [--episodes 100]   # exit 1 unless each file is a complete evaluation
    python tools/ppo_compare_run.py eval    --config <same> --out <new>.csv [--model <dir>/model.zip] [--policy deterministic|sampled|random]
    python tools/ppo_compare_run.py physics --config <same> --out <new>.json

<sim> is ``mujoco`` (venv ``~/venvs/assistive-mj``) or ``upstream`` (``~/venvs/agym-upstream-sb3``). Run from any
folder except the fork root, so that ``assistive_gym`` in the upstream venv is upstream's, not this fork's.
Training is ``assistive_mujoco/train_sb3.py``; this file only sets the import paths and adds the card's evaluation.
``--resume-from`` continues an interrupted run from a checkpoint as part K >= 1 (see that file's docstring); ``--timesteps``
changes the total (and with it the learning-rate schedule), ``--stop-after-updates`` only stops early.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np
import yaml

TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS)
UPSTREAM_MODULE = 'upstream_gym_env'


def setup(config_path):
    """Load the config and make the trainer (and, for the port, the fork's packages) importable, in workers too."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    sys.path.insert(0, os.path.join(ROOT, 'assistive_mujoco'))  # train_sb3 as a top-level module
    if cfg['env_module'] != UPSTREAM_MODULE:
        sys.path.insert(0, ROOT)
    import train_sb3
    return cfg, train_sb3


EVAL_COLUMNS = ['seed', 'return', 'steps', 'mean_force_N', 'peak_force_N', 'task_success', 'scratches', 'start_sha256']
FIRST_EVAL_SEED = 100000


def check_eval_csv(path, episodes=None, first_seed=FIRST_EVAL_SEED):
    """Problems with an evaluation file, as a list of strings (empty: the file is complete). Complete means: the header
    above, one row per held-out seed first_seed, first_seed+1, ... in order with no gap and no repeat, every field
    readable, and, when `episodes` is given, exactly that many rows. Nothing here needs the trainer or a simulator."""
    try:
        with open(path, newline='') as f:
            rows = list(csv.reader(f))
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        return ['%s: unreadable (%s)' % (path, e)]
    if not rows or rows[0] != EVAL_COLUMNS:
        return ['%s: header is not %s' % (path, ','.join(EVAL_COLUMNS))]
    rows = rows[1:]
    problems = []
    if not rows:
        problems.append('%s: no episodes' % path)
    for i, row in enumerate(rows):
        try:
            if len(row) != len(EVAL_COLUMNS):
                raise ValueError('%d fields' % len(row))
            if int(row[0]) != first_seed + i:
                raise ValueError('seed %s, expected %d' % (row[0], first_seed + i))
            for x in row[1:7]:
                float(x)
            if len(row[7]) != 64:
                raise ValueError('start hash')
        except ValueError as e:
            problems.append('%s: row %d: %s' % (path, i + 1, e))
            break
    if episodes is not None and len(rows) != episodes and not problems:
        problems.append('%s: %d episodes, expected %d' % (path, len(rows), episodes))
    return problems


def evaluate(cfg, trainer, args):
    """One row per held-out episode. Force is upstream's info['total_force_on_human'], read at each control step's
    end; mean_force is its mean over the episode's steps (as the paper code's enjoy_100trials.py), peak_force its
    largest value. scratches is the env's count; task_success is scratches >= 25 at the end."""
    import gymnasium as gym
    if args.first_seed < trainer.EVAL_SEED_OFFSET:
        sys.exit('Evaluation seeds must be >= %d.' % trainer.EVAL_SEED_OFFSET)
    if os.path.exists(args.out):
        sys.exit('%s exists; pick a new --out.' % args.out)
    trainer.register_envs(cfg['env_module'])
    env = gym.make(cfg['env_id'])
    model = normalize = None
    if args.policy != 'random':
        if not args.model:
            sys.exit('--policy %s needs --model' % args.policy)
        import torch
        from stable_baselines3 import PPO
        torch.set_num_threads(1)
        model = PPO.load(args.model, device='cpu')
        normalize = trainer.obs_normalizer(cfg, args.model)
    rows = []
    t0 = time.time()
    for episode in range(args.episodes):
        seed = args.first_seed + episode
        obs, info = env.reset(seed=seed)
        env.action_space.seed(seed)
        if args.policy == 'sampled':
            torch.manual_seed(seed)
        start = hashlib.sha256(np.asarray(obs, dtype=np.float64).tobytes()).hexdigest()
        total, forces, done = 0.0, [], False
        while not done:
            if model is None:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(normalize(obs), deterministic=args.policy == 'deterministic')
            obs, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            forces.append(float(info['total_force_on_human']))
            done = terminated or truncated
        rows.append([seed, '%.6f' % total, len(forces), '%.6f' % np.mean(forces), '%.6f' % np.max(forces),
                     int(info['task_success']), int(env.unwrapped.task_success), start])
    env.close()
    tmp = args.out + '.tmp'   # published whole or not at all: a cut leaves no file at args.out, never half of one
    with open(tmp, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(EVAL_COLUMNS)
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, args.out)
    dir_fd = os.open(os.path.dirname(os.path.abspath(args.out)), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    ret = np.array([float(r[1]) for r in rows])
    print('%s: %d episodes, return mean %.2f (sd %.2f), success %.0f %%, scratches mean %.2f, mean force %.3f N, %.0f s'
          % (args.out, len(rows), ret.mean(), ret.std(), 100 * np.mean([r[5] for r in rows]),
             np.mean([r[6] for r in rows]), np.mean([float(r[3]) for r in rows]), time.time() - t0))


# ---------------------------------------------------------------------- physics settings
def mujoco_physics(env):
    import mujoco
    from assistive_mujoco.core.sim import subtree_body_ids
    from assistive_mujoco.envs import human_creation as human_mod
    u = env.unwrapped
    m = u.sim.model
    tool = subtree_body_ids(m, u.tool_body)
    robot = [b for b in subtree_body_ids(m, u.robot_base_id) if b not in tool]
    # the live right arm: upstream's links 2 (right pectoral) onwards
    arm = subtree_body_ids(m, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, human_mod.body_name('right_pecs')))
    joint_acts = u.robot_actuators
    common = {
        'time_step_s': float(m.opt.timestep), 'substeps': u.n_substeps, 'control_period_s': u.control_dt,
        'episode_steps': env.spec.max_episode_steps, 'world_gravity_z': float(m.opt.gravity[2]),
        'action_dim': env.action_space.shape[0], 'obs_dim': env.observation_space.shape[0],
        'target_change_per_unit_action_rad': float(u.ACTION_SCALE * u.ACTION_REPEAT * np.max(u.robot.action_scale)),
        'robot_servo_gain_per_step': sorted(set(np.round(u.servo_rate[joint_acts] * m.opt.timestep, 9).tolist())),
        'robot_servo_force_Nm': sorted(set(m.actuator_forcerange[joint_acts, 1].tolist())),
        # without the base body: welded here (1 kg, no dof, so no dynamic effect), reported as 0 by Bullet's fixed base
        'robot_mass_without_base_kg': float(m.body_mass[[b for b in robot if b != u.robot_base_id]].sum()),
        'tool_mass_kg': float(m.body_mass[tool].sum()), 'live_right_arm_mass_kg': float(m.body_mass[arm].sum()),
        'robot_gravity': 'off (gravcomp)' if np.all(m.body_gravcomp[[b for b in robot if m.body_mass[b] > 0]] == 1) else 'on',
        'human_gravity': 'off (gravcomp)' if np.all(m.body_gravcomp[[b for b in arm if m.body_mass[b] > 0]] == 1) else 'on',
        'tool_gravity': 'off (gravcomp)' if np.all(m.body_gravcomp[[b for b in tool if m.body_mass[b] > 0]] == 1) else 'on',
    }
    detail = {
        'mujoco': mujoco.__version__, 'servo_rule': u.servo_rule,
        'integrator': int(m.opt.integrator), 'solver': int(m.opt.solver), 'solver_iterations': int(m.opt.iterations),
        'cone': int(m.opt.cone), 'human_total_mass_kg': float(m.body_mass[subtree_body_ids(
            m, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, human_mod.PREFIX + 'chest'))].sum()),
        'geom_sliding_friction_values': sorted(set(np.round(m.geom_friction[:, 0], 4).tolist())),
        'geom_solref_values': sorted({tuple(r) for r in np.round(m.geom_solref, 4).tolist()}),
        'note': 'floor friction is redrawn at every reset',
    }
    return common, detail


def upstream_physics(env):
    import pybullet as p
    u = env.unwrapped.env
    cid = u.id

    def links(body):
        out = {}
        for link in range(-1, p.getNumJoints(body, physicsClientId=cid)):
            info = p.getDynamicsInfo(body, link, physicsClientId=cid)
            out[link] = (info[0], info[1])
        return out

    robot, human, tool = links(u.robot.body), links(u.human.body), links(u.tool.body)
    engine = p.getPhysicsEngineParameters(physicsClientId=cid)
    live_arm = [l for l in u.human.right_arm_joints if l >= u.human.right_pecs]
    common = {
        'time_step_s': float(engine['fixedTimeStep']), 'substeps': u.frame_skip,
        'control_period_s': u.time_step * u.frame_skip, 'episode_steps': env.spec.max_episode_steps,
        'world_gravity_z': float(engine['gravityAccelerationZ']),
        'action_dim': env.action_space.shape[0], 'obs_dim': env.observation_space.shape[0],
        'target_change_per_unit_action_rad': 0.05 * u.frame_skip * u.robot.action_multiplier,
        'robot_servo_gain_per_step': sorted(set(np.atleast_1d(u.robot.motor_gains).tolist())),
        'robot_servo_force_Nm': sorted(set(np.atleast_1d(u.robot.motor_forces).tolist())),
        'robot_mass_without_base_kg': float(sum(v[0] for l, v in robot.items() if l != -1)),
        'tool_mass_kg': float(sum(v[0] for v in tool.values())),
        'live_right_arm_mass_kg': float(sum(human[l][0] for l in live_arm)),
        # PyBullet has no query for per-body gravity: from the source, scratch_itch.py lines 124-126 (card #84 probed the call)
        'robot_gravity': 'off (gravcomp)', 'human_gravity': 'off (gravcomp)', 'tool_gravity': 'off (gravcomp)',
    }
    detail = {
        'pybullet_api': p.getAPIVersion(), 'pybullet_file': p.__file__, 'assistive_gym_file': sys.modules['assistive_gym'].__file__,
        'engine': {k: engine[k] for k in sorted(engine)},
        'human_link_masses_nonzero_kg': {str(k): v[0] for k, v in human.items() if v[0] > 0},
        'robot_link_friction_values': sorted({round(v[1], 4) for v in robot.values()}),
        'human_link_friction_values': sorted({round(v[1], 4) for v in human.values()}),
        'tool_link_friction_values': sorted({round(v[1], 4) for v in tool.values()}),
        'per_body_gravity_note': 'robot, human and tool gravity are set to 0 per body at reset (source, not queryable)',
    }
    return common, detail


def physics(cfg, trainer, args):
    import gymnasium as gym
    if os.path.exists(args.out):
        sys.exit('%s exists; pick a new --out.' % args.out)
    trainer.register_envs(cfg['env_module'])
    env = gym.make(cfg['env_id'])
    env.reset(seed=args.first_seed)
    upstream = cfg['env_module'] == UPSTREAM_MODULE
    common, detail = (upstream_physics if upstream else mujoco_physics)(env)
    task = env.unwrapped.env if upstream else env.unwrapped
    common['reward_weights'] = {k: task.config(k) for k in
                                ('distance_weight', 'action_weight', 'scratch_reward_weight', 'task_success_threshold')}
    env.close()
    with open(args.out, 'w') as f:
        json.dump({'env_id': cfg['env_id'], 'reset_seed': args.first_seed, 'common': common, 'detail': detail},
                  f, indent=1, default=float)
    print(json.dumps(common, default=float))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('command', choices=('train', 'eval', 'physics', 'checkpoint', 'check-eval'))
    p.add_argument('runs', nargs='*', help='checkpoint: run folders to look in; check-eval: the evaluation CSVs')
    p.add_argument('--config')
    p.add_argument('--out')
    p.add_argument('--resume-from', default=None, help='train: a checkpoint zip to continue (needs --part)')
    p.add_argument('--part', type=int, default=0, help='train: part number of a continued run, 1 for the first continuation')
    p.add_argument('--stop-after-updates', type=int, default=None, help='train: stop after N updates (a trial)')
    p.add_argument('--seed', type=int, default=0, help='train: run seed')
    p.add_argument('--timesteps', type=int, default=None, help='train: override total_timesteps (benchmark, preflight)')
    p.add_argument('--model', default=None)
    p.add_argument('--policy', choices=('deterministic', 'sampled', 'random'), default='deterministic')
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--first-seed', type=int, default=FIRST_EVAL_SEED)
    args = p.parse_args(argv)
    if args.command == 'check-eval':  # exit 1 and say why when a file is not a complete evaluation
        problems = [x for path in args.runs for x in check_eval_csv(path, args.episodes, args.first_seed)]
        if problems:
            print('\n'.join(problems))
        sys.exit(1 if problems or not args.runs else 0)
    if args.command == 'checkpoint':  # prints the path, or nothing when no folder has a usable checkpoint
        sys.path[:0] = [ROOT, os.path.join(ROOT, 'assistive_mujoco')]
        import train_sb3
        print(train_sb3.latest_checkpoint(args.runs) or '')
        return
    if not args.config or not args.out:
        p.error('%s needs --config and --out' % args.command)
    cfg, trainer = setup(args.config)
    if args.command == 'train':
        if args.timesteps:
            cfg = dict(cfg, total_timesteps=args.timesteps)
        trainer.train(cfg, args.seed, args.out, resume_from=args.resume_from, part=args.part,
                      stop_after_updates=args.stop_after_updates)
    elif args.command == 'eval':
        evaluate(cfg, trainer, args)
    else:
        physics(cfg, trainer, args)


if __name__ == '__main__':
    main()
