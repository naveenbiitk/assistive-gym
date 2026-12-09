"""Train and evaluate Assistive Gym policies with Stable-Baselines3 (PyTorch).

Replaces the RLlib path that used to live in learn.py. Single-agent envs only
(the robot-only tasks such as ScratchItchJaco-v1); the cooperative *Human-v1
envs return per-agent dicts and need a multi-agent trainer, which SB3 does not
provide.

Usage:
    python -m assistive_gym.train_sb3 --config configs/ppo_scratchitch_jaco.yaml --seed 0 --out runs/<name>
    python -m assistive_gym.train_sb3 --evaluate --model runs/<name>/model.zip --config <same yaml> --episodes 10

All settings live in the YAML config; the command line only adds the seed and
the output folder. --seed is the run seed (default 0) when training, and the
first episode seed (default 100000, must be >= 100000) when evaluating. The
optional config key ``env_module`` names the package that registers ``env_id``
(default ``assistive_gym``; ``assistive_mujoco`` for the MuJoCo port, card #67);
it is imported in the trainer and in every worker.

The run folder must not exist yet (write log files next to it, not into it).
It gets: config.yaml (copy, with the seed), progress.csv (SB3 logger), monitor
CSVs (one per worker), model.zip (final checkpoint), checkpoints/ (periodic),
versions.txt. Worker env seeds are seed * 1000 + rank.
"""
import argparse, importlib, os, platform, shutil, sys, time

import numpy as np
import yaml
import gymnasium as gym

import assistive_gym  # noqa: F401  (registers the PyBullet envs; no pybullet import until gym.make)

DEFAULT_ENV_MODULE = 'assistive_gym'


def register_envs(module_name=None):
    """Import the package that registers the config's env ids (config key ``env_module``)."""
    return importlib.import_module(module_name or DEFAULT_ENV_MODULE)

ALGOS = ('ppo', 'sac')


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def _algo_class(name):
    from stable_baselines3 import PPO, SAC
    return {'ppo': PPO, 'sac': SAC}[name]


WORKER_SEED_STRIDE = 1000
EVAL_SEED_OFFSET = 100000


def worker_seed(seed, rank):
    """Env seed of worker `rank` in the run with base seed `seed`: disjoint across runs while rank < 1000."""
    return seed * WORKER_SEED_STRIDE + rank


def seed_workers(model, seed):
    """Queue the disjoint worker seeds for the first reset of learn().

    SB3 calls VecEnv.seed(model.seed) when it builds or loads a model
    (_setup_model -> set_random_seed), which queues seeds model.seed + idx for
    the next reset and so overrides the factory reset in make_env. Call this
    after creating or loading the model. worker_seed(seed, rank) is consecutive
    in rank, so VecEnv.seed(worker_seed(seed, 0)) queues exactly
    worker_seed(seed, 0..n_envs-1)."""
    return model.get_env().seed(worker_seed(seed, 0))


def make_env(env_id, rank=0, seed=0, monitor_dir=None, env_module=None):
    """Factory for one env, wrapped in Monitor so episode returns are logged.
    `seed` is the run seed; the worker's env seed is worker_seed(seed, rank).
    `env_module` is imported in the worker so `env_id` is registered there."""
    from stable_baselines3.common.monitor import Monitor

    def _init():
        register_envs(env_module)
        env = gym.make(env_id)
        if monitor_dir is not None:
            env = Monitor(env, os.path.join(monitor_dir, str(rank)), info_keywords=('task_success',))
        env.reset(seed=worker_seed(seed, rank))
        env.action_space.seed(worker_seed(seed, rank))
        return env
    return _init


def write_versions(path, env_module=None):
    import torch, stable_baselines3  # noqa: F401
    lines = [
        'python %s' % platform.python_version(),
        'platform %s' % platform.platform(),
        'numpy %s' % np.__version__,
        'gymnasium %s' % gym.__version__,
        'stable_baselines3 %s' % stable_baselines3.__version__,
        'torch %s (cuda available: %s)' % (torch.__version__, torch.cuda.is_available()),
        'env_module %s' % (env_module or DEFAULT_ENV_MODULE),
    ]
    try:  # the PyBullet reference
        import pybullet
        lines.append('pybullet API %s' % pybullet.getAPIVersion())
    except ImportError:
        lines.append('pybullet not installed')
    try:  # the MuJoCo port (card #67)
        import mujoco
        lines.append('mujoco %s' % mujoco.__version__)
    except ImportError:
        lines.append('mujoco not installed')
    try:
        import keras
        lines.append('keras %s (backend %s)' % (keras.__version__, keras.backend.backend()))
    except Exception as e:  # keras is only needed by the human arm-limit model
        lines.append('keras unavailable: %r' % e)
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def build_model(cfg, seed, venv, resume_from=None):
    """New model on venv with run seed `seed`, or one loaded from `resume_from`; worker env seeds queued last."""
    algo = cfg['algo'].lower()
    if resume_from:
        # Continue from a checkpoint: weights and optimiser state are restored; total_timesteps more steps are run.
        # load() seeds torch and the envs with the checkpoint's seed; reseed with this run's seed.
        model = _algo_class(algo).load(resume_from, env=venv, device=cfg.get('device', 'auto'))
        if model.seed == seed:
            print('Warning: resuming with seed %d, the seed of the checkpoint\'s run, replays that run\'s training scenes.' % seed)
        model.seed = seed
        model.set_random_seed(seed)
    else:
        model = _algo_class(algo)(cfg.get('policy', 'MlpPolicy'), venv, seed=seed, device=cfg.get('device', 'auto'),
                                  policy_kwargs=dict(cfg.get('policy_kwargs') or {}), verbose=1,
                                  **dict(cfg.get('algo_kwargs') or {}))
    print('Worker env seeds for the first reset: %s' % list(seed_workers(model, seed)), flush=True)
    return model


def train(cfg, seed, out_dir, resume_from=None):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.logger import configure

    algo = cfg['algo'].lower()
    assert algo in ALGOS, 'algo must be one of %s' % (ALGOS,)
    env_id = cfg['env_id']
    env_module = cfg.get('env_module')
    register_envs(env_module)
    if 'Human' in env_id:
        sys.exit('%s is a cooperative (multi-agent) env; SB3 trains single-agent envs only.' % env_id)

    n_envs = int(cfg.get('n_envs', 1))
    if n_envs > WORKER_SEED_STRIDE or not 0 <= seed < EVAL_SEED_OFFSET // WORKER_SEED_STRIDE:
        sys.exit('Need n_envs <= %d and 0 <= seed < %d so training seeds stay disjoint and below the evaluation seeds.'
                 % (WORKER_SEED_STRIDE, EVAL_SEED_OFFSET // WORKER_SEED_STRIDE))
    try:
        # Exclusive: an existing folder (even empty) or a concurrent run on the same path is refused
        os.makedirs(out_dir)
    except FileExistsError:
        sys.exit('Run folder %s already exists; pick a new --out (stale Monitor files would mix into plots).' % out_dir)
    cfg = dict(cfg, seed=seed)
    with open(os.path.join(out_dir, 'config.yaml'), 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    write_versions(os.path.join(out_dir, 'versions.txt'), env_module)
    monitor_dir = os.path.join(out_dir, 'monitor')
    os.makedirs(monitor_dir, exist_ok=True)

    fns = [make_env(env_id, rank=i, seed=seed, monitor_dir=monitor_dir, env_module=env_module) for i in range(n_envs)]
    venv = SubprocVecEnv(fns, start_method='forkserver') if n_envs > 1 else DummyVecEnv(fns)

    model = build_model(cfg, seed, venv, resume_from)
    model.set_logger(configure(out_dir, ['stdout', 'csv']))

    ckpt_every = int(cfg.get('checkpoint_every_steps', 0))
    callbacks = []
    if ckpt_every > 0:
        callbacks.append(CheckpointCallback(save_freq=max(ckpt_every // n_envs, 1),
                                            save_path=os.path.join(out_dir, 'checkpoints'), name_prefix=algo))
    t0 = time.time()
    model.learn(total_timesteps=int(cfg['total_timesteps']), callback=callbacks or None, progress_bar=False,
                reset_num_timesteps=not resume_from)
    model.save(os.path.join(out_dir, 'model.zip'))
    venv.close()
    print('Saved %s after %.1f s' % (os.path.join(out_dir, 'model.zip'), time.time() - t0))
    return os.path.join(out_dir, 'model.zip')


def evaluate(cfg, model_path, n_episodes, seed, out_csv=None):
    """Roll out the deterministic policy; print and optionally save per-episode results."""
    algo = cfg['algo'].lower()
    if seed < EVAL_SEED_OFFSET:
        sys.exit('Evaluation seed %d may replay training scenes (training uses seeds run_seed*%d+rank, below %d). Use --seed >= %d.'
                 % (seed, WORKER_SEED_STRIDE, EVAL_SEED_OFFSET, EVAL_SEED_OFFSET))
    model = _algo_class(algo).load(model_path, device=cfg.get('device', 'auto'))
    register_envs(cfg.get('env_module'))
    env = gym.make(cfg['env_id'])
    rows = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        done, ret, forces = False, 0.0, []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ret += float(reward)
            forces.append(info['total_force_on_human'])
            done = terminated or truncated
        rows.append((ep, seed + ep, ret, float(np.mean(forces)), int(info['task_success'])))
        print('episode %d (seed %d): return %.2f, mean force %.2f, task success %d' % rows[-1])
    env.close()
    rets = np.array([r[2] for r in rows])
    print('return mean %.2f std %.2f over %d episodes' % (rets.mean(), rets.std(), n_episodes))
    if out_csv:
        with open(out_csv, 'w') as f:
            f.write('episode,seed,return,mean_force_on_human,task_success\n')
            for r in rows:
                f.write('%d,%d,%.4f,%.4f,%d\n' % r)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description='Stable-Baselines3 training for Assistive Gym')
    p.add_argument('--config', required=True, help='YAML config (env_id, algo, total_timesteps, ...)')
    p.add_argument('--seed', type=int, default=None,
                   help='Training: run seed (default 0). Evaluation: first episode seed (default and minimum %d)' % EVAL_SEED_OFFSET)
    p.add_argument('--out', default=None, help='Run folder (default runs/<date>-<env>-<algo>-s<seed>)')
    p.add_argument('--evaluate', action='store_true', help='Evaluate --model instead of training')
    p.add_argument('--model', default=None, help='Path to a saved model.zip (for --evaluate)')
    p.add_argument('--episodes', type=int, default=10)
    p.add_argument('--eval-csv', default=None)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    if args.evaluate:
        if not args.model:
            p.error('--evaluate needs --model')
        evaluate(cfg, args.model, args.episodes, EVAL_SEED_OFFSET if args.seed is None else args.seed, args.eval_csv)
        return
    seed = 0 if args.seed is None else args.seed
    out = args.out or os.path.join('runs', '%s-%s-%s-s%d' % (time.strftime('%Y-%m-%d'), cfg['env_id'], cfg['algo'], seed))
    train(cfg, seed, out)


if __name__ == '__main__':
    main()
