"""Train and evaluate Assistive Gym policies with Stable-Baselines3 (PyTorch).

One trainer for the MuJoCo port and the PyBullet reference. It replaces the RLlib path that used
to live in the reference's learn.py (card #30) and moved here from ``assistive_gym/`` when that
package went to ``legacy/`` (card #74); ``python -m assistive_gym.train_sb3`` still runs it.
Single-agent envs only (the robot-only tasks such as ScratchItchJaco); the reference's cooperative
*Human-v1 envs return per-agent dicts and need a multi-agent trainer, which SB3 does not provide.

Usage:
    python -m assistive_mujoco.train_sb3 --config configs/ppo_scratchitch_jaco_mujoco.yaml --seed 0 --out runs/<name>
    python -m assistive_mujoco.train_sb3 --evaluate --model runs/<name>/model.zip --config <same yaml> --episodes 10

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

Optional config keys (card #73; all off by default):
    lr_schedule: linear        learning_rate falls linearly to 0; update j of N (0-based) uses (1 - j / N)
    normalize: {obs: true, reward: true, clip_obs: 10.0, clip_reward: 10.0}
                               VecNormalize; statistics saved as vecnormalize.pkl beside model.zip
                               (and beside each checkpoint); evaluation loads them
    time_limit_is_terminal: true   an episode cut at its step limit is reported as terminated, so PPO
                                   does not bootstrap from the last state
    log_episode_starts: true   starts/<rank>.csv: one row per training episode with a hash of its start
                               observation, to check from the run itself that workers differ
    torch_threads: 1           torch.set_num_threads in the training process
"""
import argparse, hashlib, importlib, importlib.util, os, platform, shutil, sys, time

import numpy as np
import yaml
import gymnasium as gym

DEFAULT_ENV_MODULE = 'assistive_gym'   # configs without env_module are the PyBullet reference's
LEGACY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'legacy')


def register_envs(module_name=None):
    """Import the package that registers the config's env ids (config key ``env_module``). The
    PyBullet reference (``assistive_gym``, no pybullet import until gym.make) is taken from
    ``legacy/`` when it is neither installed nor on the path. A spec with no origin is a bare
    folder of that name, such as a pull leaves behind with its ``__pycache__``: not the package."""
    name = module_name or DEFAULT_ENV_MODULE
    if name == DEFAULT_ENV_MODULE:
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            sys.path.append(LEGACY_DIR)
    return importlib.import_module(name)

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


class TimeLimitIsTerminal(gym.Wrapper):
    """Report a truncated episode as terminated (config key time_limit_is_terminal)."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated or truncated, False, info


class EpisodeStartLog(gym.Wrapper):
    """One CSV row per episode that is stepped: the SHA-256 and values of its start observation (config key
    log_episode_starts). A row is written at the first step, so a reset nothing follows (the factory's reset, which
    SB3 repeats with the same seed when training starts) is not an episode."""

    def __init__(self, env, path, env_module=None):
        super().__init__(env)
        self.path = path
        self.episode = 0
        self.pending = None
        module = sys.modules.get(env_module or DEFAULT_ENV_MODULE)
        with open(path, 'w') as f:
            f.write('# env_module %s from %s\n' % (env_module or DEFAULT_ENV_MODULE, getattr(module, '__file__', '?')))
            f.write('# assistive_gym from %s\n' % getattr(sys.modules.get('assistive_gym'), '__file__', 'not imported'))
            f.write('episode,seed,sha256,obs\n')

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        values = np.asarray(obs, dtype=np.float64)
        self.pending = ('' if seed is None else seed, hashlib.sha256(values.tobytes()).hexdigest(),
                        ' '.join('%.9g' % v for v in values))
        return obs, info

    def step(self, action):
        if self.pending is not None:
            with open(self.path, 'a') as f:
                f.write('%d,%s,%s,%s\n' % ((self.episode,) + self.pending))
            self.episode += 1
            self.pending = None
        return self.env.step(action)


def make_env(env_id, rank=0, seed=0, monitor_dir=None, env_module=None, terminal_time_limit=False, start_log_dir=None):
    """Factory for one env, wrapped in Monitor so episode returns are logged.
    `seed` is the run seed; the worker's env seed is worker_seed(seed, rank).
    `env_module` is imported in the worker so `env_id` is registered there."""
    from stable_baselines3.common.monitor import Monitor

    def _init():
        register_envs(env_module)
        env = gym.make(env_id)
        if terminal_time_limit:
            env = TimeLimitIsTerminal(env)
        if start_log_dir is not None:
            env = EpisodeStartLog(env, os.path.join(start_log_dir, '%d.csv' % rank), env_module)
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


VECNORMALIZE_FILE = 'vecnormalize.pkl'


def wrap_normalize(cfg, venv):
    """VecNormalize as the config's ``normalize`` key asks, or venv unchanged."""
    norm = cfg.get('normalize')
    if not norm:
        return venv
    from stable_baselines3.common.vec_env import VecNormalize
    return VecNormalize(venv, norm_obs=bool(norm.get('obs', True)), norm_reward=bool(norm.get('reward', True)),
                        clip_obs=float(norm.get('clip_obs', 10.0)), clip_reward=float(norm.get('clip_reward', 10.0)),
                        gamma=float(dict(cfg.get('algo_kwargs') or {}).get('gamma', 0.99)))


def linear_schedule(initial, rollout_fraction):
    """initial * (1 - j / N) at PPO update j of N. SB3 calls it after rollout j is collected, when
    progress_remaining is already 1 - (j + 1) / N, hence the added rollout_fraction = 1 / N."""
    def schedule(progress_remaining):
        return initial * min(1.0, max(0.0, progress_remaining + rollout_fraction))
    return schedule


def obs_normalizer(cfg, model_path):
    """Function applying the training run's saved observation statistics (frozen) to one observation."""
    norm = cfg.get('normalize')
    if not norm or not norm.get('obs', True):
        return lambda obs: obs
    folder, name = os.path.split(os.path.abspath(model_path))
    if name == 'model.zip':
        stats = os.path.join(folder, VECNORMALIZE_FILE)
    else:  # a checkpoint <prefix>_<steps>_steps.zip: CheckpointCallback saves <prefix>_vecnormalize_<steps>_steps.pkl
        prefix, steps = name[:-len('_steps.zip')].rsplit('_', 1)
        stats = os.path.join(folder, '%s_vecnormalize_%s_steps.pkl' % (prefix, steps))
    if not os.path.isfile(stats):
        sys.exit('The config normalises observations, but %s is missing.' % stats)
    import pickle
    with open(stats, 'rb') as f:
        vec = pickle.load(f)
    vec.training = False
    return vec.normalize_obs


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

    start_log_dir = None
    if cfg.get('log_episode_starts'):
        start_log_dir = os.path.join(out_dir, 'starts')
        os.makedirs(start_log_dir)
    if cfg.get('torch_threads'):
        import torch
        torch.set_num_threads(int(cfg['torch_threads']))
    fns = [make_env(env_id, rank=i, seed=seed, monitor_dir=monitor_dir, env_module=env_module,
                    terminal_time_limit=bool(cfg.get('time_limit_is_terminal')), start_log_dir=start_log_dir)
           for i in range(n_envs)]
    venv = SubprocVecEnv(fns, start_method='forkserver') if n_envs > 1 else DummyVecEnv(fns)
    if resume_from and (cfg.get('normalize') or cfg.get('lr_schedule')):
        sys.exit('Resuming is not supported with normalize or lr_schedule (statistics and schedule would restart).')
    venv = wrap_normalize(cfg, venv)

    if cfg.get('lr_schedule'):
        if cfg['lr_schedule'] != 'linear':
            sys.exit('lr_schedule must be linear, got %r' % cfg['lr_schedule'])
        kwargs = dict(cfg.get('algo_kwargs') or {})
        rollout = int(kwargs.get('n_steps', 2048)) * n_envs
        kwargs['learning_rate'] = linear_schedule(float(kwargs.get('learning_rate', 3e-4)),
                                                  rollout / float(cfg['total_timesteps']))
        model = build_model(dict(cfg, algo_kwargs=kwargs), seed, venv, resume_from)
    else:
        model = build_model(cfg, seed, venv, resume_from)
    model.set_logger(configure(out_dir, ['stdout', 'csv']))

    ckpt_every = int(cfg.get('checkpoint_every_steps', 0))
    callbacks = []
    if ckpt_every > 0:
        callbacks.append(CheckpointCallback(save_freq=max(ckpt_every // n_envs, 1),
                                            save_path=os.path.join(out_dir, 'checkpoints'), name_prefix=algo,
                                            save_vecnormalize=bool(cfg.get('normalize'))))
    t0 = time.time()
    model.learn(total_timesteps=int(cfg['total_timesteps']), callback=callbacks or None, progress_bar=False,
                reset_num_timesteps=not resume_from)
    if cfg.get('normalize'):  # before model.zip: its presence marks a finished run
        venv.save(os.path.join(out_dir, VECNORMALIZE_FILE))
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
    normalize = obs_normalizer(cfg, model_path)
    register_envs(cfg.get('env_module'))
    env = gym.make(cfg['env_id'])
    rows = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        done, ret, forces = False, 0.0, []
        while not done:
            action, _ = model.predict(normalize(obs), deterministic=True)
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
