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
    checkpoint_every_steps: N  a checkpoint (policy, optimiser, and the VecNormalize statistics when normalising) at the
                               first update boundary at or after every N-th step, written after that update and
                               atomically, as checkpoints/ppo_<steps>_steps.zip and ppo_vecnormalize_<steps>_steps.pkl

Continuing an interrupted run (card #73; PPO only; ``train(..., resume_from=<checkpoint>, part=k)``, k >= 1):
    The checkpoint's policy, Adam state and VecNormalize statistics are restored, and the linear learning-rate schedule
    carries on over the config's total_timesteps. The step counter is set to the steps the policy was *trained* on
    (updates done x rollout size), which is below the checkpoint's own counter when it was written at the end of a
    rollout before that rollout's update (checkpoints of the earlier trainer). The new part writes its own run folder
    (progress.csv, monitor/, starts/, checkpoints/), plus resume.json with what was restored. Its worker envs start at
    seed * 1000 + 100 * k + rank, and torch is seeded with seed + 10000 * k: new scenes, never those of an earlier part.
    Not restorable: the envs' random streams and episodes in flight, the rollout buffer, SB3's episode-return window,
    and VecNormalize's running discounted return (starts at 0).
"""
import argparse, glob, hashlib, importlib, importlib.util, json, os, platform, re, shutil, sys, time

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
PART_SEED_STRIDE = 100      # part k >= 1 of a continued run: workers at seed * 1000 + 100 * k + rank
RESUME_RNG_STRIDE = 10000   # torch / numpy seed of part k: seed + 10000 * k
EVAL_SEED_OFFSET = 100000


def worker_seed(seed, rank, part=0):
    """Env seed of worker `rank` in part `part` of the run with base seed `seed`. Part 0 (a run from the start) uses
    seed * 1000 + rank; a continued run's part k (1..9, at most 100 workers) uses seed * 1000 + 100 * k + rank, so
    all seeds of all parts of all runs stay distinct while seed < 100, and below the evaluation seeds."""
    if part and not (0 <= rank < PART_SEED_STRIDE and 0 < part < WORKER_SEED_STRIDE // PART_SEED_STRIDE):
        raise ValueError('part %d, rank %d: need 0 < part < %d and rank < %d'
                         % (part, rank, WORKER_SEED_STRIDE // PART_SEED_STRIDE, PART_SEED_STRIDE))
    return seed * WORKER_SEED_STRIDE + part * PART_SEED_STRIDE + rank


def seed_workers(model, seed, part=0):
    """Queue the disjoint worker seeds for the first reset of learn().

    SB3 calls VecEnv.seed(model.seed) when it builds or loads a model
    (_setup_model -> set_random_seed), which queues seeds model.seed + idx for
    the next reset and so overrides the factory reset in make_env. Call this
    after creating or loading the model. worker_seed(seed, rank, part) is consecutive
    in rank, so VecEnv.seed(worker_seed(seed, 0, part)) queues exactly
    worker_seed(seed, 0..n_envs-1, part)."""
    return model.get_env().seed(worker_seed(seed, 0, part))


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


def make_env(env_id, rank=0, seed=0, monitor_dir=None, env_module=None, terminal_time_limit=False, start_log_dir=None,
             part=0):
    """Factory for one env, wrapped in Monitor so episode returns are logged.
    `seed` is the run seed; the worker's env seed is worker_seed(seed, rank, part).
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
        env.reset(seed=worker_seed(seed, rank, part))
        env.action_space.seed(worker_seed(seed, rank, part))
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


def build_model(cfg, seed, venv, resume_from=None, part=0):
    """New model on venv with run seed `seed`, or one loaded from `resume_from`; worker env seeds queued last.

    part 0 with `resume_from`: a plain continuation of a model.zip (weights and optimiser state; total_timesteps more
    steps are run). part >= 1: a checkpoint of an interrupted run, continued as described in the module docstring."""
    algo = cfg['algo'].lower()
    if resume_from and part:
        if algo != 'ppo':
            sys.exit('Continuing an interrupted run is implemented for PPO only.')
        kwargs = dict(cfg.get('algo_kwargs') or {})
        custom = {'learning_rate': kwargs['learning_rate']} if 'learning_rate' in kwargs else None
        model = _algo_class(algo).load(resume_from, env=venv, device=cfg.get('device', 'auto'), custom_objects=custom)
        rng_seed = seed + RESUME_RNG_STRIDE * part
        model.seed = rng_seed
        model.set_random_seed(rng_seed)
        rollout = model.n_steps * model.n_envs
        trained = (model._n_updates // model.n_epochs) * rollout   # steps the policy was trained on
        if model.num_timesteps != trained:
            print('Checkpoint step counter %d is not updates x rollout (%d x %d = %d): the last rollout was collected '
                  'but not trained on. The counter is set to %d.' % (model.num_timesteps, trained // rollout, rollout,
                                                                    trained, trained), flush=True)
            model.num_timesteps = trained
    elif resume_from:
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
    print('Worker env seeds for the first reset: %s' % list(seed_workers(model, seed, part)), flush=True)
    return model


VECNORMALIZE_FILE = 'vecnormalize.pkl'


def wrap_normalize(cfg, venv, stats_path=None):
    """VecNormalize as the config's ``normalize`` key asks, or venv unchanged. With `stats_path` (a checkpoint's
    ppo_vecnormalize_<steps>_steps.pkl) the saved running statistics are restored instead of starting empty."""
    norm = cfg.get('normalize')
    if not norm:
        return venv
    from stable_baselines3.common.vec_env import VecNormalize
    flags = dict(norm_obs=bool(norm.get('obs', True)), norm_reward=bool(norm.get('reward', True)),
                 clip_obs=float(norm.get('clip_obs', 10.0)), clip_reward=float(norm.get('clip_reward', 10.0)),
                 gamma=float(dict(cfg.get('algo_kwargs') or {}).get('gamma', 0.99)))
    if stats_path is None:
        return VecNormalize(venv, **flags)
    vec = VecNormalize.load(stats_path, venv)
    for key, want in flags.items():
        if getattr(vec, key) != want:
            sys.exit('%s was saved with %s=%r but the config says %r.' % (stats_path, key, getattr(vec, key), want))
    vec.training = True
    return vec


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


CHECKPOINT_RE = re.compile(r'^ppo_(\d+)_steps\.zip$')


def checkpoint_stats_path(checkpoint):
    """The VecNormalize file saved beside checkpoint ppo_<steps>_steps.zip."""
    folder, name = os.path.split(os.path.abspath(checkpoint))
    prefix, steps = name[:-len('_steps.zip')].rsplit('_', 1)
    return os.path.join(folder, '%s_vecnormalize_%s_steps.pkl' % (prefix, steps))


def latest_checkpoint(run_folders, normalised=True):
    """The newest usable checkpoint (most steps) in the ``checkpoints/`` of the given run folders, or None. Usable: the
    zip passes its CRC test and, if `normalised`, the statistics file beside it unpickles."""
    import pickle
    import zipfile
    found = []
    for folder in run_folders:
        for path in glob.glob(os.path.join(folder, 'checkpoints', 'ppo_*_steps.zip')):
            m = CHECKPOINT_RE.match(os.path.basename(path))
            if m:
                found.append((int(m.group(1)), path))
    for steps, path in sorted(found, reverse=True):
        try:
            with zipfile.ZipFile(path) as z:
                if z.testzip() is not None:
                    continue
            if normalised:
                with open(checkpoint_stats_path(path), 'rb') as f:
                    pickle.load(f)
        except Exception:  # half-written by a power cut, or missing: try the one before
            continue
        return path
    return None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _atomic(path, write):
    """Write through `write(tmp_path)` and rename, so a power cut never leaves a half-written `path`: the data is flushed
    to disk before the rename, and the folder entry after it."""
    tmp = path[:-len('.zip')] + '.tmp.zip' if path.endswith('.zip') else path + '.tmp'
    write(tmp)
    fd = os.open(tmp, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    dir_fd = os.open(os.path.dirname(os.path.abspath(path)), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _callbacks():
    """The trainer's two small SB3 callbacks (SB3 is imported lazily elsewhere in this module)."""
    from stable_baselines3.common.callbacks import BaseCallback

    class CheckpointAfterUpdate(BaseCallback):
        """Save a checkpoint at the first rollout start (that is, right after an update) at or beyond each multiple of
        `every` steps. Policy, optimiser and, when normalising, the statistics: at that moment they all belong to
        exactly num_timesteps steps. SB3's CheckpointCallback saves in the last step of a rollout, before its update."""

        def __init__(self, every, folder, name_prefix='ppo', save_stats=False):
            super().__init__()
            self.every, self.folder, self.prefix, self.save_stats = int(every), folder, name_prefix, save_stats
            self.last = 0

        def _on_training_start(self):
            self.last = self.num_timesteps // self.every   # nothing is saved at the start of a part

        def _on_rollout_start(self):
            k = self.num_timesteps // self.every
            if k <= self.last:
                return
            self.last = k
            os.makedirs(self.folder, exist_ok=True)
            if self.save_stats:  # statistics first: a zip with no statistics file is never offered for resuming
                _atomic(os.path.join(self.folder, '%s_vecnormalize_%d_steps.pkl' % (self.prefix, self.num_timesteps)),
                        self.model.get_vec_normalize_env().save)
            _atomic(os.path.join(self.folder, '%s_%d_steps.zip' % (self.prefix, self.num_timesteps)), self.model.save)

        def _on_step(self):
            return True

    class StopAfterUpdates(BaseCallback):
        """Stop `n` complete updates after training starts (a trial of a resume): at the first step of the next rollout."""

        def __init__(self, n):
            super().__init__()
            self.n, self.start = int(n), None

        def _on_training_start(self):
            self.start = self.num_timesteps

        def _on_step(self):
            rollout = self.model.n_steps * self.model.n_envs
            return self.num_timesteps <= self.start + self.n * rollout

    return CheckpointAfterUpdate, StopAfterUpdates


def describe_resume(model, venv, checkpoint, stats_path, part, saved_steps, cfg):
    """What was restored from the checkpoint, as plain numbers (written to resume.json)."""
    rollout = model.n_steps * model.n_envs
    opt = model.policy.optimizer
    adam_steps = sorted({float(v['step']) for v in opt.state_dict()['state'].values()})
    total = float(cfg['total_timesteps'])
    info = {'checkpoint': os.path.abspath(checkpoint), 'checkpoint_sha256': _sha256(checkpoint),
            'vecnormalize_file': stats_path, 'vecnormalize_sha256': _sha256(stats_path) if stats_path else None,
            'part': part, 'saved_num_timesteps': saved_steps, 'steps': int(model.num_timesteps),
            'updates_done': int(model._n_updates // model.n_epochs), 'rollout_steps': rollout,
            'adam_step_counts': adam_steps, 'optimizer_lr_last_update': [g['lr'] for g in opt.param_groups],
            'lr_of_next_update': float(model.lr_schedule(1.0 - (model.num_timesteps + rollout) / total)),
            'worker_seeds': [worker_seed(cfg['seed'], r, part) for r in range(model.n_envs)],
            'torch_seed': cfg['seed'] + RESUME_RNG_STRIDE * part}
    vec = model.get_vec_normalize_env()
    if vec is not None:
        info.update({'obs_rms_count': float(vec.obs_rms.count), 'ret_rms_count': float(vec.ret_rms.count),
                     'obs_rms_mean_first4': [float(x) for x in vec.obs_rms.mean[:4]],
                     'ret_rms_var': float(vec.ret_rms.var), 'running_return_accumulator_restarts_at_zero': True})
    return info


def train(cfg, seed, out_dir, resume_from=None, part=0, stop_after_updates=None):
    """Train into the new folder `out_dir`; returns the path of model.zip. `resume_from` with part 0: continue a
    model.zip for cfg['total_timesteps'] more steps. With part >= 1: continue a checkpoint of an interrupted PPO run up
    to cfg['total_timesteps'] in all (module docstring). `stop_after_updates`: stop after that many updates (a trial)."""
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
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
    continuing = bool(resume_from and part)
    stats_path = None
    if continuing:
        if algo != 'ppo':
            sys.exit('Continuing an interrupted run is implemented for PPO only.')
        if n_envs > PART_SEED_STRIDE or not 0 < part < WORKER_SEED_STRIDE // PART_SEED_STRIDE:
            sys.exit('Need n_envs <= %d and 0 < part < %d to continue a run.' % (PART_SEED_STRIDE, WORKER_SEED_STRIDE // PART_SEED_STRIDE))
        if cfg.get('normalize'):
            stats_path = checkpoint_stats_path(resume_from)
            if not os.path.isfile(stats_path):
                sys.exit('The config normalises, but %s is missing.' % stats_path)
        resume_from = os.path.abspath(resume_from)
    elif part:
        sys.exit('part %d needs resume_from.' % part)
    if resume_from and not continuing and (cfg.get('normalize') or cfg.get('lr_schedule')):
        sys.exit('Resuming a model.zip is not supported with normalize or lr_schedule; use a checkpoint and a part number.')
    try:
        # Exclusive: an existing folder (even empty) or a concurrent run on the same path is refused
        os.makedirs(out_dir)
    except FileExistsError:
        sys.exit('Run folder %s already exists; pick a new --out (stale Monitor files would mix into plots).' % out_dir)
    cfg = dict(cfg, seed=seed)
    if continuing:
        cfg['part'] = part
        cfg['resumed_from_checkpoint'] = resume_from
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
                    terminal_time_limit=bool(cfg.get('time_limit_is_terminal')), start_log_dir=start_log_dir, part=part)
           for i in range(n_envs)]
    venv = SubprocVecEnv(fns, start_method='forkserver') if n_envs > 1 else DummyVecEnv(fns)
    venv = wrap_normalize(cfg, venv, stats_path)

    if cfg.get('lr_schedule'):
        if cfg['lr_schedule'] != 'linear':
            sys.exit('lr_schedule must be linear, got %r' % cfg['lr_schedule'])
        kwargs = dict(cfg.get('algo_kwargs') or {})
        rollout = int(kwargs.get('n_steps', 2048)) * n_envs
        kwargs['learning_rate'] = linear_schedule(float(kwargs.get('learning_rate', 3e-4)),
                                                  rollout / float(cfg['total_timesteps']))
        model_cfg = dict(cfg, algo_kwargs=kwargs)
    else:
        model_cfg = cfg
    saved_steps = None
    if continuing:  # the counter as saved; build_model may lower it
        from stable_baselines3.common.save_util import load_from_zip_file
        saved_steps = int(load_from_zip_file(resume_from, device='cpu', custom_objects={'learning_rate': 0.0})[0]['num_timesteps'])
    model = build_model(model_cfg, seed, venv, resume_from, part)
    if continuing:
        info = describe_resume(model, venv, resume_from, stats_path, part, saved_steps, model_cfg)
        with open(os.path.join(out_dir, 'resume.json'), 'w') as f:
            json.dump(info, f, indent=1)
        print('Resumed: %s' % json.dumps(info), flush=True)
    model.set_logger(configure(out_dir, ['stdout', 'csv']))

    ckpt_every = int(cfg.get('checkpoint_every_steps', 0))
    CheckpointAfterUpdate, StopAfterUpdates = _callbacks()
    callbacks = []
    if ckpt_every > 0:
        callbacks.append(CheckpointAfterUpdate(ckpt_every, os.path.join(out_dir, 'checkpoints'), algo,
                                               save_stats=bool(cfg.get('normalize'))))
    if stop_after_updates:
        callbacks.append(StopAfterUpdates(stop_after_updates))
    steps = int(cfg['total_timesteps'])
    if continuing:  # learn() counts `steps` from the restored counter
        steps -= int(model.num_timesteps)
        if steps <= 0:
            sys.exit('The checkpoint is already at %d of %d steps.' % (model.num_timesteps, cfg['total_timesteps']))
    t0 = time.time()
    model.learn(total_timesteps=steps, callback=callbacks or None, progress_bar=False,
                reset_num_timesteps=not resume_from)
    # Both are published whole or not at all (a cut during the save leaves no model.zip, so the driver continues the run
    # from its last checkpoint). The statistics go first: model.zip's presence marks a finished run.
    if cfg.get('normalize'):
        _atomic(os.path.join(out_dir, VECNORMALIZE_FILE), venv.save)
    _atomic(os.path.join(out_dir, 'model.zip'), model.save)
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
