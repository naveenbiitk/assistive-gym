"""Load, reset and step every registered env of the MuJoCo port, or of the PyBullet reference.

Each env runs in its own subprocess (one at a time), so a crash or a segfault in
one env does not stop the sweep, and memory is returned between envs.

    python tools/env_sweep.py --out runs/<new folder>                            # assistive_mujoco/...-v0
    python tools/env_sweep.py --out runs/<new folder> --package assistive_gym    # legacy/, needs pybullet

Writes env_sweep.csv and env_sweep.md in --out, plus one log per env in logs/.
Per env, counted apart:

* API: gym.make; reset(seed=...) returns (obs, info); each random step returns a 5-tuple;
* space: the reset and step observations are inside observation_space (Box and Dict spaces;
  the port's cooperative *Human envs have a Dict of the robot's and the person's);
* seed: the same seed gives the same first observation (same shape and values) after the
  episode above;
* rollout: it also gives the same observations and rewards for the same actions.

Observations are copied, so an env that reuses its buffer cannot pass by aliasing. The API
result does not depend on the other checks. The exit code is 1 if any env fails any check.
"""
import argparse, copy, csv, json, os, subprocess, sys, time

TIMEOUT_S = 600
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGES = ('assistive_mujoco', 'assistive_gym')


def import_package(name):
    """Import `name` from this checkout (the reference is in legacy/), which registers its envs."""
    path = os.path.join(ROOT, 'legacy') if name == 'assistive_gym' else ROOT
    if path not in sys.path:
        sys.path.insert(0, path)
    __import__(name)


def registered_ids(package):
    import gymnasium as gym
    import_package(package)
    return sorted(k for k, spec in gym.registry.items() if str(spec.entry_point).startswith(package + '.'))


def check_one(env_id, steps, seed):
    import numpy as np
    import gymnasium as gym
    import_package('assistive_mujoco' if env_id.startswith('assistive_mujoco/') else 'assistive_gym')
    r = {'env_id': env_id, 'load_ok': False, 'reset_ok': False, 'step_ok': False, 'api_ok': False,
         'obs_in_space': '', 'seed_repeatable': '', 'rollout_repeatable': '', 'steps_done': 0, 'error': ''}

    def same(x, y):  # no broadcasting across shapes
        if isinstance(x, dict) or isinstance(y, dict):
            return (isinstance(x, dict) and isinstance(y, dict) and x.keys() == y.keys()
                    and all(same(x[k], y[k]) for k in x))
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        return bool(x.shape == y.shape and np.allclose(x, y))

    stage = 'make'
    try:
        t = time.time()
        env = gym.make(env_id)
        r['load_ok'] = True
        stage = 'reset'
        out = env.reset(seed=seed)
        assert isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict), 'reset did not return (obs, info)'
        # Copy: an env may return the same buffer from every reset or step, and the seed checks compare against these.
        obs0 = copy.deepcopy(out[0])
        r['reset_ok'] = True
        r['reset_s'] = round(time.time() - t, 2)
        stage = 'step'
        env.action_space.seed(seed)
        # Box spaces (including empty ones such as HumanTesting's shape (0,)) and Dict spaces get the space and
        # seed checks.
        checked = isinstance(env.observation_space, (gym.spaces.Box, gym.spaces.Dict))
        in_space = bool(env.observation_space.contains(obs0)) if checked else None
        trace = []
        t = time.time()
        for i in range(steps):
            action = env.action_space.sample()
            res = env.step(action)
            assert isinstance(res, tuple) and len(res) == 5, 'step returned %d items, not 5' % len(res)
            obs, reward, terminated, truncated, info = res
            if checked:
                in_space = in_space and bool(env.observation_space.contains(obs))
                trace.append((copy.deepcopy(action), copy.deepcopy(obs), copy.deepcopy(reward)))
            r['steps_done'] = i + 1
            if terminated is True or truncated is True or (isinstance(terminated, dict) and terminated.get('__all__')):
                break
        r['step_ok'] = True
        r['step_s_per_step'] = round((time.time() - t) / max(r['steps_done'], 1), 4)
        r['obs_in_space'] = '' if in_space is None else in_space
        # API only: make, reset tuple, 5-tuple steps. Recorded before the repeat reset, whose result is the seed column.
        r['api_ok'] = True
        stage = 'seed'
        if checked:
            r['seed_repeatable'] = r['rollout_repeatable'] = False  # stay False if the repeat run raises
            obs_a, _ = env.reset(seed=seed)
            r['seed_repeatable'] = same(obs0, obs_a)
            repeats = r['seed_repeatable']
            for action, obs, reward in trace:
                obs_b, reward_b = env.step(action)[:2]
                repeats = repeats and same(obs, obs_b) and same(reward, reward_b)
            r['rollout_repeatable'] = repeats
        stage = 'close'
        env.close()
    except BaseException as e:  # noqa: BLE001 - record everything, including asserts
        r['error'] = '%s at %s: %s' % (type(e).__name__, stage, str(e).strip().splitlines()[-1][:200] if str(e).strip() else '')
    return r


CHECKS = (('api_ok', 'API'), ('obs_in_space', 'space'), ('seed_repeatable', 'seed'), ('rollout_repeatable', 'rollout'))


def counts(rows):
    """Envs passing each check, and all of them."""
    out = {name: sum(1 for r in rows if r.get(key) is True) for key, name in CHECKS}
    out['all'] = sum(1 for r in rows if all(r.get(key) is True for key, _ in CHECKS))
    return out


def write_report(out_dir, rows, package, steps, seed):
    cols = ['env_id', 'load_ok', 'reset_ok', 'step_ok', 'api_ok', 'obs_in_space', 'seed_repeatable',
            'rollout_repeatable', 'steps_done', 'reset_s', 'step_s_per_step', 'wall_s', 'error']
    with open(os.path.join(out_dir, 'env_sweep.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    n = counts(rows)
    yn = lambda v: 'yes' if v is True else ('no' if v is False else ('n/a' if v in ('', None) else str(v)))
    with open(os.path.join(out_dir, 'env_sweep.md'), 'w') as f:
        f.write('Of %d registered %s envs (%d steps, seed %d): %d pass the API check (load, reset tuple, 5-tuple '
                'steps); %d keep observations inside the declared space; %d repeat the first observation for the '
                'same seed; %d also repeat observations and rewards for the same actions; %d pass all four.\n\n'
                % (len(rows), package, steps, seed, n['API'], n['space'], n['seed'], n['rollout'], n['all']))
        f.write('| Env | Loads | Resets | Steps | Obs in space | Same seed, same obs | Same rollout | Error |\n'
                '|---|---|---|---|---|---|---|---|\n')
        for r in rows:
            f.write('| %s | %s | %s | %s | %s | %s | %s | %s |\n' % (
                r['env_id'], yn(r.get('load_ok')), yn(r.get('reset_ok')), yn(r.get('step_ok')),
                yn(r.get('obs_in_space')), yn(r.get('seed_repeatable')), yn(r.get('rollout_repeatable')),
                (r.get('error') or '').replace('|', '\\|')))
    return n


def positive_int(text):
    """argparse type: an integer of at least 1 (zero steps would report a pass for an env that never stepped)."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError('%r is not an integer' % text)
    if value < 1:
        raise argparse.ArgumentTypeError('must be at least 1, got %d' % value)
    return value


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--package', choices=PACKAGES, default=PACKAGES[0])
    p.add_argument('--steps', type=positive_int, default=10, help='steps per env, at least 1')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--one', default=None, help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.one:
        print('RESULT ' + json.dumps(check_one(args.one, args.steps, args.seed)))
        return

    ids = registered_ids(args.package)
    os.makedirs(os.path.join(args.out, 'logs'), exist_ok=True)
    rows = []
    for env_id in ids:
        t = time.time()
        log = os.path.join(args.out, 'logs', env_id.replace('/', '_') + '.log')
        try:
            proc = subprocess.run([sys.executable, os.path.abspath(__file__), '--out', args.out, '--steps', str(args.steps),
                                   '--seed', str(args.seed), '--one', env_id], capture_output=True, text=True, timeout=TIMEOUT_S)
            with open(log, 'w') as f:
                f.write(proc.stdout + '\n--- stderr ---\n' + proc.stderr)
            line = [l for l in proc.stdout.splitlines() if l.startswith('RESULT ')]
            if line:
                r = json.loads(line[-1][len('RESULT '):])
            else:
                tail = [l for l in proc.stderr.strip().splitlines() if l.strip()][-1:] or ['']
                r = {'env_id': env_id, 'load_ok': False, 'reset_ok': False, 'step_ok': False, 'api_ok': False,
                     'error': 'process exit %d: %s' % (proc.returncode, tail[0][:200])}
        except subprocess.TimeoutExpired:
            r = {'env_id': env_id, 'load_ok': '', 'reset_ok': '', 'step_ok': False, 'api_ok': False, 'error': 'timeout after %d s' % TIMEOUT_S}
        r['wall_s'] = round(time.time() - t, 1)
        rows.append(r)
        print('%-48s api=%-5s space=%-5s seed=%-5s rollout=%-5s %s' % (
            env_id, r.get('api_ok'), r.get('obs_in_space'), r.get('seed_repeatable'), r.get('rollout_repeatable'),
            r.get('error', '')), flush=True)

    n = write_report(args.out, rows, args.package, args.steps, args.seed)
    total = len(rows)
    print('%d/%d api, %d/%d space, %d/%d seed, %d/%d rollout, %d/%d all four'
          % (n['API'], total, n['space'], total, n['seed'], total, n['rollout'], total, n['all'], total))
    sys.exit(0 if total and n['all'] == total else 1)


if __name__ == '__main__':
    main()
