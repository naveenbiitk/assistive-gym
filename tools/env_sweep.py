"""Load, reset and step every registered Assistive Gym env under the Gymnasium API.

Each env runs in its own subprocess (one at a time), so a crash or a PyBullet
segfault in one env does not stop the sweep, and memory is returned between envs.

    python tools/env_sweep.py --out runs/<date>-card30-env-sweep --steps 10 --seed 0

Writes env_sweep.csv and env_sweep.md in --out, plus one log per env in logs/.
Checks per env: gym.make; reset(seed=...) returns (obs, info); N random steps
each return a 5-tuple; obs inside observation_space (single-agent envs);
same seed gives the same first observation (same shape and values; the first
observation is copied, so an env that reuses its buffer cannot pass by aliasing).
The API result does not depend on the space or seed checks.
"""
import argparse, copy, csv, json, os, subprocess, sys, time

TIMEOUT_S = 600


def check_one(env_id, steps, seed):
    import numpy as np
    import gymnasium as gym
    import assistive_gym  # noqa: F401
    r = {'env_id': env_id, 'load_ok': False, 'reset_ok': False, 'step_ok': False, 'api_ok': False,
         'obs_in_space': '', 'seed_repeatable': '', 'steps_done': 0, 'error': ''}
    stage = 'make'
    try:
        t = time.time()
        env = gym.make(env_id)
        r['load_ok'] = True
        stage = 'reset'
        out = env.reset(seed=seed)
        assert isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict), 'reset did not return (obs, info)'
        # Copy: an env may return the same buffer from every reset or step, and the seed check compares against obs0.
        obs0 = copy.deepcopy(out[0])
        r['reset_ok'] = True
        r['reset_s'] = round(time.time() - t, 2)
        stage = 'step'
        env.action_space.seed(seed)
        # Box spaces (including empty ones such as HumanTesting's shape (0,)) get the space and seed checks;
        # dict-spaced cooperative envs do not.
        single = isinstance(env.observation_space, gym.spaces.Box)
        in_space = bool(env.observation_space.contains(obs0)) if single else None
        t = time.time()
        for i in range(steps):
            res = env.step(env.action_space.sample())
            assert isinstance(res, tuple) and len(res) == 5, 'step returned %d items, not 5' % len(res)
            obs, reward, terminated, truncated, info = res
            if single:
                in_space = in_space and bool(env.observation_space.contains(obs))
            r['steps_done'] = i + 1
            if terminated or truncated:
                break
        r['step_ok'] = True
        r['step_s_per_step'] = round((time.time() - t) / max(r['steps_done'], 1), 4)
        r['obs_in_space'] = '' if in_space is None else in_space
        # API only: make, reset tuple, 5-tuple steps. Recorded before the repeat reset, whose result is the seed column.
        r['api_ok'] = True
        stage = 'seed'
        if single:
            r['seed_repeatable'] = False  # stays False if the repeat reset raises
            obs_a, _ = env.reset(seed=seed)
            a, b = np.asarray(obs0, dtype=float), np.asarray(obs_a, dtype=float)
            r['seed_repeatable'] = bool(a.shape == b.shape and np.allclose(a, b))  # no broadcasting across shapes
        stage = 'close'
        env.close()
    except BaseException as e:  # noqa: BLE001 - record everything, including asserts
        r['error'] = '%s at %s: %s' % (type(e).__name__, stage, str(e).strip().splitlines()[-1][:200] if str(e).strip() else '')
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=10)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--one', default=None, help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.one:
        print('RESULT ' + json.dumps(check_one(args.one, args.steps, args.seed)))
        return

    import gymnasium as gym
    import assistive_gym  # noqa: F401
    ids = sorted(k for k, spec in gym.registry.items() if str(spec.entry_point).startswith('assistive_gym'))
    os.makedirs(os.path.join(args.out, 'logs'), exist_ok=True)
    rows = []
    for env_id in ids:
        t = time.time()
        log = os.path.join(args.out, 'logs', env_id + '.log')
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
        print('%-32s api_ok=%-5s space=%-5s seed=%-5s %s' % (env_id, r.get('api_ok'), r.get('obs_in_space'), r.get('seed_repeatable'), r.get('error', '')), flush=True)

    cols = ['env_id', 'load_ok', 'reset_ok', 'step_ok', 'api_ok', 'obs_in_space', 'seed_repeatable', 'steps_done',
            'reset_s', 'step_s_per_step', 'wall_s', 'error']
    with open(os.path.join(args.out, 'env_sweep.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    ok = sum(1 for r in rows if r.get('api_ok') is True)
    space_ok = sum(1 for r in rows if r.get('obs_in_space') is True)
    seed_ok = sum(1 for r in rows if r.get('seed_repeatable') is True)
    all_ok = sum(1 for r in rows if r.get('api_ok') is True and r.get('obs_in_space') is True and r.get('seed_repeatable') is True)
    yn = lambda v: 'yes' if v is True else ('no' if v is False else ('n/a' if v in ('', None) else str(v)))
    with open(os.path.join(args.out, 'env_sweep.md'), 'w') as f:
        f.write('Of %d registered envs (%d steps, seed %d): %d pass the API check (load, reset tuple, 5-tuple steps); '
                '%d keep observations inside the declared space; %d repeat the first observation for the same seed; '
                '%d pass all three.\n\n' % (len(rows), args.steps, args.seed, ok, space_ok, seed_ok, all_ok))
        f.write('| Env | Loads | Resets | Steps | Obs in space | Same seed, same obs | Error |\n|---|---|---|---|---|---|---|\n')
        for r in rows:
            f.write('| %s | %s | %s | %s | %s | %s | %s |\n' % (r['env_id'], yn(r.get('load_ok')), yn(r.get('reset_ok')), yn(r.get('step_ok')),
                                                         yn(r.get('obs_in_space')), yn(r.get('seed_repeatable')),
                                                         (r.get('error') or '').replace('|', '\\|')))
    print('%d/%d api, %d/%d space, %d/%d seed, %d/%d all three' % (ok, len(rows), space_ok, len(rows), seed_ok, len(rows), all_ok, len(rows)))


if __name__ == '__main__':
    main()
