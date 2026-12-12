"""Record episodes of a MuJoCo env with ``render_mode='rgb_array'`` (card #82).

    MUJOCO_GL=egl python tools/record_mujoco_video.py --out video.gif \\
        [--model runs/<run>/model.zip --algo ppo] [--env assistive_mujoco/ScratchItchJaco-v0] \\
        [--seed 100000] [--episodes 1] [--width 640 --height 360]

With ``--model`` the actions are the SB3 policy's deterministic actions, as in
``assistive_mujoco/train_sb3.py --evaluate``; without it they are random (``action_space`` seeded
with ``--seed``). Episode k is reset with seed ``--seed + k``. Writes:

* ``<out>`` (.gif): the frames (reset, then one per step) at the env's ``render_fps``, so it
  plays in real time; written with Pillow, so no ffmpeg is needed. Pillow stores two identical
  consecutive frames as one that lasts twice as long, so the file can hold fewer frames than
  were rendered (card #82's GIF: 201 rendered, 200 stored);
* ``<out stem>.csv``: one row per step: episode, seed, step, reward, total force on the human,
  task success;
* ``<out stem>.json``: inputs (env, model and its SHA-256, seed, fork commit, MUJOCO_GL) and,
  per episode, return, mean force, task success and the reset info.

Run from the fork root. On a headless machine set ``MUJOCO_GL=egl`` (or ``osmesa``).
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import gymnasium as gym  # noqa: E402

import assistive_mujoco  # noqa: E402,F401


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _commit():
    try:
        rev = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=REPO,
                               capture_output=True, text=True).stdout.strip()
        return rev + ('+uncommitted' if dirty else '')
    except OSError:
        return 'unknown'


def load_policy(path, algo):
    import stable_baselines3 as sb3
    classes = {'ppo': sb3.PPO, 'sac': sb3.SAC, 'td3': sb3.TD3, 'a2c': sb3.A2C, 'ddpg': sb3.DDPG}
    return classes[algo.lower()].load(path, device='cpu')


def save_gif(frames, path, fps):
    from PIL import Image
    images = [Image.fromarray(f) for f in frames]
    # one shared adaptive palette keeps the file small and the colours steady between frames
    palette = images[len(images) // 2].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    paletted = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    paletted[0].save(path, save_all=True, append_images=paletted[1:], duration=int(round(1000.0 / fps)),
                     loop=0, optimize=False, disposal=1)


def _play(env, policy, seed, episodes, frames, rows, summary):
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        frames.append(env.render())
        done, ret, forces, step = False, 0.0, [], 0
        while not done:
            if policy is not None:
                action, _ = policy.predict(obs, deterministic=True)
            else:
                action = env.action_space.sample()
            obs, reward, terminated, truncated, step_info = env.step(action)
            frames.append(env.render())
            step += 1
            ret += float(reward)
            forces.append(float(step_info['total_force_on_human']))
            rows.append((ep, seed + ep, step, float(reward), forces[-1], int(step_info['task_success'])))
            done = terminated or truncated
        summary.append({'episode': ep, 'seed': seed + ep, 'steps': step, 'return': ret,
                        'mean_force_on_human': float(np.mean(forces)), 'task_success': int(step_info['task_success']),
                        'reset_info': {k: (v if isinstance(v, (bool, int, float, str)) else str(v)) for k, v in info.items()}})
        print('episode %d (seed %d): return %.2f, mean force %.2f, task success %d'
              % (ep, seed + ep, ret, summary[-1]['mean_force_on_human'], summary[-1]['task_success']))


def record(env_id, out, model_path=None, algo='ppo', seed=100000, episodes=1, width=640, height=360):
    env = gym.make(env_id, render_mode='rgb_array', width=width, height=height)
    policy = load_policy(model_path, algo) if model_path else None
    env.action_space.seed(seed)
    frames, rows, summary = [], [], []
    try:
        _play(env, policy, seed, episodes, frames, rows, summary)
        fps = env.metadata['render_fps']
    finally:
        env.close()
    save_gif(frames, out, fps)
    stem = os.path.splitext(out)[0]
    with open(stem + '.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['episode', 'seed', 'step', 'reward', 'total_force_on_human', 'task_success'])
        for r in rows:
            w.writerow([r[0], r[1], r[2], '%.6f' % r[3], '%.6f' % r[4], r[5]])
    meta = {'env': env_id, 'model': os.path.abspath(model_path) if model_path else None,
            'model_sha256': _sha256(model_path) if model_path else None, 'algo': algo if model_path else 'random',
            'seed': seed, 'episodes': episodes, 'frames': len(frames), 'fps': fps, 'size': [height, width],
            'fork_commit': _commit(), 'MUJOCO_GL': os.environ.get('MUJOCO_GL'), 'gif': os.path.basename(out),
            'gif_bytes': os.path.getsize(out), 'results': summary}
    with open(stem + '.json', 'w') as f:
        json.dump(meta, f, indent=1)
    print('wrote %s (%d frames, %d bytes), %s.csv, %s.json' % (out, len(frames), meta['gif_bytes'], stem, stem))
    return meta


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--env', default='assistive_mujoco/ScratchItchJaco-v0')
    p.add_argument('--model', default=None, help='SB3 model.zip; random actions without it')
    p.add_argument('--algo', default='ppo')
    p.add_argument('--seed', type=int, default=100000)
    p.add_argument('--episodes', type=int, default=1)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=360)
    p.add_argument('--out', required=True, help='output .gif')
    args = p.parse_args(argv)
    if not args.out.endswith('.gif'):
        p.error('--out must end in .gif')
    if os.path.exists(args.out):
        p.error('%s exists; choose a new name' % args.out)
    record(args.env, args.out, args.model, args.algo, args.seed, args.episodes, args.width, args.height)


if __name__ == '__main__':
    main()
