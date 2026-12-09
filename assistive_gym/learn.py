"""Command-line front end kept for old commands (python -m assistive_gym.learn ...).

The RLlib path that used to live here was removed in card #30: it failed on
Ray 2.53 and Ray is no longer a dependency. Training now uses
Stable-Baselines3 through assistive_gym/train_sb3.py, which takes a YAML
config. This wrapper maps the old flags onto it.

    python -m assistive_gym.learn --env ScratchItchJaco-v1 --algo ppo --train --train-timesteps 50000 --seed 0
    python -m assistive_gym.learn --env ScratchItchJaco-v1 --algo ppo --evaluate --load-policy-path runs/<name>/model.zip
"""
import argparse, os, sys, time

from . import train_sb3


def main(argv=None):
    p = argparse.ArgumentParser(description='RL for Assistive Gym (Stable-Baselines3)')
    p.add_argument('--env', default='ScratchItchJaco-v1')
    p.add_argument('--algo', default='ppo', choices=train_sb3.ALGOS)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--config', default=None, help='YAML config; overrides --env/--algo/--train-timesteps')
    p.add_argument('--train', action='store_true')
    p.add_argument('--evaluate', action='store_true')
    p.add_argument('--render', action='store_true', help='Removed; use assistive_gym.env_viewer or train_sb3 --evaluate')
    p.add_argument('--train-timesteps', type=int, default=1000000)
    p.add_argument('--save-dir', default='./runs/')
    p.add_argument('--load-policy-path', default=None, help='Path to a model.zip (with --train: resume training from it)')
    p.add_argument('--eval-episodes', type=int, default=100)
    p.add_argument('--eval-seed', type=int, default=train_sb3.EVAL_SEED_OFFSET, help='First evaluation episode seed (>= %d)' % train_sb3.EVAL_SEED_OFFSET)
    args, _ = p.parse_known_args(argv)

    if 'Human' in args.env:
        sys.exit('Cooperative *Human envs need a multi-agent trainer; the RLlib path was removed (card #30).')
    if args.render:
        sys.exit('--render was removed with the RLlib path; use `python -m assistive_gym --env <id>` to view an env.')

    cfg = train_sb3.load_config(args.config) if args.config else {
        'env_id': args.env, 'algo': args.algo, 'total_timesteps': args.train_timesteps,
        'n_envs': 1, 'device': 'cpu', 'policy': 'MlpPolicy', 'policy_kwargs': {'net_arch': [100, 100]},
    }
    model_path = args.load_policy_path
    if args.train:
        if args.load_policy_path and not os.path.exists(args.load_policy_path):
            p.error('--load-policy-path %s does not exist' % args.load_policy_path)
        out = os.path.join(args.save_dir, '%s-%s-%s-s%d' % (time.strftime('%Y-%m-%d'), cfg['env_id'], cfg['algo'], args.seed))
        model_path = train_sb3.train(cfg, args.seed, out, resume_from=args.load_policy_path)
    if args.evaluate:
        if not model_path:
            p.error('--evaluate needs --load-policy-path (a model.zip) or --train')
        train_sb3.evaluate(cfg, model_path, args.eval_episodes, args.eval_seed)


if __name__ == '__main__':
    main()
