"""Training and evaluation of the MuJoCo envs (upstream ``assistive_gym/learn.py``'s role):

    python -m assistive_mujoco.learn --seed 0 --out runs/<name>                        # PPO, ScratchItchJaco
    python -m assistive_mujoco.learn --config configs/<name>.yaml --seed 0 --out runs/<name>
    python -m assistive_mujoco.learn --evaluate --model runs/<name>/model.zip

The Stable-Baselines3 trainer is the fork's ``assistive_gym/train_sb3.py``, extended (card #67)
with the config key ``env_module``; nothing is copied here, and this passes it the arguments after
``--config <the MuJoCo ScratchItchJaco config>`` (a ``--config`` of your own comes later and wins).
``python -m assistive_gym.train_sb3 --config ...`` does the same.

The trainer imports ``env_module`` in the main process and in every SubprocVecEnv
worker, so ``assistive_mujoco/ScratchItchJaco-v0`` is registered there. Worker
seeds are ``seed * 1000 + rank`` and evaluation seeds start at 100000, as for the
PyBullet runs (card #60).
"""
import os
import sys

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs')


def default_config(task: str = 'scratchitch', robot: str = 'jaco', algo: str = 'ppo') -> str:
    """Path of the repo's PPO config for a MuJoCo task, e.g. configs/ppo_scratchitch_jaco_mujoco.yaml."""
    return os.path.join(CONFIG_DIR, '%s_%s_%s_mujoco.yaml' % (algo, task, robot))


def main(argv=None):
    from assistive_gym import train_sb3
    argv = list(sys.argv[1:] if argv is None else argv)
    train_sb3.main(['--config', default_config()] + argv)


if __name__ == '__main__':
    main()
