"""Training entry points for the MuJoCo port.

Training goes through the existing Stable-Baselines3 trainer of the fork,
``assistive_gym/train_sb3.py``, extended (card #67) with the config key
``env_module``; nothing is copied here. Example:

    python -m assistive_gym.train_sb3 --config configs/ppo_scratchitch_jaco_mujoco.yaml --seed 0 --out runs/<name>

The trainer imports ``env_module`` in the main process and in every SubprocVecEnv
worker, so ``assistive_mujoco/ScratchItchJaco-v0`` is registered there. Worker
seeds are ``seed * 1000 + rank`` and evaluation seeds start at 100000, as for the
PyBullet runs (card #60).
"""
import os

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'configs')


def default_config(task: str = 'scratchitch', robot: str = 'jaco', algo: str = 'ppo') -> str:
    """Path of the repo's PPO config for a MuJoCo task, e.g. configs/ppo_scratchitch_jaco_mujoco.yaml."""
    return os.path.join(CONFIG_DIR, '%s_%s_%s_mujoco.yaml' % (algo, task, robot))
