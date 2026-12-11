"""The trainer moved to ``assistive_mujoco/train_sb3.py`` (card #74). This keeps the old module name
working: importing it gives that module, and ``python -m assistive_gym.train_sb3`` runs it."""
import sys

from assistive_mujoco import train_sb3 as _moved

if __name__ == '__main__':
    _moved.main()
else:
    sys.modules[__name__] = _moved
