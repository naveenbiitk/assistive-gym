"""Where the PyBullet package ``assistive_gym`` is (card #74).

``assistive_gym`` is kept under ``legacy/``. The port still reads from it: at run time the
realistic arm-limit model and its weights (``envs/agents/human.py``); to build the assets, its
URDFs and meshes (``envs/assets/build.py``); in the parity tests and check tools, its URDFs, code
and ``config.ini``. In a checkout it is ``legacy/assistive_gym``; in a regular (not editable)
install it sits beside ``assistive_mujoco``.
"""
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CHECKOUT = os.path.join(_ROOT, 'legacy', 'assistive_gym')

REFERENCE_DIR = _CHECKOUT if os.path.isdir(_CHECKOUT) else os.path.join(_ROOT, 'assistive_gym')
REFERENCE_ASSETS = os.path.join(REFERENCE_DIR, 'envs', 'assets')
