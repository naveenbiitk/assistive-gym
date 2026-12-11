"""ScratchItch with each of upstream's six robots (upstream ``envs/scratch_itch_envs.py``)."""
from .agents.baxter import Baxter
from .agents.jaco import Jaco
from .agents.panda import Panda
from .agents.pr2 import PR2
from .agents.sawyer import Sawyer
from .agents.stretch import Stretch
from .scratch_itch import ScratchItchEnv


class ScratchItchPR2Env(ScratchItchEnv):
    robot_class = PR2


class ScratchItchBaxterEnv(ScratchItchEnv):
    robot_class = Baxter


class ScratchItchSawyerEnv(ScratchItchEnv):
    robot_class = Sawyer


class ScratchItchJacoEnv(ScratchItchEnv):
    robot_class = Jaco


class ScratchItchStretchEnv(ScratchItchEnv):
    robot_class = Stretch


class ScratchItchPandaEnv(ScratchItchEnv):
    robot_class = Panda
