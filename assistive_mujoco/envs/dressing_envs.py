"""Dressing with each of upstream's six robots (upstream ``envs/dressing_envs.py``)."""
from .agents.baxter import Baxter
from .agents.jaco import Jaco
from .agents.panda import Panda
from .agents.pr2 import PR2
from .agents.sawyer import Sawyer
from .agents.stretch import Stretch
from .dressing import DressingEnv


class DressingPR2Env(DressingEnv):
    robot_class = PR2


class DressingBaxterEnv(DressingEnv):
    robot_class = Baxter


class DressingSawyerEnv(DressingEnv):
    robot_class = Sawyer


class DressingJacoEnv(DressingEnv):
    robot_class = Jaco


class DressingStretchEnv(DressingEnv):
    robot_class = Stretch


class DressingPandaEnv(DressingEnv):
    robot_class = Panda
