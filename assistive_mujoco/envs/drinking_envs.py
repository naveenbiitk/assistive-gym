"""Drinking with each of upstream's six robots (upstream ``envs/drinking_envs.py``). ``<Robot>Env``: a static
person; ``<Robot>HumanEnv``: the person moves the head (upstream's cooperative ``*Human`` envs)."""
from .agents.baxter import Baxter
from .agents.jaco import Jaco
from .agents.panda import Panda
from .agents.pr2 import PR2
from .agents.sawyer import Sawyer
from .agents.stretch import Stretch
from .drinking import DrinkingEnv


class DrinkingPR2Env(DrinkingEnv):
    robot_class = PR2


class DrinkingBaxterEnv(DrinkingEnv):
    robot_class = Baxter


class DrinkingSawyerEnv(DrinkingEnv):
    robot_class = Sawyer


class DrinkingJacoEnv(DrinkingEnv):
    robot_class = Jaco


class DrinkingStretchEnv(DrinkingEnv):
    robot_class = Stretch


class DrinkingPandaEnv(DrinkingEnv):
    robot_class = Panda


class DrinkingPR2HumanEnv(DrinkingEnv):
    robot_class = PR2
    human_controllable = True


class DrinkingBaxterHumanEnv(DrinkingEnv):
    robot_class = Baxter
    human_controllable = True


class DrinkingSawyerHumanEnv(DrinkingEnv):
    robot_class = Sawyer
    human_controllable = True


class DrinkingJacoHumanEnv(DrinkingEnv):
    robot_class = Jaco
    human_controllable = True


class DrinkingStretchHumanEnv(DrinkingEnv):
    robot_class = Stretch
    human_controllable = True


class DrinkingPandaHumanEnv(DrinkingEnv):
    robot_class = Panda
    human_controllable = True
