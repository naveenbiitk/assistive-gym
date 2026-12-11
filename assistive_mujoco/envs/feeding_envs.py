"""Feeding with each of upstream's six robots (upstream ``envs/feeding_envs.py``). ``<Robot>Env``: a static
person; ``<Robot>HumanEnv``: the person moves the head (upstream's cooperative ``*Human`` envs)."""
from .agents.baxter import Baxter
from .agents.jaco import Jaco
from .agents.panda import Panda
from .agents.pr2 import PR2
from .agents.sawyer import Sawyer
from .agents.stretch import Stretch
from .feeding import FeedingEnv


class FeedingPR2Env(FeedingEnv):
    robot_class = PR2


class FeedingBaxterEnv(FeedingEnv):
    robot_class = Baxter


class FeedingSawyerEnv(FeedingEnv):
    robot_class = Sawyer


class FeedingJacoEnv(FeedingEnv):
    robot_class = Jaco


class FeedingStretchEnv(FeedingEnv):
    robot_class = Stretch


class FeedingPandaEnv(FeedingEnv):
    robot_class = Panda


class FeedingPR2HumanEnv(FeedingEnv):
    robot_class = PR2
    human_controllable = True


class FeedingBaxterHumanEnv(FeedingEnv):
    robot_class = Baxter
    human_controllable = True


class FeedingSawyerHumanEnv(FeedingEnv):
    robot_class = Sawyer
    human_controllable = True


class FeedingJacoHumanEnv(FeedingEnv):
    robot_class = Jaco
    human_controllable = True


class FeedingStretchHumanEnv(FeedingEnv):
    robot_class = Stretch
    human_controllable = True


class FeedingPandaHumanEnv(FeedingEnv):
    robot_class = Panda
    human_controllable = True
