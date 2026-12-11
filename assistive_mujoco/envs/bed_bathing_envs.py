"""BedBathing with each of upstream's six robots (upstream ``envs/bed_bathing_envs.py``): the left arm, a
static person."""
from .agents.baxter import Baxter
from .agents.jaco import Jaco
from .agents.panda import Panda
from .agents.pr2 import PR2
from .agents.sawyer import Sawyer
from .agents.stretch import Stretch
from .bed_bathing import BedBathingEnv


class BedBathingPR2Env(BedBathingEnv):
    robot_class = PR2


class BedBathingBaxterEnv(BedBathingEnv):
    robot_class = Baxter


class BedBathingSawyerEnv(BedBathingEnv):
    robot_class = Sawyer


class BedBathingJacoEnv(BedBathingEnv):
    robot_class = Jaco


class BedBathingStretchEnv(BedBathingEnv):
    robot_class = Stretch


class BedBathingPandaEnv(BedBathingEnv):
    robot_class = Panda
