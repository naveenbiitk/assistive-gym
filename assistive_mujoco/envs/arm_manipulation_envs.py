"""ArmManipulation with five of upstream's robots (upstream ``envs/arm_manipulation_envs.py``): both arms of
the PR2 and the Baxter, the one arm of the Sawyer, the Jaco and the Panda; a static person.

No Stretch: upstream registers ``ArmManipulationStretch-v1``, but the Stretch's ``wheel_both`` joints
are 8 for 5 actions there, and the env raises at its first step (card #71 reference)."""
from .agents.baxter import Baxter
from .agents.jaco import Jaco
from .agents.panda import Panda
from .agents.pr2 import PR2
from .agents.sawyer import Sawyer
from .arm_manipulation import ArmManipulationEnv


class ArmManipulationPR2Env(ArmManipulationEnv):
    robot_class = PR2


class ArmManipulationBaxterEnv(ArmManipulationEnv):
    robot_class = Baxter


class ArmManipulationSawyerEnv(ArmManipulationEnv):
    robot_class = Sawyer


class ArmManipulationJacoEnv(ArmManipulationEnv):
    robot_class = Jaco


class ArmManipulationPandaEnv(ArmManipulationEnv):
    robot_class = Panda
