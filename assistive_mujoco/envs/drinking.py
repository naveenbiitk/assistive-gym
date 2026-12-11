"""Drinking on MuJoCo (card #70): the robot brings a cup of water (64 particles) to the mouth.

Port of upstream Assistive Gym's ``envs/drinking.py`` (``fb799c3``). What Feeding shares is in
``envs/mouth_task.py``. Drinking's own, as upstream:

* tool: the cup (``envs/agents/tool.py`` ``Cup``); motor gains of robot and person 0.005;
* engine: upstream sets ``numSubSteps=4`` and 10 solver iterations. The port steps 20 x 0.005 s per
  action (MuJoCo's solver and its 100 iterations stay) and emulates what the sub-steps do to
  Bullet's motors and force readings (``AssistiveMujocoEnv.BULLET_SUBSTEPS``): motors 4 times as
  fast and as strong, contact forces in the observation and reward a quarter of the true ones;
* water: 4 x 4 x 4 spheres inside the cup, settled for 1 s; water still inside the cup's cylinder
  is neither drunk nor spilled;
* reward: ``distance_weight * -|mouth - cup top| + action_weight * -|action| + cup_tilt_weight *
  -|cup roll - pi/2| + drinking_reward_weight * (10 per particle drunk - 1 per particle spilled) +
  preferences``; weights from ``config.ini``;
* success: at least ``task_success_threshold`` (0.75) of the water drunk.
"""
import numpy as np

from ..core.transforms import euler_from_quat, multiply_transforms, quat_from_euler
from .agents.jaco import Jaco
from .agents.tool import Cup
from .mouth_task import MouthTaskEnv

# drinking.py: the cup's frame turned upright, from the tool's base frame, and the ends of its cylinder
CUP_OFFSET = (0.0, 0.06, 0.0)
CUP_ROLL = np.pi / 2.0
CUP_TOP = (0.0, 0.0, -0.055)
CUP_BOTTOM = (0.0, 0.0, 0.07)
CUP_RADIUS = 0.05


def points_in_cylinder(pt1: np.ndarray, pt2: np.ndarray, radius: float, points: np.ndarray) -> np.ndarray:
    """Upstream ``Util.points_in_cylinder`` for many points."""
    axis = pt2 - pt1
    return (((points - pt1) @ axis >= 0) & ((points - pt2) @ axis <= 0)
            & (np.linalg.norm(np.cross(points - pt1, axis), axis=-1) <= radius * np.linalg.norm(axis)))


class DrinkingEnv(MouthTaskEnv):
    """The task; ``envs/drinking_envs.py`` has one class per robot."""
    task_name = 'drinking'
    robot_class = Jaco
    tool_class = Cup
    TIME_STEP = 0.005
    N_SUBSTEPS = 20
    BULLET_SUBSTEPS = 4
    MOTOR_GAIN = 0.005
    PARTICLE_KIND = 'water'
    PARTICLE_COUNT = 64
    FRICTIONLESS_PARTICLES = True      # speed (envs/agents/particles.py); Feeding keeps upstream's friction
    MOUTH_REWARD = 10.0
    SPILL_PENALTY = 1.0
    EE_TARGET = (-0.2, -0.5, 1.1)
    SETTLE_STEPS = 10

    def particle_positions(self, tool_pos: np.ndarray) -> np.ndarray:
        r = self.particles.radius
        return np.array([np.array([i * 2 * r - 0.02, j * 2 * r - 0.02, k * 2 * r + 0.075]) + tool_pos
                         for i in range(4) for j in range(4) for k in range(4)])

    def cup_frame(self):
        """(position, quaternion, top centre, bottom centre) of upstream's cup frame."""
        tool_pos, tool_quat = self.sim.site_pose(self.tool_tip_site)
        pos, quat = multiply_transforms(tool_pos, tool_quat, CUP_OFFSET, quat_from_euler([CUP_ROLL, 0, 0]))
        top = multiply_transforms(pos, quat, CUP_TOP, [1, 0, 0, 0])[0]
        bottom = multiply_transforms(pos, quat, CUP_BOTTOM, [1, 0, 0, 0])[0]
        return pos, quat, top, bottom

    def in_tool(self, positions: np.ndarray) -> np.ndarray:
        _, _, top, bottom = self.cup_frame()
        return points_in_cylinder(top, bottom, CUP_RADIUS, positions)

    def task_reward_terms(self, action, particle_reward: float) -> dict:
        _, quat, top, _ = self.cup_frame()
        return {
            'distance': self.config('distance_weight') * -float(np.linalg.norm(self.target_pos - top)),
            'action': self.config('action_weight') * -float(np.linalg.norm(action)),
            'tilt': self.config('cup_tilt_weight') * -float(abs(euler_from_quat(quat)[0] - np.pi / 2)),
            'water': self.config('drinking_reward_weight') * particle_reward,
        }
