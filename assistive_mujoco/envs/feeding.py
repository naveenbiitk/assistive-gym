"""Feeding on MuJoCo (card #70): the robot brings a spoon with 8 pieces of food to the mouth.

Port of upstream Assistive Gym's ``envs/feeding.py`` (``fb799c3``). What Drinking shares is in
``envs/mouth_task.py``. Feeding's own, as upstream:

* tool: the spoon (``envs/agents/tool.py`` ``Spoon``); motor gains of robot and person 0.025;
* scene: a table, and on it a bowl (a free body) placed after the robot, so the start-pose search
  ignores it; the table counts in the search;
* food: 2 x 2 x 2 spheres above the spoon, settled for 0.5 s (at a finer physics step);
* reward: ``distance_weight * -|mouth - spoon| + action_weight * -|action| + food_reward_weight *
  (20 per piece eaten - 5 per piece spilled) + preferences``; weights from ``config.ini``;
* success: at least ``task_success_threshold`` (0.75) of the food eaten.
"""
import numpy as np
import mujoco

from .agents.furniture import Bowl, Table
from .agents.jaco import Jaco
from .agents.tool import Spoon
from .mouth_task import MouthTaskEnv

BOWL_JITTER = 0.05                       # Furniture.init('bowl'): x and y +- 5 cm


class FeedingEnv(MouthTaskEnv):
    """The task; ``envs/feeding_envs.py`` has one class per robot."""
    task_name = 'feeding'
    robot_class = Jaco
    tool_class = Spoon
    # Upstream steps 0.02 s. At that step MuJoCo drops a piece off the spoon during reset on most
    # seeds (7 of 8 held); at 0.01 s all 8 stay. Only the integration step is finer: the motors'
    # rate and force and the 0.1 s control step are upstream's.
    TIME_STEP = 0.01
    N_SUBSTEPS = 10
    MOTOR_GAIN = 0.025
    # While the stack of food lands, MuJoCo's contacts at 0.01 s (solref 0.02 s) are soft enough for a
    # piece to spread off the spoon: with the PR2 and the Stretch one often did, upstream keeps all 8.
    # The settle alone is finer, with the food's contacts to match; no piece was lost over 10 seeds
    # per robot.
    SETTLE_TIME_STEP = 0.0025
    PARTICLE_KIND = 'food'
    PARTICLE_COUNT = 8
    MOUTH_REWARD = 20.0
    SPILL_PENALTY = 5.0
    EE_TARGET = (-0.15, -0.65, 1.15)
    SETTLE_STEPS = 5

    @classmethod
    def add_task_objects(cls, spec: mujoco.MjSpec):
        Table.add_to_scene(spec)
        Bowl.add_to_scene(spec)
        super().add_task_objects(spec)

    @classmethod
    def finalize_task_model(cls, model: mujoco.MjModel):
        super().finalize_task_model(model)
        Table.set_friction(model)

    def create_agents(self):
        super().create_agents()
        self.table, self.bowl = Table(), Bowl()

    def _resolve_ids(self):
        super()._resolve_ids()
        self.table.bind(self.sim)
        self.bowl.bind(self.sim)
        # upstream collision_objects=[human, table, wheelchair]: the start pose keeps off the table
        self.furniture_geoms = self.furniture.geoms + self.table.geoms

    def _sample_bowl_offset(self) -> np.ndarray:
        return np.array([self.np_random.uniform(-BOWL_JITTER, BOWL_JITTER),
                         self.np_random.uniform(-BOWL_JITTER, BOWL_JITTER), 0.0])

    def place_task_objects(self, draws: dict):
        offset = self._sample_bowl_offset()
        self.bowl.place(np.array(self.bowl.POS) + draws.get('bowl_offset', offset))

    def particle_positions(self, tool_pos: np.ndarray) -> np.ndarray:
        r = self.particles.radius
        return np.array([np.array([i * 2 * r - 0.005, j * 2 * r, k * 2 * r + 0.01]) + tool_pos
                         for i in range(2) for j in range(2) for k in range(2)])

    def task_reward_terms(self, action, particle_reward: float) -> dict:
        spoon_pos = self.sim.data.site_xpos[self.tool_tip_site]
        return {
            'distance': self.config('distance_weight') * -float(np.linalg.norm(self.target_pos - spoon_pos)),
            'action': self.config('action_weight') * -float(np.linalg.norm(action)),
            'food': self.config('food_reward_weight') * particle_reward,
        }

    def close(self):
        for agent in (getattr(self, 'table', None), getattr(self, 'bowl', None)):
            if agent is not None:
                agent.close()
        super().close()
