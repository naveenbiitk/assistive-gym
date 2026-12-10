"""Assistive Gym on MuJoCo (card #67 onwards).

Importing this package registers the Gymnasium environments:

    import gymnasium as gym
    import assistive_mujoco  # noqa: F401
    env = gym.make('assistive_mujoco/ScratchItchJaco-v0')

ScratchItch with each of upstream's six robots (card #68): Jaco, PR2, Baxter, Sawyer, Stretch, Panda.
The PyBullet reference stays in ``assistive_gym`` until parity is shown.
See docs/mujoco-migration.md.
"""
from gymnasium.envs.registration import register, registry

ROBOTS = ('Jaco', 'PR2', 'Baxter', 'Sawyer', 'Stretch', 'Panda')
ENV_IDS = tuple('assistive_mujoco/ScratchItch%s-v0' % r for r in ROBOTS)

for _robot, _env_id in zip(ROBOTS, ENV_IDS):
    if _env_id not in registry:
        register(
            id=_env_id,
            entry_point='assistive_mujoco.tasks.scratch_itch:ScratchItch%sEnv' % _robot,
            max_episode_steps=200,
        )
