"""Assistive Gym on MuJoCo (card #67 onwards).

Importing this package registers the Gymnasium environments:

    import gymnasium as gym
    import assistive_mujoco  # noqa: F401
    env = gym.make('assistive_mujoco/ScratchItchJaco-v0')

The PyBullet reference stays in ``assistive_gym`` until parity is shown.
See docs/mujoco-migration.md.
"""
from gymnasium.envs.registration import register, registry

ENV_IDS = ('assistive_mujoco/ScratchItchJaco-v0', 'assistive_mujoco/HumanTesting-v0')

if 'assistive_mujoco/ScratchItchJaco-v0' not in registry:
    register(
        id='assistive_mujoco/ScratchItchJaco-v0',
        entry_point='assistive_mujoco.tasks.scratch_itch:ScratchItchJacoEnv',
        max_episode_steps=200,
    )

if 'assistive_mujoco/HumanTesting-v0' not in registry:
    # upstream HumanTesting-v1 (card #69): a controllable human alone, both arms
    register(
        id='assistive_mujoco/HumanTesting-v0',
        entry_point='assistive_mujoco.tasks.human_testing:HumanTestingEnv',
        max_episode_steps=200,
    )
