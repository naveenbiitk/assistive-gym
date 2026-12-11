"""Assistive Gym on MuJoCo (card #67 onwards).

Importing this package registers the Gymnasium environments:

    import gymnasium as gym
    import assistive_mujoco  # noqa: F401
    env = gym.make('assistive_mujoco/ScratchItchJaco-v0')

ScratchItch with each of upstream's six robots (card #68): Jaco, PR2, Baxter, Sawyer, Stretch, Panda;
HumanTesting-v0, upstream's controllable human alone (card #69).
The PyBullet reference stays in ``assistive_gym`` until parity is shown.
See docs/mujoco-migration.md.
"""
from gymnasium.envs.registration import register, registry

ROBOTS = ('Jaco', 'PR2', 'Baxter', 'Sawyer', 'Stretch', 'Panda')
SCRATCH_ITCH_IDS = tuple('assistive_mujoco/ScratchItch%s-v0' % r for r in ROBOTS)
ENV_IDS = SCRATCH_ITCH_IDS + ('assistive_mujoco/HumanTesting-v0',)

for _robot, _env_id in zip(ROBOTS, SCRATCH_ITCH_IDS):
    if _env_id not in registry:
        register(
            id=_env_id,
            entry_point='assistive_mujoco.envs.scratch_itch_envs:ScratchItch%sEnv' % _robot,
            max_episode_steps=200,
        )

if 'assistive_mujoco/HumanTesting-v0' not in registry:
    # upstream HumanTesting-v1 (card #69): a controllable human alone, both arms
    register(
        id='assistive_mujoco/HumanTesting-v0',
        entry_point='assistive_mujoco.envs.human_testing:HumanTestingEnv',
        max_episode_steps=200,
    )
