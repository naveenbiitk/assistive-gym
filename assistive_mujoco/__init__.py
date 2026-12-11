"""Assistive Gym on MuJoCo (card #67 onwards).

Importing this package registers the Gymnasium environments:

    import gymnasium as gym
    import assistive_mujoco  # noqa: F401
    env = gym.make('assistive_mujoco/ScratchItchJaco-v0')

ScratchItch with each of upstream's six robots (card #68): Jaco, PR2, Baxter, Sawyer, Stretch, Panda;
Feeding and Drinking with the six robots, each also with a person who moves the head
(``...Human-v0``, card #70); BedBathing with the six robots and ArmManipulation with five (card #71:
upstream's own ArmManipulation fails on the Stretch, see docs/mujoco-migration.md); Dressing with the
six robots, the gown's sleeve as a MuJoCo flex (card #72); HumanTesting-v0,
upstream's controllable human alone (card #69).
The PyBullet reference, ``assistive_gym``, is kept in ``legacy/`` (card #74).
See docs/mujoco-migration.md.
"""
from gymnasium.envs.registration import register, registry

ROBOTS = ('Jaco', 'PR2', 'Baxter', 'Sawyer', 'Stretch', 'Panda')
SCRATCH_ITCH_IDS = tuple('assistive_mujoco/ScratchItch%s-v0' % r for r in ROBOTS)
FEEDING_IDS = tuple('assistive_mujoco/Feeding%s-v0' % r for r in ROBOTS)
DRINKING_IDS = tuple('assistive_mujoco/Drinking%s-v0' % r for r in ROBOTS)
FEEDING_HUMAN_IDS = tuple('assistive_mujoco/Feeding%sHuman-v0' % r for r in ROBOTS)
DRINKING_HUMAN_IDS = tuple('assistive_mujoco/Drinking%sHuman-v0' % r for r in ROBOTS)
BED_BATHING_IDS = tuple('assistive_mujoco/BedBathing%s-v0' % r for r in ROBOTS)
ARM_MANIPULATION_ROBOTS = tuple(r for r in ROBOTS if r != 'Stretch')
ARM_MANIPULATION_IDS = tuple('assistive_mujoco/ArmManipulation%s-v0' % r for r in ARM_MANIPULATION_ROBOTS)
DRESSING_IDS = tuple('assistive_mujoco/Dressing%s-v0' % r for r in ROBOTS)
ENV_IDS = (SCRATCH_ITCH_IDS + FEEDING_IDS + DRINKING_IDS + FEEDING_HUMAN_IDS + DRINKING_HUMAN_IDS
           + BED_BATHING_IDS + ARM_MANIPULATION_IDS + DRESSING_IDS + ('assistive_mujoco/HumanTesting-v0',))

for _robot, _env_id in zip(ROBOTS, SCRATCH_ITCH_IDS):
    if _env_id not in registry:
        register(
            id=_env_id,
            entry_point='assistive_mujoco.envs.scratch_itch_envs:ScratchItch%sEnv' % _robot,
            max_episode_steps=200,
        )

for _task, _suffix, _ids in (('Feeding', '', FEEDING_IDS), ('Drinking', '', DRINKING_IDS),
                             ('Feeding', 'Human', FEEDING_HUMAN_IDS), ('Drinking', 'Human', DRINKING_HUMAN_IDS)):
    for _robot, _env_id in zip(ROBOTS, _ids):
        if _env_id not in registry:
            register(
                id=_env_id,
                entry_point='assistive_mujoco.envs.%s_envs:%s%s%sEnv' % (_task.lower(), _task, _robot, _suffix),
                max_episode_steps=200,
            )

for _task, _module, _robots, _ids in (('BedBathing', 'bed_bathing', ROBOTS, BED_BATHING_IDS),
                                      ('ArmManipulation', 'arm_manipulation', ARM_MANIPULATION_ROBOTS,
                                       ARM_MANIPULATION_IDS),
                                      ('Dressing', 'dressing', ROBOTS, DRESSING_IDS)):
    for _robot, _env_id in zip(_robots, _ids):
        if _env_id not in registry:
            register(
                id=_env_id,
                entry_point='assistive_mujoco.envs.%s_envs:%s%sEnv' % (_module, _task, _robot),
                max_episode_steps=200,
            )

if 'assistive_mujoco/HumanTesting-v0' not in registry:
    # upstream HumanTesting-v1 (card #69): a controllable human alone, both arms
    register(
        id='assistive_mujoco/HumanTesting-v0',
        entry_point='assistive_mujoco.envs.human_testing:HumanTestingEnv',
        max_episode_steps=200,
    )
