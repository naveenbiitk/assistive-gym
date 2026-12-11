# How `assistive_mujoco/` is laid out

The MuJoCo port uses the folder names, file names and class roles of original Assistive Gym
(`assistive_gym/` in this fork, upstream `Healthcare-Robotics/assistive-gym`). If you know where
something is there, it is in the same place here. What the port does and how it compares with
PyBullet is in [mujoco-migration.md](mujoco-migration.md); this file is only about where things are.

## Folder map

```
assistive_mujoco/
  __init__.py             registers the Gymnasium envs (assistive_mujoco/...-v0)
  config.ini              task weights; a test fails if they drift from assistive_gym/config.ini
  env_viewer.py           random actions in the viewer
  learn.py                training and evaluation
  envs/
    env.py                AssistiveMujocoEnv: seeding, step loop, servos, human preferences,
                          set-up and reset shared by the tasks, rendering hooks
    scratch_itch.py       ScratchItch: the task only
    scratch_itch_envs.py  one class per robot
    human_testing.py      HumanSceneEnv, HumanTestingEnv
    human_creation.py     the capsule human: MjSpec, body sizes, adding it to a scene, SeatedPoser
    human_params.py       the numbers of the human's body and joint table
    human_setups.py       standing, seated and lying scenes; the settle onto the bed
    util.py               geometry helpers
    agents/
      agent.py            Agent: the part of a scene that one robot, person, tool or furniture owns
      robot.py            Robot: joints, servos, IK restarts, base placement
      jaco.py pr2.py baxter.py sawyer.py stretch.py panda.py
                          each robot's constants and small overrides
      human.py            joint tables, impairments, limits, targets; Human, HumanController
      tool.py             Tool, Scratcher
      furniture.py        Furniture, Wheelchair, Bed
    assets/               generated MJCF and meshes, and build.py which generates them
  core/                   MuJoCo machinery: sim.py scene.py contact.py ik.py transforms.py render.py
tests/mujoco/             conftest.py, reference/, core/, agents/, envs/, test_trainer_*.py
tools/                    check and report scripts, named by what they do
```

## Which upstream file each module corresponds to

Upstream paths are under `assistive_gym/` (card #74 moves that package to `legacy/`).

| Port (`assistive_mujoco/`) | Upstream | How it differs, and why |
| --- | --- | --- |
| `__init__.py` | `__init__.py` | ids are `assistive_mujoco/<Task><Robot>-v0` |
| `config.ini` | `config.ini` | only the sections the port reads |
| `env_viewer.py` | `env_viewer.py` | |
| `learn.py` | `learn.py` | PPO in Stable-Baselines3 through `assistive_gym/train_sb3.py`, not RLlib; the trainer stays in `assistive_gym/` for now |
| `envs/env.py` | `envs/env.py` | also holds the reset steps that tasks share, so a task file holds only its task |
| `envs/scratch_itch.py` | `envs/scratch_itch.py` | |
| `envs/scratch_itch_envs.py` | `envs/scratch_itch_envs.py` | the cooperative `*Human*` and `*Mesh` classes are not ported |
| `envs/human_testing.py` | `envs/human_testing.py` | also `HumanSceneEnv`, which takes every set-up option |
| `envs/human_creation.py` | `envs/human_creation.py` | |
| `envs/human_params.py` | numbers inside `envs/human_creation.py` | kept apart: data, read by the builder, the tasks and the asset build |
| `envs/human_setups.py` | set-up code in the tasks and `Furniture.init` | one place for standing, seated and lying scenes; the lying tasks share the bed settle |
| `envs/util.py` | `envs/util.py` | only what a task uses so far |
| `envs/agents/agent.py` | `envs/agents/agent.py` | ids are looked up once per compiled model (`bind`); poses are read from `core/sim.py` |
| `envs/agents/robot.py` | `envs/agents/robot.py` | `Robot` as upstream's, including the TOC base search |
| `envs/agents/<robot>.py` | `envs/agents/<robot>.py` | `kinova_gen3.py` is not ported |
| `envs/agents/human.py` | `envs/agents/human.py`, the human part of `env.py` `take_step` | `HumanController` (a person who takes actions) is apart from `Human` (a static person in a robot task) |
| `envs/agents/tool.py` | `envs/agents/tool.py` | one subclass per tool instead of `Tool.init` branching on the task |
| `envs/agents/furniture.py` | `envs/agents/furniture.py` | wheelchair and bed; no table class until a task needs one |
| `envs/assets/` | `envs/assets/` | generated from upstream's assets |
| `core/` | what PyBullet does, and the physics calls in `env.py` | only in the port |

Names inside the env differ from upstream in one way: `AssistiveMujocoEnv._resolve_ids` keeps the
agents' ids under the env's own names (`env.robot_qadr`, `env.tool_body`, `env.human_geoms`, ...),
which the tasks, tests and tools read. The same values are on the agents (`env.robot.qadr`).

## Guidelines

1. **Same name, same role as upstream.** A new file needs a line in the table above saying why.
2. **A task file holds only its task:** objects, observation, reward, target, success. What two
   tasks would share goes into `envs/env.py` or `envs/agents/`.
3. **A robot file holds data and small overrides.** No task logic: values that depend on the task
   are dictionaries keyed by the task's name (`tool_pos_offset['scratch_itch']`).
4. **Furniture is a `Furniture` subclass and a tool is a `Tool` subclass.**
5. **What drives MuJoCo itself stays in `core/`:** stepping, scene building, contact, IK, rendering.
6. **A file in `envs/` over about 500 lines needs a reason** (below).

## Files over 500 lines

| File | Why it is one file |
| --- | --- |
| `envs/env.py` (about 585) | One class, as upstream's `AssistiveEnv`. If it grows with the next tasks, the servo code (`set_servo_gains`, `refresh_servo_damping`) is the first candidate to move to `core/`. |
| `envs/agents/robot.py` (about 560) | The base robot with all three placements (wheelchair IK, TOC base search, mobile base) that upstream's `Robot` also serves. |
| `envs/assets/build.py` (about 540) | The one generator of every asset; the envs do not import it to run. |

## Adding things

### A task (Feeding, say)

1. `envs/feeding.py`: `class FeedingEnv(AssistiveMujocoEnv)` with
   * class attributes `task_name = 'feeding'`, `robot_class`, `tool_class`;
   * `__init__`: `robot = self.make_robot()`, then `super().__init__(robot=robot,
     task=self.task_name, obs_robot_len=...)` and `self.create_agents()`;
   * `build_model(gender)`: `return cls.build_assistive_env(gender)`;
   * `add_task_objects(spec)` for the task's own bodies, and `_resolve_ids` (call `super()` first);
   * `reset`: `super().reset(seed=...)`, `draws = self.reset_assistive_env(options)`,
     `self.init_robot_pose(pos, quat, goals)`, `self.hold_initial_pose()`, the target,
     `self.start_servos(draws['strength'])`, and return `obs, self.reset_info(draws)`;
   * `step`: `self.take_step(action)`, observation, reward terms including
     `self.human_preferences(...)`.
2. `envs/feeding_envs.py`: one class per robot, setting `robot_class`.
3. `config.ini`: copy upstream's `[feeding]` section.
4. `__init__.py`: register the ids.
5. A tool and any furniture the task needs (below). The robot files already carry upstream's
   Feeding offsets, copied and untested.
6. `tests/mujoco/envs/`.

`build_assistive_env` and `create_agents` set up the **seated** scene (wheelchair, static person).
The first lying task (BedBathing, ArmManipulation) has to add the bed case to `envs/env.py`, using
`envs/human_setups.py`.

### A robot

1. `envs/agents/<robot>.py`: `@dataclass class <Name>(Robot)`, constants copied from upstream's
   `agents/<robot>.py`. `envs/agents/panda.py` is a short example. Annotate every field you
   override: a dataclass ignores an assignment without an annotation.
2. `envs/assets/build.py`: add the URDF, tool link and end-effector link to `ROBOT_URDFS` (and
   `ROBOT_RIGHT_ARMS` for two arms), then run `python -m assistive_mujoco.envs.assets.build`.
3. `envs/<task>_envs.py`: one class per task. `__init__.py`: add the name to `ROBOTS`.
4. `tests/mujoco/agents/test_robots.py` and `tools/robot_checks.py`: add the robot.

### A tool

1. `envs/assets/build.py`: a build function for its MJCF; call it from `build_all` and add its
   folder to `GENERATED`.
2. `envs/agents/tool.py`: a `Tool` subclass naming `ASSET`, `BODY`, `TIP_SITE`, `TARGET_GEOMS`.
3. The task sets `tool_class`; each robot file has `tool_pos_offset[task]` and
   `tool_orient_offset[task]`.

### Furniture

1. `envs/assets/build.py`: as for a tool.
2. `envs/agents/furniture.py`: a `Furniture` subclass naming `ASSET`, `BODY`, `POS`.
3. The task adds it in `add_task_objects` (`<Class>.add_to_scene(spec)`) and binds it in
   `_resolve_ids`. `env.furniture` is the wheelchair.

## What card #118 renamed

No old import path is re-exported: the callers in this repository were updated. A script that
records a fork commit still runs at that commit.

| Before | Now |
| --- | --- |
| `assistive_mujoco.tasks.base` | `assistive_mujoco.envs.env` |
| `tasks.scratch_itch.ScratchItchEnv` and its reward constants | `envs.scratch_itch` |
| `tasks.scratch_itch.ScratchItch<Robot>Env` | `envs.scratch_itch_envs` |
| `tasks.scratch_itch`: `InitialPoseError`, `TOC_*`, `JLW_*`, `UNLIMITED`, `jlwki`, `joint_limited_weighting` | `envs.agents.robot` |
| `tasks.scratch_itch`: `HUMAN_*` | `envs.agents.human` |
| `tasks.scratch_itch`: `WHEELCHAIR_*` | `envs.agents.furniture` |
| `tasks.scratch_itch._point_on_capsule` | `envs.util.point_on_capsule` |
| `tasks.human_testing` | `envs.human_testing` |
| `robots.base.URDFRobot` | `envs.agents.robot.Robot` |
| `robots.<robot>` | `envs.agents.<robot>` |
| `Jaco.finger_joints` | `Jaco.gripper_joints`, as on every robot |
| `human.params` | `envs.human_params` |
| `human.builder`, `human.human` | `envs.human_creation` |
| `human.model` | `envs.agents.human`; `BodySize`, `params_for`, `human_spec`, `head_mesh_files`, `DEFAULT_MASS`, `DEFAULT_SIZE` are in `envs.human_creation` |
| `human.setups` | `envs.human_setups`; `set_bed_friction(model)` is `envs.agents.furniture.Bed.set_friction(model)` |
| `tools.scratcher` (module functions and constants) | `envs.agents.tool.Scratcher` (`attach_to_robot` and class attributes) |
| `training` | `learn` |
| `assets`, `python -m assistive_mujoco.assets.build` | `envs.assets`, `python -m assistive_mujoco.envs.assets.build` |

| Script before | Now (`tools/`) |
| --- | --- |
| `card67_mujoco_checks.py` | `pybullet_parity_checks.py` |
| `card68_checks.py` | `robot_checks.py` |
| `card68_upstream_self_contact.py` | `upstream_sawyer_self_contact.py` |
| `card69_human_checks.py` | `human_checks.py` |
| `card73_report.py` | `ppo_compare_report.py` |
| `card73_run.py`, `card73_run_all.sh` | `ppo_compare_run.py`, `ppo_compare_run_all.sh` |
| `card73_seedcheck.py` | `ppo_compare_seedcheck.py` |
| `card73_upstream_env.py` | `upstream_gym_env.py` |
| `card81_contact_checks.py` | `contact_checks.py` |
| `card85_checks.py` | `upstream_physics_checks.py` |
| `card102_checks.py` | `servo_checks.py` |

Config file names (`configs/card73_*.yaml`) and the `CARD73_*` environment variables keep their names.
