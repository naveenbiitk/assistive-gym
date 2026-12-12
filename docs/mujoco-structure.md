# How `assistive_mujoco/` is laid out

The MuJoCo port uses the folder names, file names and class roles of original Assistive Gym
(`legacy/assistive_gym/` in this fork, upstream `Healthcare-Robotics/assistive-gym`). If you know
where something is there, it is in the same place here. What the port does and how it compares with
PyBullet is in [mujoco-migration.md](mujoco-migration.md); this file is only about where things are.

## Folder map

```
assistive_mujoco/
  __init__.py             registers the Gymnasium envs (assistive_mujoco/...-v0)
  config.ini              task weights; a test fails if they drift from legacy/assistive_gym/config.ini
  env_viewer.py           random actions in the viewer
  learn.py                training and evaluation of the port's envs
  train_sb3.py            the Stable-Baselines3 trainer learn.py calls (also the reference's)
  reference.py            where the PyBullet package is (legacy/assistive_gym)
  envs/
    env.py                AssistiveMujocoEnv: seeding, step loop, servos, human preferences,
                          set-up and reset shared by the tasks, rendering hooks
    scratch_itch.py       ScratchItch: the task only
    scratch_itch_envs.py  one class per robot
    mouth_task.py         what Feeding and Drinking share: the person's head, particles, reset, observation
    feeding.py drinking.py          each task's own tool, scene, particle positions and reward
    feeding_envs.py drinking_envs.py  one class per robot, passive and cooperative (*Human*)
    bed_task.py           what BedBathing and ArmManipulation share: the person on the bed, no wheelchair,
                          the nightstand, the reset
    bed_bathing.py arm_manipulation.py  each task's own tools, targets, observation and reward
    bed_bathing_envs.py arm_manipulation_envs.py  one class per robot
    dressing.py           Dressing: the gown's sleeve on the gripper, the task
    dressing_envs.py      one class per robot
    human_testing.py      HumanSceneEnv, HumanTestingEnv
    human_creation.py     the capsule human: MjSpec, body sizes, adding it to a scene, SeatedPoser
    human_params.py       the numbers of the human's body and joint table
    human_setups.py       the person alone standing, seated or lying; the settle onto the bed
    util.py               geometry helpers
    agents/
      agent.py            Agent: the part of a scene that one robot, person, tool or furniture owns
      robot.py            Robot: joints, servos, IK restarts, base placement
      jaco.py pr2.py baxter.py sawyer.py stretch.py panda.py
                          each robot's constants and small overrides
      human.py            joint tables, impairments, limits, targets; Human, HumanController
      tool.py             Tool, Scratcher, Spoon, Cup, Wiper, Scooper, LeftScooper
      furniture.py        Furniture, Wheelchair, Bed, Table, Bowl, Nightstand
      particles.py        Particles: a scene's food or water
      sleeve.py           Sleeve: the cloth of Dressing, a MuJoCo flex
    assets/               generated MJCF and meshes, and build.py which generates them
  core/                   MuJoCo machinery: sim.py scene.py contact.py ik.py transforms.py render.py
tests/mujoco/             conftest.py, reference/, core/, agents/, envs/, test_trainer_*.py
tools/                    check and report scripts, named by what they do
legacy/                   the PyBullet package (assistive_gym/), its tests, upstream's README and examples
```

## Which upstream file each module corresponds to

Upstream paths are under `assistive_gym/`; in this fork that package is `legacy/assistive_gym/`
(card #74).

| Port (`assistive_mujoco/`) | Upstream | How it differs, and why |
| --- | --- | --- |
| `__init__.py` | `__init__.py` | ids are `assistive_mujoco/<Task><Robot>-v0` |
| `config.ini` | `config.ini` | only the sections the port reads |
| `env_viewer.py` | `env_viewer.py` | |
| `learn.py` | `learn.py` | PPO in Stable-Baselines3 through `train_sb3.py`, not RLlib |
| `train_sb3.py` | the training half of `learn.py` | the fork's SB3 trainer (card #30), moved here from `assistive_gym/` so the port does not import the reference to train; `assistive_gym.train_sb3` still names it |
| `reference.py` | none | one place that says where the reference package is, since the port reads files from it |
| `envs/env.py` | `envs/env.py` | also holds the reset steps that tasks share, so a task file holds only its task |
| `envs/scratch_itch.py` | `envs/scratch_itch.py` | |
| `envs/scratch_itch_envs.py` | `envs/scratch_itch_envs.py` | the cooperative `*Human*` and `*Mesh` classes are not ported |
| `envs/feeding.py`, `envs/drinking.py` | `envs/feeding.py`, `envs/drinking.py` | only what differs between the two |
| `envs/mouth_task.py` | the code `feeding.py` and `drinking.py` repeat | upstream has it twice; the port has it once, as the base of both |
| `envs/feeding_envs.py`, `envs/drinking_envs.py` | the same names | passive and `*Human*` classes; `*Mesh` is not ported |
| `envs/bed_bathing.py`, `envs/arm_manipulation.py` | the same names | only what differs between the two |
| `envs/bed_task.py` | the code `bed_bathing.py` and `arm_manipulation.py` repeat | upstream has it twice; the port has it once, as the base of both (as `mouth_task.py`) |
| `envs/bed_bathing_envs.py`, `envs/arm_manipulation_envs.py` | the same names | the cooperative `*Human` and `*Mesh` classes are not ported, nor ArmManipulation's Stretch |
| `envs/agents/particles.py` | `create_spheres` in `envs/env.py` and the lists in the tasks | one agent owns all of a scene's spheres: their bodies, contact settings and removal |
| `envs/dressing.py`, `envs/dressing_envs.py` | the same names | the cloth is a MuJoCo flex (migration doc, section 12); the cooperative `*Human` and `*Mesh` classes are not ported |
| `envs/agents/sleeve.py` | `p.loadCloth` and `p.clothParams` in `envs/dressing.py` | only in the port: the flex needs its mesh, constraints, grip and contacts built, which is one agent's part of the scene |
| `envs/human_testing.py` | `envs/human_testing.py` | also `HumanSceneEnv`, which takes every set-up option |
| `envs/human_creation.py` | `envs/human_creation.py` | |
| `envs/human_params.py` | numbers inside `envs/human_creation.py` | kept apart: data, read by the builder, the tasks and the asset build |
| `envs/human_setups.py` | set-up code in the tasks and `Furniture.init` | the person alone, standing, seated or lying, and the bed settle that the lying tasks will share. A robot task builds its seated scene in `env.build_assistive_env` |
| `envs/util.py` | `envs/util.py` | only what a task uses so far |
| `envs/agents/agent.py` | `envs/agents/agent.py` | ids are looked up at every reset (`bind`), in that reset's model; poses are read from `core/sim.py` |
| `envs/agents/robot.py` | `envs/agents/robot.py` | `Robot` as upstream's, including the TOC base search |
| `envs/agents/<robot>.py` | `envs/agents/<robot>.py` | `kinova_gen3.py` is not ported |
| `envs/agents/human.py` | `envs/agents/human.py`, the human part of `env.py` `take_step` | `HumanController` (a person who takes actions) is apart from `Human` (a static person in a robot task) |
| `envs/agents/tool.py` | `envs/agents/tool.py` | one subclass per tool instead of `Tool.init` branching on the task |
| `envs/agents/furniture.py` | `envs/agents/furniture.py` | one subclass per piece: wheelchair, bed, table, bowl |
| `envs/assets/` | `envs/assets/` | generated from upstream's assets |
| `core/` | what PyBullet does, and the physics calls in `env.py` | only in the port |

Names inside the env differ from upstream in one way: `AssistiveMujocoEnv._resolve_ids` keeps the
agents' ids under the env's own names (`env.robot_qadr`, `env.tool_body`, `env.human_geoms`, ...),
which the tasks, tests and tools read. The same values are on the agents (`env.robot.qadr`).

## Guidelines

1. **Same name, same role as upstream.** A new file needs a line in the table above saying why.
2. **A task file holds only its task:** objects, observation, reward, target, success. What all
   tasks would share goes into `envs/env.py` or `envs/agents/`; what a pair of tasks shares and no
   other goes into one module beside them, their base class (`envs/mouth_task.py` for Feeding and
   Drinking, `envs/bed_task.py` for BedBathing and ArmManipulation).
3. **A robot file holds data and small overrides.** No task logic: values that depend on the task
   are dictionaries keyed by the task's name (`tool_pos_offset['scratch_itch']`).
4. **Furniture is a `Furniture` subclass and a tool is a `Tool` subclass.**
5. **What drives MuJoCo itself stays in `core/`:** stepping, scene building, contact, IK, rendering.
6. **A file in `envs/` over about 500 lines needs a reason** (below).

## Files over 500 lines

Lines when card #118's round 6 was written (`wc -l`), with the count at the move (`88e2d21`) in brackets. Every other `.py` file in `envs/` is under 400 lines.

| File | Why it is one file |
| --- | --- |
| `envs/env.py` (754; 585) | One class, as upstream's `AssistiveEnv` (509 lines in `legacy/assistive_gym/envs/env.py`). It grew with the hooks of the later tasks (cards #70 to #72) and with the review rounds of card #118 (the robot's and the person's names as views). If it grows further, the servo code (`set_servo_gains`, `refresh_servo_damping`) is the first candidate to move to `core/`. |
| `envs/agents/robot.py` (614; 550) | The base robot with all three placements (wheelchair IK, TOC base search, mobile base) that upstream's `Robot` also serves. |
| `envs/agents/human.py` (533; 488) | The person: draws, joint tables, impairments, the realistic arm limit, `Human` (a person in a robot task) and `HumanController` (a person who takes actions, about 260 lines). Upstream spreads this over `agents/human.py` (159 lines) and the human's branch of `AssistiveEnv.take_step`. If it grows, `HumanController` is the first candidate to move to `envs/agents/human_controller.py`. It crossed 500 lines after the move, with card #69's second review (`5012c21`: 493 to 528 lines; card #70 added 5 and round 3 of this card 5). |
| `envs/assets/build.py` (733; 536) | The one generator of every asset; the envs do not import it to run. |

## Adding things

### A task

1. `envs/<task>.py`: `class <Task>Env(AssistiveMujocoEnv)` with
   * class attributes `task_name`, `robot_class`, `tool_class`;
   * `__init__`: `robot = self.make_robot()`, then `super().__init__(robot=robot,
     task=self.task_name, obs_robot_len=...)` and `self.create_agents()`;
   * the classmethod `build_model(gender)`: `return cls.build_assistive_env(gender)`;
   * the classmethod `add_task_objects(spec)` for the task's own bodies, and `_resolve_ids`
     (call `super()` first);
   * `reset`: `super().reset(seed=...)`, `draws = self.reset_assistive_env(options)`,
     `self.init_robot_pose(pos, quat, goals)`, `self.hold_initial_pose()`, the target,
     `self.start_servos(draws['strength'])`, `self.render_human()`, and return
     `obs, self.reset_info(draws)`;
   * `step`: `self.take_step(action)`, observation, reward terms including
     `self.human_preferences(...)`, `self.render_human()`.
2. `envs/<task>_envs.py`: one class per robot, setting `robot_class`.
3. `config.ini`: copy upstream's section.
4. `__init__.py`: register the ids.
5. A tool and any furniture the task needs (below). The robot files carry upstream's offsets for
   every task; those of a task not yet ported are untested.
6. `tests/mujoco/envs/`.

What a task may change of the shared set-up, with Feeding and Drinking as the examples:

| Hook or attribute of `AssistiveMujocoEnv` | Use |
| --- | --- |
| `robot_kwargs` | which arm (`{'arm': 'right'}`) |
| `TIME_STEP`, `N_SUBSTEPS` | the physics step; the control step stays 0.1 s |
| `BULLET_SUBSTEPS`, `MOTOR_GAIN` | upstream's `numSubSteps` and `motor_gains` of the task |
| `make_human`, `human_tremor_spec`, `_sample_human`, `pose_human` | which of the person's joints move, and the task's own draws |
| `model_variant`, `build_model(gender, variant)` | a task that needs two models per gender (head welded or live) |
| `finalize_task_model` | settings of the task's bodies in the compiled model |
| `human_servo_settings` | a person who takes actions, or whose joints the task holds with its own motors |
| `HUMAN_IMPAIRMENTS` | the impairments drawn (ArmManipulation has no tremor) |
| `action_scale`, `servo_targets` | actions that are not one per joint (ArmManipulation lists a one-armed robot's joints twice) |
| `tools` | a task with more than one tool (a scooper in each hand) |
| `tool_class = None` | a task with no tool: the robot holds something that is not one (Dressing's cloth) |

`build_assistive_env` and `create_agents` set up the **seated** scene (wheelchair, static person).
The **lying** scene (bed, no wheelchair, nightstand) is `BedTaskEnv` in `envs/bed_task.py`, which
overrides both; a lying task subclasses it and adds its targets (`add_targets`, `reset_targets`),
its start goals (`start_goals`) and what happens to the person before the robot is placed
(`after_lying`).

A robot with `arm='both'` has the right arm first in `joint_ids` and one `Hand` per arm in
`hands`; `position_robot_toc` then takes one IK solver and one list of goals per arm.

### A robot

1. `envs/agents/<robot>.py`: `@dataclass class <Name>(Robot)`, constants copied from upstream's
   `agents/<robot>.py`. `envs/agents/panda.py` is a short example. Annotate every field you
   override: a dataclass ignores an assignment without an annotation. A subclass that defines its own
   `__post_init__` calls `super().__post_init__()` first (it builds `hands`, which the scene set-up reads).
2. `envs/assets/build.py`: add the URDF, tool link and end-effector link to `ROBOT_URDFS` (and
   `ROBOT_RIGHT_ARMS` for two arms), then run `python -m assistive_mujoco.envs.assets.build`.
3. `envs/<task>_envs.py`: one class per task. `__init__.py`: add the name to `ROBOTS`.
4. `tests/mujoco/agents/test_robots.py` and `tools/robot_checks.py`: add the robot.

### A tool

1. `envs/assets/build.py`: a build function for its MJCF; call it from `build_all` and add its
   folder to `GENERATED`.
2. `envs/agents/tool.py`: a `Tool` subclass naming `ASSET`, `BODY`, `TIP_SITE`, `TARGET_GEOMS`. The
   three names are those in the scene, with the `tool/` prefix (a `Furniture.BODY` has none).
3. The task sets `tool_class`; each robot file has `tool_pos_offset[task]` and
   `tool_orient_offset[task]`.

### Furniture

1. `envs/assets/build.py`: as for a tool.
2. `envs/agents/furniture.py`: a `Furniture` subclass naming `ASSET`, `BODY`, `POS`.
3. The task adds it in `add_task_objects` (`<Class>.add_to_scene(spec)`) and binds it in
   `_resolve_ids`. `env.furniture` is the wheelchair, and only it is closed by `env.close()` and
   kept clear of the arm by the start-pose search (`env.furniture_geoms`): a task with a table
   extends both, as `FeedingEnv` does.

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
| `Jaco.finger_joints` | `Jaco.gripper_joints`, as on every robot. The old name still reads and writes the same list (a property), the old keyword and the old positional order of `Jaco(...)` still work, and so does `case Jaco('jaco', 'jaco/jaco.xml', ...)` (`Jaco.__match_args__` is the old order). `Jaco.add_to_scene` reads `finger_joints`, so a subclass that declares a `finger_joints` field of its own freezes the fingers it names (`()` leaves all three live), as before |
| `Jaco.action_duplication` (a plain class attribute, `None`, that nothing read) | a field inherited from `Robot`, so `Jaco(action_duplication=...)` and `robot_kwargs` take it (a `TypeError` before). The Jaco ignores it, as before: `Jaco.duplication` is one target per action and `Jaco.duplicates_actions` is `False`, so neither the targets of a step nor the gain rules of Feeding, Drinking and Dressing read it. The Stretch's `[1, 1, 1, 4, 1]` is its own |
| `Jaco.wheel_joints` (a field, empty) | unchanged: the Jaco has no wheels and observes every arm joint whatever it says (`Jaco.obs_joints`; `Robot.obs_joints`, which drops the wheels, is for the Stretch) |
| `human.params` | `envs.human_params` |
| `human.builder`, `human.human` | `envs.human_creation` |
| `human.model` | `envs.agents.human`; `BodySize`, `params_for`, `human_spec`, `head_mesh_files`, `HEAD_MESHDIR`, `DEFAULT_MASS`, `DEFAULT_SIZE` are in `envs.human_creation` |
| `human.setups` | `envs.human_setups`; `WHEELCHAIR_POS` is in `envs.agents.furniture`; `set_bed_friction(model)` is `Bed.set_friction(model)` there |
| `tools.scratcher` (module functions and constants) | `envs.agents.tool.Scratcher` (`attach_to_robot` and class attributes; `PREFIX` is `Scratcher.prefix`) |
| `training` | `learn` |
| `assets`, `python -m assistive_mujoco.assets.build` | `envs.assets`, `python -m assistive_mujoco.envs.assets.build` |

Attributes of a ScratchItch env that moved to its agents:

| Before | Now |
| --- | --- |
| `env.set_robot_base(pos, quat)` | `env.robot.set_base_pos_orient(pos, quat)` |
| `env.base_frame_offset` | `env.robot.base_offset` |
| `env.ee_dofs`, `env.jlw_lower`, `env.jlw_upper` | the same names on `env.robot` |
| `env.furniture` (the string `'wheelchair'`) | the `Wheelchair` object |

`env.robot_base_id`, `env.base_frame_site`, `env.ee_site`, `env.base_free_qadr` and `env.REACH_STARTS` keep their names and their meaning: each reads
and writes the field of `env.robot` that the robot's own methods read (`base_id`, `base_site`, `ee_site`, `base_free_qadr`, `REACH_STARTS`). They are the
names that a public method of the env reads through the robot (`robot_base_frame()` reads the first two, `mobile_reach()` the others; `REACH_STARTS`
exists on a Stretch env only, as only the Stretch has `mobile_reach`),
so `env.robot_base_id = 0` after a reset puts the observation in the world frame, as it did before the move, and `env.ee_site = k` changes
what `mobile_reach` measures. The first four exist after the first `reset`, as before (before it, reading them raises `AttributeError`);
`REACH_STARTS` is 5 on a Stretch env from the start, also read on the class (`ScratchItchStretchEnv.REACH_STARTS`), as it was a class attribute. An env subclass that sets
`REACH_STARTS` at class level (`REACH_STARTS = 0` leaves `mobile_reach` no start and an infinite error) decides the number of starts of its own `mobile_reach`, as before: the class's value
replaces the view on that subclass, and `env.mobile_reach` lends the value it reads to the robot for that one call (the robot's `mobile_reach` reads
`self.REACH_STARTS`) and gives the robot back as it was. The call is still `robot.mobile_reach(goal, ...)`, so a `Stretch` subclass whose override has
no `starts` parameter works with and without a class-level value; `starts=` remains a keyword of `Stretch.mobile_reach` for a caller that wants it. The lend writes
`REACH_STARTS` as a plain attribute of the robot (a robot subclass that makes it a read-only property or a slot is not supported; none exists). The other
ids the env keeps from its robot (`robot_joint_ids`, `robot_actuators`, `robot_qadr`, `robot_dofadr`, `robot_lower`, `robot_upper`,
`robot_obs_qadr`, `lift_qadr`, `wheel_geoms`, `robot_geoms`, `robot_mount_geoms`, `robot_moving_geoms`) are still copies made at the reset:
no public method of the env reads them through the robot, and the next `reset` sets them again.

`env.tremors`, `env.human_target_angles` and `env.human_actuators` keep their names and their meaning: they are
properties that read and write the current person's `env.human.tremors`, `env.human.target_angles` and
`env.human.actuators`, the arrays `Human.drive_tremor` uses to set the servo targets of a person with a
tremor, so an assignment (`env.tremors = np.zeros_like(env.tremors)`) reaches the next step as it did before the
move, and an edit in place does too. `env.impairment` stays a plain attribute of the env and decides whether those targets
are written (`env.update_human_targets` tests it, as `25cab20` did, not the person's own `Human.impairment`), so
assigning `'none'` to it after a reset stops the offsets and assigning `'tremor'` restores them.

These names exist where `env.human` is a `Human` that the env drives: every robot task, with two exceptions. The person of
`HumanSceneEnv` is a `HumanController`, which has none of them (it had none at `25cab20`). In the Feeding and Drinking tasks
with a controllable person (`human_controllable`, which `25cab20` did not have) the person is driven through
`HumanController.apply_action` from its own copy of the draws and its own target array, so assigning these names there reaches
nothing. As at `25cab20`, `env.human_actuators` does not exist before the first `reset`, and the servo ids the env keeps
(`env.servo_ids`) are resolved at reset: assigning `human_actuators` moves the person's writes, not those.

Differences from `25cab20` that are **not** restored, each with its reason. The first seven rows were found by the round-5 probes (a subclass or an
assignment on the robot or the env class; `robot_reassign_wide.py`, `env_class_override_probe.py` in the hub record); the last two come from Codex's round 6
(finding 2, and the reproduction of finding 1):

| What | `25cab20` | Now | Why |
| --- | --- | --- | --- |
| A bare class attribute `base_frame_site = ...` or `tool_mount_site = ...` in a `Jaco` subclass (no annotation) | read through the instance (`tool_mount_site = 'x'` raised when the tool was attached; `base_frame_site = 'x'` changed the rollout) | ignored: both are dataclass fields of `Robot` now, and the generated `__init__` sets them | the Jaco is a `Robot`. Declare the field in a `@dataclass` subclass (`base_frame_site: str = '...'`): the instance and the env read it as at `25cab20`. For `tool_mount_site` the annotated form raised at `25cab20` and raises now (`'x'` is not a site: the old `Jaco` had no `tool_pose_in_body`, the new one finds no site). The same override of any other field was ignored then too |
| A bare class attribute `finger_joints = [...]` in a `Jaco` subclass | ignored (the `__init__` set the field) | names the fingers to freeze | `finger_joints` is a property of `gripper_joints` that `Jaco.add_to_scene` reads (round 4), and a class attribute replaces a property; the annotated form `finger_joints: tuple = ...` is what worked at `25cab20` and still does |
| `Jaco.placement = 'toc'` assigned before the first `reset` | `AttributeError` at reset (the old class had no `root_pose`, which the base placement reads) | the arm is placed by the TOC search | the Jaco is a `Robot` and has `position_robot_toc` |
| `Robot.ARM_FIELDS` overridden in a subclass to drop a name | no effect | `TypeError` at construction | the constant is read by `Robot._hand`, which builds the `Hand` of every robot; it is an internal list, not a setting |
| `TIME_STEP`, `N_SUBSTEPS` overridden at class level in an env subclass | no effect: the constructor's default came from the module constant | sets the physics step | card #70 (`dec9d0d`) made them class-level settings, which Feeding, Drinking and Dressing use; not a result of the reorganisation |
| `ScratchItchJacoEnv.REACH_STARTS` | a class attribute that nothing read on the Jaco env | on an instance, `AttributeError` (the `Jaco` has no `REACH_STARTS`); on the class, the `_RobotField` view object | only the Stretch has `mobile_reach`; the name is the robot's field (round 4) |
| `env.furniture` read on the env class | the string `'wheelchair'` | `None` (an instance holds the `Wheelchair` object, above) | `create_agents` sets `furniture` on the instance; the class attribute is `None` |
| A `@dataclass` `Jaco` subclass with its own `__post_init__` that sets a field (`self.action_multiplier = 2.0`) and does not call the base one | resets and steps (the old `Jaco` had no `__post_init__` to call) | `AttributeError: ... no attribute 'hands'` at the reset | `Robot.__post_init__` builds `hands` (and checks `arm` and applies `right_arm`), and `bind()` reads it (card #71). Call `super().__post_init__()` first: the subclass then gives the observation and reward of `25cab20` (`round6-repro-*.txt`). Making `hands` lazy would reach into the dataclass set-up of every robot to rescue an override that sets a field the constructor already takes (`Jaco(action_multiplier=2.0)` does the same) |
| A `Stretch` subclass that overrides `mobile_reach` | never called: `mobile_reach` was a method of the env (`tasks/scratch_itch.py`), and a subclass of the env could override it | called, with the same arguments: `env.mobile_reach` calls `robot.mobile_reach`. During the call the robot reads the env's `REACH_STARTS` as its own (a class-level value on an env subclass is lent for the call and taken back) | the method belongs to the robot now, as the rest of the robot's behaviour. An env subclass that overrides `mobile_reach` still replaces the env's method as before (`round6-repro-*.txt`, first rows: the numbers equal `25cab20`'s) |

Private methods of the start-pose search moved to `Robot` too; overriding
`env._robot_self_penetration` no longer changes the TOC search (override `Robot.self_penetration`).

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
