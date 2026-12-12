# Moving Assistive Gym from PyBullet to MuJoCo

Card #67 (research hub `naveenbiitk/research-hub`), first migration step; card #85, the
switch to upstream physics; card #68, the other five robots (section 9); card #70, Feeding and Drinking
(section 10); card #71, BedBathing and ArmManipulation (section 11). Owner decision of 2026-12-09: the project moves to MuJoCo. The
PyBullet package `assistive_gym` is kept, untouched, as the reference, under `legacy/`
(card #74, section 13); the port is `assistive_mujoco/`. Task definitions stay Assistive Gym's, so
results stay comparable.

Physics: card #67 ported the fork's ScratchItchJaco (servo force 200, frozen mass-0 human,
the fork's observation tool link). The owner decided on 2026-12-09 (card #78) that the port
reproduces the original Assistive Gym physics instead (upstream
`Healthcare-Robotics/assistive-gym` `fb799c3` on Zackory's bullet3, which has per-body
gravity). Card #85 made that switch; card #84 records upstream's values for the parity
tests (section 5).

Fixed choices: the official `mujoco` Python bindings on CPU (3.17.0 on the jetson,
cp310 aarch64 wheel), Gymnasium 1.x, Stable-Baselines3. No JAX, MJX or Warp yet; the
simulator sits behind one small wrapper (`core/sim.py`) so a GPU backend can be added.

## 1. Package layout and module map

The folder layout, the upstream file behind each module, and where to add a task, robot, tool or
furniture are in [mujoco-structure.md](mujoco-structure.md) (card #118). The check and report
scripts, in `tools/`:

| Script | What it gives |
| --- | --- |
| `pybullet_parity_checks.py` | numbers for the card #67 experiment note (fork physics; its servo check no longer runs against the card #85 robot settings) |
| `upstream_physics_checks.py` | numbers for the card #85 experiment note (upstream physics) |
| `contact_checks.py` | contact probe and force comparisons (card #81, docs/mujoco-contact.md) |
| `servo_checks.py` | arm response under the two servo rules (card #102) |
| `robot_checks.py` | FK parity in the scene, joint limits, resets and rollouts of all six robots |
| `env_sweep.py` | every registered env of the port (or of the reference): load, reset, step; API, space, seed and rollout counts (card #74) |
| `upstream_sawyer_self_contact.py` | upstream's Sawyer self-contact at reset (runs in the upstream env) |
| `human_checks.py` | the human against upstream's (card #69, docs/mujoco-human.md) |
| `check_card71_settle.py`, `check_card71_parity.py`, `check_card71_envs.py` | BedBathing and ArmManipulation (section 11): the bed settle, the port beside upstream's recorded states, random actions on all eleven envs |
| `ppo_compare_*.py`, `ppo_compare_run_all.sh`, `upstream_gym_env.py` | the PPO comparison of MuJoCo and PyBullet (card #73) |

| PyBullet reference (`legacy/assistive_gym/envs/`) | MuJoCo port (`assistive_mujoco/envs/`) |
| --- | --- |
| `env.py` `AssistiveEnv` (connect, reset, `take_step`, `human_preferences`, `init_robot_pose`) | `env.py` `AssistiveMujocoEnv`; physics in `core/sim.py`, IK in `core/ik.py` |
| `agents/agent.py` `Agent` (per-body wrapper around a PyBullet body id) | `agents/agent.py` `Agent`: ids resolved at every reset (`bind`), queries on `Simulator` |
| `agents/robot.py` `Robot` (IK, TOC base placement) | `agents/robot.py` `Robot` (`ik_random_restarts`, `position_robot_toc`, JLWKI) |
| `agents/jaco.py` and the other robots | `agents/jaco.py` and the others |
| `agents/human.py`, `human_creation.py` | `agents/human.py`, `human_creation.py`, `human_params.py`, `human_setups.py` (docs/mujoco-human.md) |
| `agents/tool.py` | `agents/tool.py` |
| `agents/furniture.py` | `agents/furniture.py`; the meshes are built by `assets/build.py` |
| `scratch_itch.py`, `scratch_itch_envs.py` | the same two files |
| `feeding.py`, `drinking.py` and their `*_envs.py` | the same four files; what the two tasks share is `mouth_task.py` |
| `bed_bathing.py`, `arm_manipulation.py` and their `*_envs.py` | the same four files; what the two tasks share is `bed_task.py` |
| `human_testing.py` `HumanTestingEnv` | `human_testing.py` |
| `util.py` (`point_on_capsule` and others) | `util.py` (the rest when a task needs it) |
| `assistive_gym/__init__.py` (registration) | `assistive_mujoco/__init__.py` (namespace `assistive_mujoco/`, version `-v0`) |
| `assistive_gym/train_sb3.py` | `assistive_mujoco/train_sb3.py` (moved by card #74): config key `env_module` imports the registering package in the trainer and every worker; `assistive_mujoco/learn.py` is the entry point |
| `assistive_gym/config.ini` | `assistive_mujoco/config.ini` (copy, checked by a test) |

## 2. PyBullet calls and their MuJoCo equivalents

| Purpose | PyBullet (reference) | MuJoCo (port) |
| --- | --- | --- |
| World and settings | `p.connect(DIRECT)`, `resetSimulation`, `setTimeStep(0.02)`, `setGravity(0, 0, -9.81)` on every reset | one compiled `MjModel` per (task, gender), deep-copied per env; `Simulator.reset` = `mj_resetData` + `apply_settings` (timestep 0.02, gravity −9.81) + `mj_forward`; `Simulator.step` checks the settings every step and raises if they changed |
| Per-body gravity (Zackory's bullet3) | `body.set_gravity(0, 0, 0)` on robot, human and tool at the end of reset | `body_gravcomp = 1` on every robot, human and tool body (gravity compensation: MuJoCo applies the opposite of the body's weight); other bodies feel gravity |
| Loading bodies | `loadURDF`, `createMultiBody` at reset | `MjSpec` composition once per model (`core/scene.py`), generated MJCF only |
| Stepping | `stepSimulation` × `frame_skip` (5 × 0.02 s) | `mj_step` × 5 (0.02 s, `implicitfast`; with servos, `mj_step1`, the servo reference, `mj_step2`), then `mj_forward` (`Simulator.forward`) so poses, velocities, contacts and contact forces belong to the new state |
| Joint control | `setJointMotorControlArray(POSITION_CONTROL, positionGains=0.05, forces=1)` (robot); human right arm 0.01 / 1 × strength, tremor 0.05 / 1 | card #102: a bounded velocity row of MuJoCo's constraint solver per joint (dof friction loss = the reference force, reference acceleration `(rate (q* − q) − q̇) / dt` set before every physics step, `rate = gain / 0.02 s`), all solved together with contacts, limits and welds (`Simulator.set_servos`); the actuator only holds the target. Card #85's per-joint position actuators remain as `servo_rule='independent'` (section 4, difference 2) |
| Human joint limits | Bullet's own limit constraint; for a human in `env.agents` also `enforce_joint_limits()` after every `stepSimulation` (`env.py:225-229`): a joint past its limit is reset to it with velocity 0 (`agents/agent.py:240`). A non-controllable human is in `env.agents` only with a tremor (`env.py:130`), so only a tremor human is clamped | MuJoCo's soft limit constraint; for a tremor human only also `Simulator.clamp_joints` after every `mj_step` on the live joints (`set_joint_clamp`, the `jnt_range`): angle set to the limit, velocity 0, with the limit kept active at the limit by a 1e-6 rad limit margin (card #85 runs 4–5; section 4, difference 3) |
| Reading joints | `getJointStates` | `data.qpos[qposadr]` |
| Setting joints | `resetJointState` | write `data.qpos`, then `mj_kinematics`/`mj_forward` |
| Link pose | `getLinkState(...)[4:6]` (link frame), `[0:2]` (COM frame) | `data.xpos`, `data.xquat` (body frame = URDF link frame); `data.xipos` for the COM; sites for named points |
| Base pose | `getBasePositionAndOrientation` | fixed bodies are placed at build time; `data.xpos[root]` |
| Velocity of a link | `getLinkState(computeLinkVelocity=True)[6]` | `mj_objectVelocity(mjOBJ_SITE, ...)` on the end-effector site |
| Contacts and forces | `getContactPoints(bodyA, bodyB)`: normal force `[9]`, position on B `[6]` | `data.contact[i]` with `geom1/geom2`, `contact.pos` (midpoint between the surfaces), normal force = first component of `mj_contactForce` (`Simulator.contacts`) |
| Distance queries | `getClosestPoints(distance=d)` | `mj_geomDistance(..., distmax=d)` over geom sets (`Simulator.min_distance`) |
| Collision filtering | `setCollisionFilterPair`; human self-collision via `URDF_USE_SELF_COLLISION` plus `human_creation` pair rules | `<exclude>` body pairs (`scene.exclude_contacts`); bodies welded together never collide in MuJoCo; the human's pairs follow `human.upstream_self_collision` |
| Static bodies | mass 0 | bodies without joints (welded to the world); they keep their real mass (and `gravcomp`), which has no effect while welded |
| Making a pose static | set joint angles, mass 0 on every link | build time: `scene.freeze_joints` (compile, set the angles, take MuJoCo's own forward kinematics, write the parent-relative poses, delete the joints); per reset (the human's pose depends on `limit_scale`): `SeatedPoser.apply` writes the frozen bodies' `body_pos`/`body_quat` from the jointed human's kinematics |
| Fixed attachment (tool in gripper) | `createConstraint(JOINT_FIXED)`, `maxForce=500` | child body of the end effector (exactly rigid) |
| Inertia | `loadURDF` without `URDF_USE_INERTIA_FROM_FILE`: Bullet replaces the URDF tensors by its own from the collision shapes; `createMultiBody` (human): from the link's collision shape, COM at the link frame | URDF tensors (robot); collision shapes as uniform solids, scaled to the reference mass (human, tool) (section 4, difference 4) |
| IK | `calculateInverseKinematics` (null space towards a random rest pose), random restarts | `SiteIK`: damped least squares on position and orientation (rotation weighted ½ to match the success test), active-set joint limits, random starts over the joint ranges |
| Quaternions / Euler | `(x, y, z, w)`; `getQuaternionFromEuler` = fixed-axis X, Y, Z | `(w, x, y, z)` inside the port; `transforms.quat_from_euler` reproduces PyBullet's convention (tested); observations convert back to `(x, y, z, w)` |
| Seeding | `self.np_random` (Gymnasium) | the same; every random draw comes from `self.np_random` |
| Closing | `p.disconnect` | `Simulator.close` drops `MjModel`/`MjData`; `env.close()` also drops the IK solver (`SiteIK.close`), so nothing in the env refers to a model or data afterwards; idempotent, later `reset` raises |

## 3. Assets: URDF and OBJ to MJCF by script

`python -m assistive_mujoco.envs.assets.build` writes everything under `assistive_mujoco/envs/assets/`;
`--check` rebuilds into a temporary folder and diffs (a unit test runs it). No file under
`assets/` is edited by hand.

* **Jaco** (`jaco/jaco.xml`): the reference URDF `jaco/j2s7s300_gym.urdf` read with MuJoCo's
  URDF importer, `fusestatic=false` so the end-effector (PyBullet link 8) and finger-tip
  frames stay bodies. MuJoCo cannot read COLLADA; each `.dae` is replaced by its `.STL`
  twin from the same folder. Loading the URDF in PyBullet with DAE and with STL meshes
  gives link collision boxes that agree to 0.015 mm at 20 random poses (`meshes.txt`), so
  the collision geometry is the same. Zero-size boxes of the end-effector link are dropped.
  Geoms are named `<link>_collision<k>` / `<link>_visual<k>`; a site `end_effector`
  marks link 8. Actuators, armature, gravity compensation and the finger pose are task
  settings added by `envs/agents/jaco.py`, not part of the asset.
* **Wheelchair** (`wheelchair/wheelchair.xml`): `wheelchair_jaco.urdf`. Bullet builds one
  convex hull per object of a VHACD OBJ; MuJoCo builds one hull per mesh, so the build
  splits the VHACD file into one OBJ per convex part (44 parts). Visual OBJ copied without
  material lines; scale 0.15; the arm-mount post and bar are visual-only cylinders, as
  in the URDF.
* **Scratcher** (`scratcher/scratcher.xml`): `tool_scratch.urdf` as one body: handle box
  (PyBullet base), shaft cylinder and tip sphere (links 0 and 1), 0.1 kg each as in the
  URDF (0.3 kg; inertia from the three shapes), site `tool_tip` (link 1's frame).
* **Capsule human** (`human/human_{male,female}.xml`): built from `envs/human_params.py`,
  which holds the numbers of `human_creation.py` (50th-percentile male 78.4 kg and female
  62.5 kg, `radius_scale = height_scale = 1`). PyBullet needs one link per joint (42
  links, 23 of them massless helpers); MuJoCo bodies carry several joints, so the model has
  the 19 links with a shape and all 41 hinge joints (upstream's 42 joints but the fixed joint 24; earlier
  versions of this document said 40), with joint anchors placed so every
  body frame equals the matching reference link frame (`human_params.LINK_ALIASES` maps the
  reference names, e.g. `right_shoulder` → `right_upperarm`). Head: the VHACD mesh split
  into convex parts (8 male, 9 female), scale 0.89. Masses: `m × fraction` of
  `human_creation.py` per body; inertia from the body's collision shapes as uniform solids,
  scaled to that mass (`human_creation.set_inertia_from_geometry`). Joint limits are written to 6
  significant digits (at most 5e-6 rad from the reference's degrees).

* **Bed** (`bed/bed.xml`, card #69): `bed/bed.urdf` (scale 1.1, rpy (π/2, 0, 0)). The VHACD
  file `bed_single_reduced_vhacd.obj` is split into one OBJ per convex part (58 parts, collision group 3); the
  visual `bed_single_reduced.obj` copied without material lines. Friction is a scene setting
  (`envs/agents/furniture.py` `Bed.set_friction`: Bullet's bed 5 × human 0.5 = 2.5 on the bed geoms).
* **PR2, Baxter, Sawyer, Panda, Stretch** (`<robot>/<robot>.xml`, card #68,
  `build.build_robot`): the URDFs upstream loads (`build.ROBOT_URDFS`) read with the same
  importer settings as the Jaco. Before the import the build drops `<visual>`,
  `<transmission>`, `<gazebo>` and `<mimic>` (Bullet ignores mimic), replaces every collision
  mesh (STL, OBJ or DAE) by its convex hull as an OBJ (Bullet collides with the hull; scale
  baked in), drops meshes thinner than 1e-5 m (the Stretch's flat ArUco markers, which cannot
  be hulled), and keeps `<dynamics damping>` (Zackory's bullet3 applies it). Inertia: massless
  links get none; a tensor that is not positive definite, breaks the triangle inequality or is
  a placeholder (radius of gyration at least 0.3 m on a link under 5 kg, the Panda's
  1 kg m² entries) is replaced by the inertia of the link's collision hulls as uniform solids at
  the URDF mass and centre of mass (a 1 cm ball without hulls). Sites: `base_frame` (the root
  link's inertial frame, which PyBullet's base pose reports), `tool_mount` (the tool link's
  inertial frame, the parent frame of upstream's tool constraint) and `end_effector`. No
  visual geoms: the robots render with their collision hulls.

Provenance: all source assets come from the fork's `legacy/assistive_gym/envs/assets/`
(Assistive Gym, MIT). The Jaco description was generated from Kinova's
`j2s7s300_standalone.xacro` (named in the URDF header; its licence was not checked on
this card). Assistax's MJCF assets and MuJoCo Menagerie were not used.

## 4. ScratchItchJaco: what is the same and what differs

Same as upstream `fb799c3` (`scratch_itch.py`, `env.py`, `agents/jaco.py`, `agents/human.py`,
`human_creation.py`; values card #84 recorded are in section 5):

* **Physics settings.** 0.02 s step, 5 steps per 0.1 s control step, world gravity
  −9.81 m/s². Robot, human and tool feel no gravity: upstream sets their per-body gravity to
  0 at the end of reset, the port gives every one of their bodies `gravcomp = 1`. Bodies
  made later (the target marker, no collision) feel gravity in both.
* **Masses.** Jaco links from the URDF, human `m × fraction` of `human_creation.py`
  (50th percentile: 78.4 kg male, 62.5 kg female), tool 3 × 0.1 kg. No body is massless:
  where upstream sets a body's mass to 0 to make it static, the port welds it and keeps its
  mass.
* **Robot servo.** Position control of the 7 arm joints with upstream's gain 0.05 and force
  limit 1 N m, no armature, no joint damping. Bullet turns the gain into a velocity target,
  `q̇* = 0.05 (q* − q) / 0.02 s = 2.5 s⁻¹ (q* − q)`. With the largest target step (0.25 rad)
  that is at most 0.625 rad/s.
* **Human.** Static except the 10 right-arm joints of upstream's `right_arm_joints`
  (pecs x, y, z, shoulder x, y, z, elbow, forearm, wrist x, y). They hold the seated pose with
  upstream's reactive servo (gain 0.01, i.e. 0.5 s⁻¹, force 1 N m × strength); with the
  tremor impairment, gain 0.05 (2.5 s⁻¹) and force 1 N m towards the seated pose plus the
  tremor offsets, whose sign alternates every control step. Impairment draws as upstream:
  `limits` scales the joint limits by `limit_scale ~ U(0.5, 1)`, `weakness` the force by
  `strength ~ U(0.25, 1)`, `tremor` draws 10 offsets `~ U(−10°, 10°)`.
* **Seated pose.** Upstream's rule for every human joint: `q = clip(pose, lo · s, hi · s)` with
  `s = limit_scale` and pose right shoulder x 30°, elbows −90°, hips x −90°, knees 80°, all
  else 0. So the left shoulder x sits at −5 s° (the end of its range), and the elbows clip
  at −128 s° when `s < 90/128`. The 10 live joints get the scaled limits.
* **Human self-collision.** Upstream's pair rules (`human.upstream_self_collision`): right
  arm links 3–9 with the base and links 10+, left arm 13–19 with links −1…9 and 20+, legs
  with the trunk and the other leg; every other pair is excluded.
* **Observation**, 30 float32 values in the robot base frame: position and orientation
  `(x, y, z, w)` of the tool tip (upstream's observation link, tool link 1), tool tip minus
  target, target, 7 joint angles wrapped to [−π, π], right shoulder, elbow and wrist
  positions, total contact force on the tool.
* **Action**, 7 values in [−1, 1]: clipped, × 0.05, added 5 times to the measured joint
  angles (a joint whose next increment would cross a limit stops at the limit), sent as
  joint targets. Up to 0.25 rad per step.
* **Reward**: `−|target − tool tip|` (× 1.0) `− |action|` (× 0.01, unclipped action as in the
  reference) `+ 5` for a scratch (contact of shaft or tip within 2.5 cm of the target,
  moved more than 1 cm since the last scratch, under 10 N) `+` human preferences
  (`−0.25 |v_ee| − 0.01 (F_human − F_target) − 0.05 F_target if F_target ≥ 10 N`). Weights
  from `config.ini`. `info` keeps the reference's keys (`total_force_on_human`,
  `task_success` against the threshold 25, lengths) and adds `reward_terms`.
* **Episode**: 200 steps, ended by `truncated`; never `terminated`.
* **Reset**: the random draws before the IK are the reference's, in its order (floor
  friction, gender, impairment and its parameters, skin tone); human at `(0, 0.03, 0.89 |
  0.86)`, wheelchair at `(0, 0, 0.06)`, robot base at `(−0.35, −0.3, 0.36)` with yaw −π/2,
  tool offset `(0, 0, 0.02)` and rpy `(0, −π/2, 0)` on link 8, gripper at 1 rad, target on
  the right upper arm or forearm with the reference's `point_on_capsule`.

Differences, each with its reason. 1–3 are the simulators' contact model and solver; the
rest are choices.

1. **Contact model.** MuJoCo soft contacts with the settings of `core/contact.py` (card #81,
   `docs/mujoco-contact.md`) on every colliding geom but the floor: `solref` (0.04 s, 1),
   the time constant MuJoCo's `refsafe` enforces at the 0.02 s step anyway (2 × dt; at card
   #67's 0.005 s step MuJoCo's default 0.02 s applied); MuJoCo's default `solimp`; sliding
   friction 0.25.
   Bullet resolves contacts as rigid constraints with error reduction and can stop a body at
   the surface before the bodies overlap (speculative contact); MuJoCo acts once they
   overlap. Card #81's probe pushed the same tool onto the same arm in both: impulses agree
   within 1.4 %, the resting force under a 2 N push within 1.5 %, the impact peaks are
   1.07–1.61 × upstream's. Stiffer contacts are worse: 0.03 s gives 1.4–2.2 × upstream's
   peaks and a tool that never settles, and 0.02 s gives 2.1–3.5 × and throws the tool back
   (card #81 run 3). **Friction**:
   upstream leaves every robot, human, tool and wheelchair link at Bullet's default lateral
   friction 0.5 (the tool's rolling and spinning friction 0.001; card #84 `bodies.csv`), and
   Bullet multiplies the values of a pair (`btManifoldResult::calculateCombinedFriction`,
   Zackory bullet3 `0e932fd`, `src/BulletCollision/CollisionDispatch/btManifoldResult.cpp`
   lines 56–66), so robot–human, tool–human and robot–tool pairs have friction
   0.5 × 0.5 = 0.25. MuJoCo gives a pair the larger of its two values, so 0.25 on every
   geom gives the same pairs 0.25 (`condim` 3, sliding friction only). Until card #81 the
   port kept MuJoCo's default 1.0, four times upstream's (card #85 review, finding 3;
   `2026-12-09-card85-run4-checks/friction.txt`). The current card #85 force numbers in section
   5 are run 5's, with 0.25 (`checks/friction.txt`); the values there that are labelled run 2,
   run 3 or run 4 at `a2b4ad9` come from runs with 1.0.
   The floor keeps MuJoCo's defaults and its randomised friction, which pairs with the
   wheelchair as max(draw, 0.25) in the port and draw × 0.5 upstream; the wheelchair is
   fixed, so that has no effect here. The contact position is MuJoCo's `contact.pos`
   (between the surfaces), not the point on the human the reference reads. **What remains**
   since card #102's servos: with card #81's random actions the port's highest forces on the
   person exceed upstream's (step ends, 90th percentile 11.68 against 8.17 N, maximum 33.10
   against 19.27 N), while its time with force comes close (4632 physics substeps against
   4766; section 5, "Card #102"). **Before them**, with card #85's servos and run 4's joint
   clamp (all impairments), at fork `e0a6199`, the port's forces were lower than upstream's and
   it had force on the person for less of the time:
   * The per-seed peak's 90th percentile, read in the last physics substep in both, is 3.54
     against 8.17 N; the step-end peak over 100 seeds is 15.14 against 19.27 N.
   * The port has force on the person in 808 steps against 1019 in total (only 39 steps have
     force in both), and on 1793 physics substeps against 4766: the total time with force,
     not the length of single contacts (card #113).
   * Card #81 runs 2–3 reported "402 against 973 contact steps". That compared the port's
     after-step read with upstream's last substep; card #81 run 4 counts both the same way.
   * Card #85 run 5 limits the clamp to a tremor human; this comparison was not rerun on that
     code.
   * **Card #102 (coupled servos, difference 2) reran it** with card #81's tool at fork
     `d092df2`, for both servo rules on the same code (hub `card102/card81-coupled/` and
     `card81-independent/`, `forces_comparison.txt`, against card #81's `upstream-r3`):

     | Measure | Upstream | Coupled (port now) | Card #85's rule |
     | --- | --- | --- | --- |
     | Physics substeps with force on the person | 4766 | 4632 | 1671 |
     | Steps with force in any substep | 1019 | 1155 | 810 |
     | Steps with force in the last substep | 971 | 940 | 348 |
     | Last-substep peak, 90th percentile | 8.17 N | 9.16 N | 3.54 N |
     | Step-end peak, 90th percentile | 8.17 N | 11.68 N | 3.37 N |
     | Step-end peak, max | 19.27 N | 33.10 N | 8.55 N |
     | Any substep, max | 73.41 N | 47.88 N | 31.16 N |

     With the coupled servos the port's total time with force on the person is 97 % of
     upstream's, against 35 % before. Its percentiles are close to upstream's, and its largest
     step-end peaks are higher. Each simulator makes its own reset states, so only 56 steps
     have force in both (`step_overlap.txt`). On card #84's scripted touches the port's peaks
     are 2.01 × upstream's (median over 10 seeds; 0.81 before) and its hold forces are close
     (`touch_summary_default.txt`). Card #85's rule at this commit reproduces card #81 run 2's
     numbers (8.55 N, 1671 substeps), since the tremor-only clamp seldom acts.

   No contact setting tried closes the gap, though friction 1.0 raises the port's time with
   force. Card #81 found the servos (difference 2) to be the largest cause: stiffer person
   servos moved the time with force most of the way, and the last-substep 90th percentile
   came close to upstream's only with the robot's servos stiffened too
   (`docs/mujoco-contact.md` sections 3–4). Card #102's coupled servos, which emulate
   Bullet's motors instead of stiffening them, close most of that gap (table above).
2. **Servo emulation (card #102).** Bullet's position motor (`btMultiBodyJointMotor`, Zackory
   bullet3 `0e932fd`) is one row of its constraint solver: in every 0.02 s step it drives the
   joint velocity to `rate (q* − q)` (`rate = positionGain / dt`: 2.5 s⁻¹ for the robot and a
   tremor human, 0.5 s⁻¹ for the reactive human; `q` at the start of the step) with an impulse
   of at most `force × dt`, and its sequential-impulse solver (50 iterations) finds the motor,
   contact, joint-limit and tool-constraint impulses together.

   *The port's rule* (`servo_rule='coupled'`, the default; `Simulator.set_servos`) puts the
   same row into MuJoCo's solver. Each of the 17 servos (7 Jaco joints, 10 live human joints)
   is a dof friction-loss row, whose force MuJoCo bounds by `dof_frictionloss`, set to the
   force limit. Before every physics step (between `mj_step1` and `mj_step2`) and in
   `Simulator.forward`, the row's reference acceleration is replaced by
   `(rate (q* − q) − q̇) / dt` (`Simulator._servo_reference`). MuJoCo's Newton solver then
   solves, every physics step, the bounded joint-velocity problem of all servos together with
   the contacts, joint limits and welds: every servo below its limit reaches `rate (q* − q)`
   after the step, and every other one pushes with exactly its limit, all coupled through the
   mass matrix and the contacts. That is the problem Bullet's solver works on, solved here to
   Newton's tolerance. The rows have MuJoCo's largest impedance, 0.9999 (`SERVO_SOLIMP`), so
   one step reaches the target velocity within 0.1 % (`test_servo_reaches_its_velocity_target_in_one_step`). Softer
   rows lose the parity: impedance 0.99 gives 0.059 / 0.12 rad, 0.9 gives 0.21 / 0.69 rad
   (`card102/proto/sweep_solimp.txt`). The position actuators stay in the model, with zero
   gains, only to hold the targets in `data.ctrl`; their `forcerange` records the limit.
   *Cost per step:* 17 more rows in each physics step's solve, and a NumPy update of their
   reference accelerations, 6 times per control step (5 physics steps and the final
   forward). On the jetson, `Simulator.step` takes 1085 µs per control step against 463 µs with card #85's rule (mean of 20 seeds × 100 random steps, fork `aacb554`, `card102/checks/cost.txt`). The reference updates take 44.8 µs per call, about 270 µs per control step; the remaining 350 µs was not split between the larger solve and the split forward's extra Python calls. With resets, one process runs 298.9 steps/s against 359.9 (`card102/speed-*/speed.txt`); other card runs shared the machine. Run 1 found the reference update at 101.6 µs per call while it searched the rows by type; since `aacb554` it indexes them by position (MuJoCo puts the dof friction rows first among the friction rows, in dof order), falls back to the search otherwise, and a test checks that both paths give the same reference.

   *Free space* (`card102/checks/response.txt`, `response_steps.csv`): from upstream's seed-0
   pose with card #84's sequences, the worst joint-angle difference from upstream is 0.0028
   rad over 70 single-joint steps and 0.0020 rad over 24 sine steps (zero action: 0). Card
   #85's rule gave 0.095 and 0.14 rad. The residual builds up only while joints 1 and 2
   accelerate at their force limit, where the port gains about 2 % more speed per step than
   upstream. Bullet's default link damping (0.04 linear and angular, not ported) applied to the
   robot gives 0.0022 / 0.0017 rad, so it explains about a fifth. Bullet's robot inertias give
   0.0030 / 0.0029 rad, so they do not explain it. The rest is not attributed
   (`card102/proto/link_damping.txt`, `inertia_and_chatter.txt`). A saturated servo pushes
   with exactly its limit while the other servos hold their joints: joint 1 alone then
   accelerates against its locked inertia `M_11` (test, within 5 %), as upstream's did
   (implied 0.763 against the locked 0.746 kg m²); card #85's servos let the other joints give
   way (0.714).

   *Blocked joints* (`card102/checks/hold.txt`): a motor holds its target velocity with any
   force up to its limit, so it needs no angle error. Under a 2 N push on the forearm for
   1 s, the person's live arm (strength 1) moves 9.2e-5 rad and 0.02 mm, against card #85's
   0.076 rad and 51 mm. In card #81's probe on the live arm (`card102/card81-coupled/`) the tool
   moves the touched point 0.02–0.41 mm, against upstream's 0.05–0.29 mm and card #85's
   28–30 mm. Link 6 moves it 0.17–6.63 mm, against upstream's 0.02–0.19 mm and card #85's
   21–24 mm; the 6.63 mm is at the fastest launch, 0.5 m/s. At
   strength 0.4 (limit 0.4 N m) the push exceeds the limit and the arm gives way under both
   rules (0.14 and 0.070 rad).

   *Chatter* (`card102/checks/chatter.txt`, `chatter_events.csv`; 30 seeds × 200 random steps,
   double velocity reversals within a control step): 15 robot and 0 human reversals, against 0
   and 2 with card #85's rule at the same commit (card #85 run 3: 4 and 3). This is more robot
   reversals than card #85 allowed. 12 of the 13 events (which hold the 15 reversals; an event
   can hold more than one) happen in control steps with a contact: the tool or a finger on the
   wheelchair in 7, the tool or link 2 on the person in 6 (one event has both):
   * the robot's servos push at their 1 N m limit;
   * MuJoCo's soft contact pushes the link out within one 0.02 s step;
   * the contact disappears, and the servos push the link back in.

   For example, seed 5, step 82, wrist joint 6 runs 0.165, 0.452, −0.197, 0.237, −0.113 rad/s
   with the tool on the wheelchair in alternate substeps
   (`card102/proto/one_event_seed5_step82_joint6.txt`). One event (seed 24, step 194, joint 3)
   has no contact: several servos saturate together. Bullet catches a contact before the
   bodies overlap (speculative contact, difference 1), so upstream may not bounce this way;
   that was not measured. Softer rows remove the reversals only by losing the parity (above),
   so the rule keeps hard rows and leaves the contact side to follow-up hub card #120.

   *Rules not chosen.* A standalone box-constrained solve over the 17 servo dofs before each
   step, applied as joint torques, gives the same free-space parity (0.0027 / 0.0020 rad), but
   the contacts are not in that solve, so a blocked servo would not push up to its limit. In
   Python (projected Gauss–Seidel) it took 11.80 s for the three sequences, against 0.29 s
   (`card102/proto/coupled.txt`, wall time under load). Card #85's rule stays selectable for comparisons
   (`servo_rule='independent'`, not upstream's behaviour): position actuators
   `τ = clip(kp (q* − q) − kv q̇, ±force)` with `kp = rate kv`, `kv = I_j / dt` and
   `I_j = 1 / (M⁻¹)_jj`, recomputed every control step (`refresh_servo_damping`), each force
   clipped on its own. Its rules for choosing `kv`, and why stiffer ones chattered, are in card
   #85's record (`checks/chatter.txt`).
3. **Constraint solver.** Bullet: sequential impulses, 50 iterations (card #84). MuJoCo:
   Newton (default 100 iterations, tolerance 1e-8), pyramidal friction cone, integrator
   `implicitfast`. Joint limits are MuJoCo soft constraints, so a joint pushed against its
   limit can pass it within a step; Bullet's limit constraints are part of its solver. (Zackory's bullet3 keeps the limits of
   `createMultiBody` joints, which card #84 recorded; stock pybullet reports (0, −1) for
   them.) **Human:** upstream also resets a human joint past a limit to the limit with
   velocity 0 after every physics step (`enforce_joint_limits`, see the table in section 2),
   but only for a human in `env.agents`, and a non-controllable human is added there only
   with a tremor (`env.py:130`). So upstream clamps a tremor human, and the other impairments
   (none, `limits`, weakness) have Bullet's limit constraint alone. The port does the same:
   with a tremor, `Simulator.clamp_joints` clamps the 10 live joints (the welded joints cannot
   move); with any other impairment the port has MuJoCo's soft limits alone (card #85 run 5;
   run 4 clamped every impairment, Codex review 3, finding 1). `Simulator.reset` clears the
   clamp and restores the model's limit margins, because the simulator is reused for the
   next episode of the same gender.

   *The clamp's limit margin.* MuJoCo activates a joint limit only while the joint is closer
   to it than its margin (default 0). A joint the clamp had put exactly on its limit
   therefore moved past it freely in the next substep, and its child joints got no reaction
   force from the limit. That clamp added energy: with the arm under gravity (`gravcomp` off
   on the arm) the hand rose up to 0.73 m above its start. The clamped joints therefore get a
   limit margin of 1e-6 rad (`Simulator.CLAMP_LIMIT_MARGIN`), which keeps the limit
   constraint active while a joint rests on its limit (meant to act like Bullet's limit
   constraint, which is part of its solver; Bullet's behaviour was not measured). The solver
   then holds the joint and its children together, and the clamp removes only what the soft
   constraint lets through. The energy test checks one setup: `gravcomp` off on the arm, zero
   action, contacts off, 5 s, a tremor human at `limit_scale` 1 and the clamp switched on by
   hand at `limit_scale` 0.6. There the hand sinks and never rises more than 1 cm; with
   margin 0 it rises 0.63 and 0.59 m (`test_clamped_arm_under_gravity_sinks_and_never_rises`;
   hub `2026-12-09-card85-run5-probes/energy_test_margin0.txt`). That shows the margin stops
   that rise in this setup, not that the clamp adds no energy in every state. With contacts on,
   the falling hand touches the robot's links 1 and 2 at `limit_scale` 0.6 and then rises:
   3 mm at `a2b4ad9`, 1.15 cm after card #81's contact settings were merged (fork PR #13), with
   card #85's per-joint servos. Card #81 run 3 measured that this rise needs both the contact and
   the clamp: with the clamp off, or with the robot and tool colliding with nothing, the hand does
   not rise (hub `…card81-contact/port-r3/clamp-contact-rise/arm_rise.txt`). Run 4 called the
   rise "the contact, not the clamp"; card #81's measurement shows it needs both. **Card #109
   ran the same setup in upstream: its clamp lifts the arm under contact too** (6–28 mm on 50
   of its poses with the clamp switched on by hand, none without it). From the port's own 50
   start poses, with card #102's coupled servos, the port's rise is at most 6.6 mm and never
   above upstream's at the same pose; from upstream's 50 poses it reaches 36 mm and is above
   upstream's on 19 poses, by up to 22 mm, where the robot's contact force is 2.4 times
   upstream's at the same pose (median; 1.3 times elsewhere; the cause was not isolated). A tremor human, the only one the env clamps, rises on neither side. The clamp is
   unchanged; `tests/mujoco/envs/test_clamp_under_contact.py` pins the result with contacts on
   (`docs/mujoco-contact.md` section 7). In the env the clamp acts only on a tremor human, and
   no tremor seed of 0–999 reached a limit under random actions (below).

   *Measured, seeds 0–999 × 200 random steps at the run 5 code* (hub
   `2026-12-09-card85-run5-probes/`, `README.md`). The clamp is on for the 246 tremor seeds,
   and none of them reaches a limit (0 clamps), so in these runs the clamp never acts. With
   soft limits alone, no `none` or weakness seed passes a limit. 64 of the 260 `limits` seeds
   do (the elbow on 61, the wrist on 3), pushed by the robot. Within a substep the largest
   excursion is 0.0495 rad (seed 214), and at control-step ends it is 0.0323 rad; 16 seeds
   end a step more than 0.02 rad past. Seed 152 is 0.048 rad past within step 1 and 0.031 rad
   at its end. These are card #85's servos; with card #102's coupled servos seed 152 goes
   0.0586 rad past within a substep and 0.0360 rad at a step end (`card102/pytest-all.txt`), and
   the sweep over seeds 0–999 was not rerun. This is the soft limits' behaviour, as upstream has Bullet's limit alone
   there; how far upstream's joints pass their limits was not measured. With the clamp on
   every impairment (run 4, merged code `fd7b02d`) no joint was past a limit after a substep.
   The forces of the tremor, `none` and weakness seeds are identical to run 4's. On the
   `limits` seeds the peak substep force is lower on 57, higher on 3 and equal on 200; the
   largest is 173.8 N (seed 831; 210.0 N with run 4's clamp). No seed is unstable or over
   1000 N. All 53 touching resets (difference 8) are `limits` resets. There the elbow starts
   exactly on its clipped limit, and with margin 0 MuJoCo's limit is not active at the limit,
   as before run 4. Their reset-state force reaches 172.4 N (seed 831; 208.2 N with run 4's
   clamp and margin on the merged code), which is consistent with the arm giving way more
   (not measured separately).
   `enforce_realistic_joint_limits` (the learned arm-pose model) applies only to a
   controllable human, so not here (card #69). **Robot:** upstream does not clamp the robot's joints; the
   port's robot joints have the soft limits only, and the measured angles stay within 0.02
   rad of them (test).
4. **Inertia.** Upstream never uses inertia tensors from files: `loadURDF` without
   `URDF_USE_INERTIA_FROM_FILE` makes Bullet compute them from the collision shapes, and
   `createMultiBody` (the human) puts each link's centre of mass at the link frame with the
   inertia of the shape's bounding box. The port uses the physically meaningful values:
   * **Robot:** the URDF's tensors (Kinova's). Bullet's differ, e.g. link 2: URDF principal
     inertias 0.00247, 0.00247, 0.00038 kg m², Bullet's 0.00506, 0.00113, 0.00503 (card #84
     `bodies.csv`). Putting Bullet's values into the port changes the arm-response drift
     of difference 2 only from 0.095 to 0.083 rad and from 0.14 to 0.12 rad
     (`checks/response.txt`), so the drift is the solver's, not the inertia's. With card
     #102's coupled servos they give 0.0030 and 0.0029 rad, against 0.0028 and 0.0020 rad with
     the URDF's (`card102/proto/inertia_and_chatter.txt`).
   * **Human:** collision shapes as uniform solids scaled to the body's mass, centre of mass
     in the shape. E.g. male right upper arm: port COM 0.1395 m below the shoulder,
     principal inertias 0.0258, 0.0258, 0.0023 kg m²; PyBullet COM at the shoulder,
     0.0303, 0.0303, 0.0032 (`checks/inertia.txt`). About the shoulder the port's arm is
     2.5 × harder to turn (0.0258 + 2.5872 × 0.1395² = 0.076 vs 0.030 kg m²), so a pushed
     arm moves less than upstream's.
   * **Tool:** 3 × 0.1 kg with the shapes' inertia, 3.6e-4, 3.6e-4, 5.1e-5 kg m² about the
     tool's COM. The URDF says 1 kg m² per link (not physical); Bullet ignores that and
     uses 4e-6 to 4e-5 kg m² per link about each link's COM (card #84 `bodies.csv`).
5. **Static human.** Welded bodies with their real mass and `gravcomp` (no effect while
   welded); upstream gives the static links mass 0 and its static human's base (the
   chest) mass 0 from creation (`baseMass=0 if static else m*0.1`). Upstream's static links
   did not move in card #84's 200-step hold test; welded bodies cannot.
6. **Tool attachment.** A child body of the end effector: exactly rigid. Upstream uses a
   fixed constraint limited to 500 N per row; card #81 measured its rows at no more than
   19.60 N and 0.72 N m (100 seeds × 200 random steps) and 14.18 N and 0.30 N m (card #84's
   touch), so the limit never acts. The constraint is not rigid: upstream's tool tip drifts
   up to 2.9 mm from the rigid pose. On the control steps where the tool pushes on the person,
   the largest drift anywhere in the step is at most 1.07 mm; drift and contact were not
   matched substep by substep. Whether the compliance changes the tool's forces, or any gap,
   is not tested (card #81 runs 3–4).
7. **Gripper.** Fingers frozen at the task's opening (1 rad) as static geometry; upstream
   holds them with position motors (gain 0.05, force 500 N m). The tool never touches them
   (excluded pairs, as upstream).
8. **Initial pose.** IK algorithm as card #67 (damped least squares with active-set limits,
   at most 100 restarts; upstream: PyBullet's IK, 1000 restarts × 3 attempts), same success
   test (1 cm and `|q* − q| < 0.01`). Every restart's solution is tested in the scene
   (`AssistiveMujocoEnv._initial_pose`, card #85 review, finding 1):
   * **never used**: the moving arm (links 3–7, gripper) or the tool within 5 cm of the
     person (the fork's card #44 clearance), or any part touching the wheelchair; with no
     other solution the reset raises `InitialPoseError`;
   * **ranked**, best first: no contact between the whole robot or tool and the person
     (upstream's own test, `get_closest_points(human, distance=0)` on every robot link: it
     counts an IK solve as a success only without contact); then target reached; then the
     whole robot's clearance from the person up to 5 cm (with contact: the smallest
     penetration); then closeness to the target. The search stops at the first solution that
     reaches the target with the whole robot 5 cm away.

   Only the mount, base, link 1 and link 2 (`Jaco.mount_bodies`) may come closer than 5 cm,
   and only when no solution keeps them away. Reason: with `limit_scale < 90/128` the
   clipped elbow puts the right hand next to the Jaco's shoulder. Link 2 turns about joint
   2, whose axis is horizontal, so many arm poses move it; link 1 turns only about the
   vertical joint-1 axis, and on some seeds every solution near the target leaves the hand
   inside it. (Run 2 left these four bodies out of the test altogether, on the wrong premise
   that link 2 also turns only about the vertical axis; for seed 874 it kept link 2 0.4 mm
   inside the hand although a contact-free solution reaching the target exists. The port
   now starts seed 874 contact-free.) Seeds 0–999 (`checks/resets_summary.txt`): 900
   resets keep the whole robot 5 cm from the person; 47 come closer without contact; 53
   start touching (link 1 on all 53, link 2 also on 23; penetration up to 3.6 cm; target
   reached on 50), all `limits` with `limit_scale` 0.503–0.676. On those 53, none of the
   100 restarts' solutions was contact-free. Link 1 moves only with joint 1, and on 23 of
   the 53 no joint-1 angle on a 5° grid clears it, so on that grid no arm pose avoids the
   contact; on the other 30 some joint-1 angle clears link 1 (ignoring the IK target and
   the other links), so a contact-aware IK might find more contact-free starts (hub probe
   `experiments/files/2026-12-09-card85-run3-probes/link1_sweep.py`, output
   `link1_sweep.csv`). Upstream starts such resets in contact as well (its seed 15,
   `limits` 0.527, touches Jaco links 1 and 2: Codex review's spot check; card #84's seed
   15 has contact on all 200 steps). On the 53 touching resets, three samples of the force
   on the person (section 5, "How forces are sampled") give these maxima. The force computed
   in the reset state reaches 172.4 N (seed 831). The first physics substep starts from that
   state, and its force, recomputed with the first random action, reaches 173.8 N. Substeps
   2–5 of step 1 reach 32.5 N, and the state after step 1 holds at most 0.42 N (0 N on 49 of
   the 53). No later substep in 200 random steps exceeds 14.8 N, and no step end 16.1 N
   (run 5 at fork `8781322`, hub probe `2026-12-09-card85-run3-probes/reset_transient.py`,
   output `2026-12-09-card85-run5-probes/reset_transient.csv`). These resets are all
   `limits`, so since run 5 they have the soft limits alone, as upstream. Earlier values
   (reset state / first substep / after step 1): run 3, friction 1.0, soft limits:
   299.5 / 300.3 / 0.58 N; run 4, friction 1.0, clamp: 310.1 / 310.9 / 0.61 N; run 4 on the
   merged code (card #81's friction 0.25, clamp): 208.2 / 210.0 / 0.09 N.
   The moving links and tool keep at least 8.4 cm. Reset time: mean 0.436 s, and 0.959 s on the
   resets within 5 cm, which use all 100 restarts (run 5, machine shared with card #81's
   unattended session; run 4: 0.439 and 0.965 s; run 3: 0.434 and 0.956 s).
9. **Random draws after the IK** differ (the IK consumes different numbers), so for the
   same seed the target point on the arm differs. The parity tests replay upstream's human
   draws (`reset(options={'human_draws': ...})`).
10. **Observation quaternion sign.** `q` and `−q` are the same rotation; the port's sign
    can differ from PyBullet's for the same pose.
11. **Floor.** A plane at z = 0 instead of a 30 m box; its friction is randomised as in
    the reference (it touches nothing in this task).
12. **Reset info** carries `gender`, `impairment`, `limit_scale`, `strength`,
    `human_clearance`, `ik_success`, `ik_restarts` (upstream returns `{}`).
13. **Cloth and particles**: none in ScratchItch. Dressing (cloth) and Feeding/Drinking
    (particles) come with cards #72 and #70.
14. **Rendering (card #82):** `render_mode` `None` (default), `'rgb_array'` or `'human'`,
    from the reference's GUI camera; the scene looks different. See `docs/mujoco-rendering.md`.

### The Kinova ROS model's configured limits beside the simulated ones

Upstream's force limit (and so the port's) is 20–80 times below the effort limits configured
in Kinova's ROS description of the Jaco, and its commanded speed (at most 0.625 rad/s) is just
under that description's velocity limits on joints 1–4 and further under on joints 5–7. These
are the limits configured in the ROS model (`Kinovarobotics/kinova-ros` `924781d`,
`kinova_description/urdf/j2s7s300.xacro` lines 62–123), not a verified hardware
specification: no Kinova datasheet was found on card #85, and none was opened. They are kept
in `envs/agents/jaco.py` `KINOVA_ROS_LIMITS`, not simulated:

| Joint | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Force limit, upstream and port (N m) | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| Effort limit, Kinova ROS description (N m) | 40 | 80 | 40 | 40 | 20 | 20 | 20 |
| Effort limit in the URDF (unused by upstream) (N m) | 2000 | 2000 | 2000 | 2000 | 2000 | 2000 | 2000 |
| Commanded speed, upstream and port, at most (rad/s) | 0.625 | 0.625 | 0.625 | 0.625 | 0.625 | 0.625 | 0.625 |
| Velocity limit, Kinova ROS description (rad/s) | 0.628 | 0.628 | 0.628 | 0.628 | 0.838 | 0.838 | 0.838 |

The commanded speed is 2.5 s⁻¹ × 0.25 rad; in free space, with one joint at full action,
both simulators peak at 0.542 rad/s (card #84 `arm_response.csv`,
`checks/response_steps.csv`).

## 5. Checks against upstream (card #85)

Produced by `tools/upstream_physics_checks.py` and the test suite on the jetson (Orin Nano, CPU),
MuJoCo 3.17.0. The files are in the research hub under
`projects/hri-assistive-sim/experiments/files/`. In this document `checks/` means
`2026-12-09-card85-run5-checks/`: every check was rerun on card #85 run 5 at fork `8781322`,
with card #81's contact settings and the human joint clamp of difference 3 for a tremor human
only. `ppo/` means `2026-12-09-card85-run5-ppo/`, and `probes/` means
`2026-12-09-card85-run5-probes/` (joint limits per impairment, the clamp's energy, the reset
transient; `README.md`). Earlier runs' files: run 4 on the merged code (`fd7b02d`, the clamp on
every impairment) in `2026-12-09-card85-run4-merged-checks/`, run 4 before card #81's contact
settings (`a2b4ad9`) in `2026-12-09-card85-run4-checks/`, `-run4-ppo/` and `-run4-probes/`,
run 3 (`c0a4ea9`) in `2026-12-09-card85-run3-checks/` and `-run3-probes/` (link 1 sweep, the
reset-transient script), run 2 (`0607396`) in `2026-12-09-card85-checks/`. The record is
`experiments/2026-12-09-card85-upstream-physics.md`. Upstream values are card #84's
recordings (upstream `fb799c3` on Zackory's bullet3 `0e932fd`), its run 2 files in the hub's
`experiments/files/2026-12-09-card84-upstream-ref/` (SHA-256 in
`files/2026-12-09-card85-run3-card84-inputs.sha256`; card #85 run 2 read card #84 run 1's,
which differ only in the arm targets, the action text and wall times). They cover
20 resets (seeds 0–19), bodies and joints of seeds 0 and 1 (`limit_scale` 1) and three arm
sequences from seed 0.
Card #67's numbers (fork physics) are in its own record.

Run 5 changes only the `limits` seeds (the only ones whose live joints reach a limit): on
seeds 0–999 the tremor, `none` and weakness seeds have the same peak and reset-state forces as
run 4 on the merged code, and masses, inertias, servo settings, friction and the arm
response's joint angles are byte-identical to that run's files.

| Check | MuJoCo port | Upstream (card #84) | File |
| --- | --- | --- | --- |
| Masses: Jaco links, human bodies, tool | equal to the URDF, `m × fraction` and 3 × 0.1 kg; human 78.4 / 62.5 kg | same (human base 0 kg when static, difference 5) | `checks/masses.txt`, `bodies.csv` |
| Gravity: 2 s of zero action (impairment `none`) | compensated: hand and end effector move 0 m; without `gravcomp` the end effector falls 0.7435 m and the hand 0.0806 m (run 4 merged, clamp on every impairment: 0.744 and 0.267 m; run 3, friction 1.0, no clamp: 0.745 and 0.059 m) | held bodies 0 m, a free body falls 4.65 m in 1 s (card #84 probe) | `checks/gravity.txt` |
| Servo chatter, 30 seeds × 200 random steps | 0 robot, 2 human double reversals; robot ≤ 1.83 rad/s (run 4 merged: 0, 0; run 4 at `a2b4ad9`: 6, 4; run 3: 4, 3; the cause of the changes was not measured) | n/a | `checks/chatter.txt` |
| Free-space arm response, card #84's sequences | zero action: 0 rad; joint steps: worst 0.095 rad (70 steps); sine: 0.14 rad (24 steps, until upstream's first contact) | (the reference) | `checks/response.txt`, `response_steps.csv` |
| Peak force on the human at control-step ends, 100 seeds × 10 / 200 random steps | max 0.00 / 8.74 N (seed 45), 90th percentile 4.20 N, 0 seeds over 1000 N, 26 seeds with contact (run 4 merged: the same; run 4 at `a2b4ad9`: 0.02 / 8.47 N; run 3: 0.20 / 8.05 N) | max 15.79 / 19.27 N, 90th percentile 8.17 N, 0 seeds over 1000 N, 26 seeds with contact | `checks/forces_summary.txt`, `forces_vs_upstream.txt` |
| Peak tool force, same runs | 18.18 N (with friction 1.0, runs 2 to 4 at `a2b4ad9`: 20.16 N) | 21.27 N | same |
| Force on the human in the reset state, same seeds | max 31.13 N (seed 0; run 4 merged: 41.26 N, seed 30; run 3: 35.72 N, seed 0) | not recorded | `checks/forces_summary.txt`, `forces.csv` |
| Peak force on the human in every physics substep, same runs: first substep of step 1 / substeps 2–5 of step 1 / steps 2–200 | 31.04 N (seed 0) / 10.72 N (seed 16) / 24.11 N (seed 15); 0 seeds over 1000 N; peak tool force 24.11 N (run 4 merged: 41.26 / 3.57 / 24.11 N; run 3, which did not split step 1: 35.61 N in step 1, 22.95 N in steps 2–200) | card #84: not recorded. Card #81, its own random actions: first substep of step 1 73.41 N (seed 34), steps 2–200 19.27 N (section 5, "How forces are sampled") | same; card #81 `upstream/up_forces.csv` |
| Live human joints past their limits, same runs: tremor seeds (clamped) / other seeds (soft limits alone) | 29 seeds, 0 clamps, never past a limit / 71 seeds, 5 past a limit, up to 0.0301 rad in a substep (seed 30) and 0.0218 rad at step ends | upstream clamps the tremor human only; its excursions were not measured | same |
| Reset transient on the 53 resets of seeds 0–999 that start touching (all `limits`), 200 random steps each | reset state up to 172.4 N (seed 831); first substep up to 173.8 N; substeps 2–5 of step 1 up to 32.5 N; state after step 1 at most 0.42 N; substeps of steps 2–200 at most 14.82 N; step ends at most 16.12 N; 0 over 1000 N (run 4 merged: 208.2 / 210.0 / 20.5 / 0.09 / 13.13 / 19.66 N; run 3: 299.5 / 300.3 / 180.8 / 0.58 / 12.51 / 14.67 N) | not recorded | probe `reset_transient.csv` |
| Live human joints, seeds 0–999, 200 random steps each, past a limit after a substep | tremor (246 seeds, clamped): 0, no clamp needed; `none` (228) and weakness (266): 0; `limits` (260): 64 seeds (elbow 61, wrist 3), up to 0.0495 rad in a substep (seed 214), up to 0.0323 rad at step ends, 16 seeds more than 0.02 rad at a step end (run 4 merged, every impairment clamped: 0 seeds) | upstream clamps the tremor human only; its excursions were not measured | probe `joint_limits_summary_run5.txt`, `joint_limits_run5.csv` |
| Unstable episodes, same runs; fastest joint | 0; 1.83 rad/s (any joint; run 4 at `a2b4ad9`: 2.26; run 2: 5.77) | n/a | `checks/forces_summary.txt` |
| Initial pose, seeds 0–999 | IK reached 875; moving links and tool ≥ 0.084 m from the person; whole robot ≥ 5 cm on 900, closer without contact on 47, touching on 53 (difference 8); mean reset 0.436 s (0.959 s on the 100 within 5 cm) | not run | `checks/resets_summary.txt`, `resets.csv` |
| Steps/s, one process, random actions incl. resets | 369.9 (run 4: 360.0; run 3: 382.0; run 2: 430.7, with shorter resets, 0.336 s mean). Runs 4 and 5 shared the machine with card #81's sessions (`checks/load.txt`); the cause of the gaps was not measured separately | n/a | `checks/speed.txt` |
| PPO 50k steps, 4 workers (`configs/ppo_scratchitch_jaco_mujoco.yaml`, as card #67) | 53,248 steps in 253.5 s (210.1 /s); eval 5 episodes mean −58.81, population std 7.84, 0/5 successes (run 4 at `a2b4ad9`: 259.2 s, 205.4 /s, −50.23; run 3: 253.7 s, 209.9 /s, −46.05; run 2: 238.4 s, 223.4 /s, −39.46); uncontrolled load (card #81's session on the same machine in runs 4 and 5); one seed says nothing about learning | n/a | `ppo/episode_summary.txt` |
| Tests against card #84's files (`test_upstream_reference.py`): 8 parity tests, 1 regression bound (arm response), 1 checksum test of the bundled copies | 10 passed | | `checks/pytest-all.txt` |

The force numbers are not a calibration: both simulators use their own contact models
(difference 1: MuJoCo's soft contacts against Bullet's constraints; both have pair friction
0.25 since card #81) and the random streams differ. They show that on upstream physics the
port's forces are of upstream's order (card #67's fork physics reached 4326 N).

**How forces are sampled.** The port's `total_force_on_human` (reward, `info`, the "step end"
rows) is read in the state after each control step's 5 substeps: the force the next substep
will apply. Card #84 read upstream's once per control step too, as `info['total_force_on_human']`
(`getContactPoints` after the step's last `stepSimulation`: the forces of that last substep;
card #84 `make_reference.py` `part_forces`), so the step-end rows compare one sample per control
step on both sides, though not exactly the same instant (the last substep's force upstream, the
next state's in the port). A contact force that falls within one control step does not show in
those samples (card #85 review, finding 2: run 2 reported only them). The "every substep"
rows read the forces that acted during each physics substep (`Simulator.on_substep`),
starting with the first substep of step 1. The reset state's force (what `reset()` computes
for the initial pose, before any action) is a third, separate sample: the first substep
starts from the reset state's positions, but MuJoCo recomputes its forces with the first
action's servo targets, so the two differ (seed 0 in run 5: 31.13 N in the reset state, 31.04 N
in the first substep, with the force bound's first random action; with a zero action the first
substep's force equals the reset state's, which a test checks; earlier, with friction 1.0:
35.72 and 35.61 N in run 3, before the joint clamp, and 38.46 and 38.36 N in run 4 at
`a2b4ad9`). Codex review 2, finding 2:
run 3 called the reset state's force "the force the first substep applies"; the rows above
now keep the reset state, the first substep and the later substeps apart. Card #84 recorded
upstream at control-step ends only, but card #81 recorded it in every physics substep on 100
seeds × 200 steps with its own random actions (`RandomState(s)`, not the port's
`action_space.sample` stream; hub `experiments/files/2026-12-10-card81-contact/upstream/up_forces.csv`).
There the largest force in any substep is 73.41 N, on seed 34 in the first substep of step 1
(column `peak_first_substep_step1`); substeps of steps 2–200 peak at 19.27 N. That is a
first-substep force, not upstream's reset state: Bullet computes it during the first
`stepSimulation`, with the first action's motor targets. Neither card #84's nor card #81's
recordings give upstream's force on the person in its reset state (card #81's summary labels
the first-substep row "the reset state"; Codex review 3, finding 2).

### Card #102: the coupled servos

The table above was measured with card #85's servo rule, which is now `servo_rule='independent'`.
Card #102 made the coupled rule the default (difference 2). Its rows on chatter, arm response,
forces, resets, gravity, steps/s, PPO and the tests are superseded by the table below; the
masses, the initial poses' IK and the human joint limits are unchanged. In this document
`card102/` means the hub's `experiments/files/2026-12-10-card102-coupled-servos/`: every check
there was run by its `run_all.sh` at fork `aacb554` (run 2; run 1 at `d092df2`, before the fast
path of `_servo_reference`, gave the same physics files except wall-time columns). The record is
`experiments/2026-12-10-card102-coupled-servos.md`.

| Check | Coupled (default) | Card #85's rule, same commit | Upstream | File |
| --- | --- | --- | --- | --- |
| Free-space arm response, card #84's sequences: zero / joint steps (70) / sine (24) | 0 / 0.0028 / 0.0020 rad | 0 / 0.0952 / 0.1415 rad | (the reference) | `card102/checks/response.txt`, `response_steps.csv` |
| Double velocity reversals, 30 seeds × 200 random steps: robot / human; fastest robot joint | 15 / 0; 1.35 rad/s (13 events, 12 with a contact) | 0 / 2; 1.83 rad/s | not recorded | `card102/checks/chatter.txt`, `chatter_events.csv` |
| Live arm under a 2 N push on the forearm, 1 s: strength 1 / strength 0.4 | 9.2e-5 rad, 0.020 mm / 0.139 rad, 54.6 mm | 0.076 rad, 51.5 mm / 0.070 rad, 51.7 mm | | `card102/checks/hold.txt` |
| Card #81 tool, 100 seeds × 200 steps (`RandomState(s)`), matched: substeps with force; steps with force in any / last substep | 4632; 1155 / 940 | 1671; 810 / 348 | 4766; 1019 / 971 | `card102/card81-*/forces_comparison.txt` |
| Same: last-substep peak, 90th percentile; step-end peak, 90th percentile and max | 9.16; 11.68, 33.10 N | 3.54; 3.37, 8.55 N | 8.17; 8.17, 19.27 N | same |
| Card #85 forces, 100 seeds × 200 steps (`action_space.sample`): step-end max, 90th percentile; seeds with contact; reset state; substeps of steps 2–200; seeds over 1000 N | 39.27 N (seed 94), 10.81 N; 31; 47.87 N (seed 0); 23.84 N; 0 | (run 5 above: 8.74, 4.20 N; 26; 31.13; 24.11 N; 0) | 19.27, 8.17 N; 26 | `card102/card85-coupled/forces_summary.txt`, `forces_vs_upstream.txt` |
| Resets 0–999: touching resets, their reset-state force max; IK reached | 53, 198.66 N (seed 831); 875 | (run 5: 53, 172.41 N; 875) | | `card102/card85-coupled/resets_summary.txt` |
| Gravity, 2 s zero action, `gravcomp` off: hand / end effector fall | 0.068 / 0.739 m (on: 0 / 0) | (run 5: 0.081 / 0.747 m) | | `card102/card85-coupled/gravity.txt` |
| Steps/s, one process, random actions incl. resets | 298.9 | 359.9 | | `card102/speed-*/speed.txt` |
| `Simulator.step` per control step; servo reference update per call | 1085 µs (median 1104); 44.8 µs | 463 µs (median 448); n/a | | `card102/checks/cost.txt` |
| PPO 50k steps, 4 workers | 53,248 steps in 284.6 s (187.1 /s); eval 5 episodes mean −53.23, population std 15.49, 0/5 successes; one seed, not a learning result | (run 5 above: 210.1 /s, −58.81) | | `card102/ppo/episode_summary.txt` |
| Tests (`tests/`) | 117 passed, 256.3 s; the arm-response test now holds the parity bound 0.005 rad | | | `card102/pytest-all.txt` |

The speed, cost and PPO rows were measured while other card runs used the same jetson
(`card102/load.txt`); the two rules' speeds and costs were measured back to back. Card #85's
figures quoted on card #102, 430.7 steps/s in one process and 223.4 with PPO, are its run 2
(shorter resets, before card #81's sessions shared the machine); its run 5 gave 369.9 and 210.1.
Against the independent rule at the same commit and load, the coupled servos cost 17 % of the
single-process speed (298.9 against 359.9 steps/s).

**After merging fork `main` (cards #68, #69, #116) into the card's branch** (commit `ce6b4d1`;
`card102/merged/`): the response, hold, chatter and card #85 force outputs are the same as the rows
above; the full suite is 224 passed; one process runs 302.9 (coupled) and 360.6 (independent)
steps/s on an otherwise idle jetson. The merged human env (card #69) now sets its servos through the
same rule, and its seated tremor arm swings 0.13 of the target swing against upstream's 0.128
(0.08 with card #85's servos): `docs/mujoco-human.md`.

### Reference files for the parity tests

`tests/mujoco/envs/test_upstream_reference.py` (marker `parity`) reads card #84's output folder
from `$ASSISTIVE_UPSTREAM_REFERENCE`, else `tests/mujoco/reference/upstream_fb799c3/` (a copy of
the five files below, with their provenance and SHA-256 in its `README.md`; refreshed on card
#85 run 3 from card #84 run 2, whose `arm_response.csv` holds the targets upstream actually
sends), and skips each test with a message naming a missing file. A test checks the copies
against the README's SHA-256. Columns it uses:

* `physics.json`: `time_step_s`, `frame_skip`, `world_gravity`,
  `per_body_gravity_calls_in_reset` (robot, human and tool set to 0 → `gravcomp` 1),
  `robot["motor_gains (positionGains)"]`, `robot["motor_forces (max force per joint)"]`.
* `bodies.csv` (seeds 0 and 1): `body`, `link_index`, `link_name`, `mass`,
  `mass_before_setup_joints` (the human's masses before upstream zeroes the static ones).
* `joints.csv` (seeds 0 and 1, `limit_scale` 1): `body`, `joint_index`, `joint_name`,
  `lower`, `upper`, `controlled`, `controller_gain`, `controller_force`.
* `resets.jsonl`: `seed`, `gender`, `impairment`, `limit_scale`, `strength`, `tremors_rad`
  (replayed as the port's human draws), `human_reactive_joint_angles`,
  `human_reactive_joint_lower`, `human_reactive_joint_upper`, `robot_base_pos`,
  `robot_base_orn` (x, y, z, w), `wheelchair_base_pos`.
* `arm_response.csv`: `sequence`, `step`, `action_0..6`, `q_0..6`, `total_force_on_human`,
  `tool_force` (comparison stops at upstream's first contact), and `target_0..6`: from the
  previous row's measured angles the port's `take_step` sends upstream's targets
  (`test_action_targets_match_reference`, 190 commands, largest difference 4.0e-6 rad, from
  the 6-digit joint limits; run 1's file, which added the increment once, fails it by
  0.200 rad; `checks/target_test_run1_vs_run2.txt`).

Tolerances: 1e-6 for values set rather than simulated, 1e-5 rad for joint limits (6
significant digits in the generated XML), 0.005 rad for the arm response. That last one is a
parity bound since card #102 (difference 2): the coupled servos differ from upstream by at most
0.0028 rad (joint steps) and 0.0020 rad (sine); card #85's independent servos (0.095 and
0.14 rad) were held to a 0.15 rad regression bound.

### Acceptance criteria of the tests

* **Physics settings** (`test_physics_and_model.py`, `test_upstream_physics.py`): step 0.02 s,
  5 substeps, gravity −9.81, `implicitfast`; `gravcomp` 1 on exactly the robot, tool and
  human bodies; compensated bodies drift less than 1e-4 m in 20 steps, uncompensated ones
  fall more than 0.05 m; a free body falls under world gravity.
* **Masses**: URDF masses, `m × fraction`, totals 78.4 / 62.5 kg, tool 0.3 kg.
* **Actuators** (coupled servo rule, card #102): robot rate 2.5 s⁻¹, force limit ±1 N m (the
  servo row's bound), no armature, actuators with zero gains that hold the targets; human
  servos as the impairment says (reactive 0.5 s⁻¹ and 1 N m × strength; tremor 2.5 s⁻¹, 1 N m,
  alternating targets). One physics step drives an unsaturated servo's joint velocity to
  `rate (q* − q)` within 0.1 % and holds the other joints
  (`test_servo_reaches_its_velocity_target_in_one_step`); a saturated servo's row force is
  exactly its limit and joint 1 then accelerates against its locked inertia `M_11` within 5 %
  (`test_saturated_servo_pushes_at_its_limit_against_held_joints`); the live arm under a 2 N
  push on the forearm for 1 s moves less than 1e-3 rad, and more than 0.02 rad with card #85's
  rule (`test_live_arm_holds_under_a_push`); 5 seeds × 100 random steps have at most 5 double
  velocity reversals (`test_servos_do_not_chatter`). Card #85's rule keeps its own test
  (`test_independent_rule_damping_follows_the_configuration`: `kv` follows the configuration).
* **Force bound**: 100 seeds × 200 random steps, total force on the person under 1000 N in
  each of three samples, reported apart (`test_force_bound_100_seeds_200_random_steps`, marked
  `slow` since card #140; `tests/README.md`). The
  reset state's force: 47.87 N (seed 0). Every physics substep, read through
  `Simulator.on_substep`, which includes the first substep of step 1: 47.66 N (seed 0). Every
  control-step end: 39.27 N (seed 94). Steps 2–200 alone peak at 23.84 N. These are card #102's
  numbers with the coupled servos (`card102/pytest-all.txt`, `card102/card85-coupled/forces_summary.txt`);
  card #85 run 5's rule gave 31.13, 31.04, 8.74 and 24.11 N (`checks/pytest-all.txt`).
* **Initial-pose IK** (card #67's criteria, with difference 8): every reset keeps the moving
  links and tool 5 cm from the person and off the wheelchair; resets with the whole robot
  within 5 cm are exactly the `limits` resets listed in the test (seeds 0, 16, 20, 27, 30 of
  0–39, all touching link 1) and have `limit_scale < 90/128`; the others have no contact
  force. The ranking itself is tested on made-up solutions, and seed 874 (run 2's
  0.4 mm contact) starts contact-free.
* **Joint limits under random actions**: robot: commanded targets within the limits
  exactly, measured angles within 0.02 rad (soft limits). Human (card #85 runs 4–5): the
  clamp and its limit margin are on for a tremor human only, and a following episode of
  another impairment on the same cached simulator has neither
  (`test_clamp_only_with_a_tremor_as_upstream`). The clamp holds exactly the 10 live joints at
  their ranges, sets a joint past a limit back to it with velocity 0 and leaves the others
  alone (`test_clamp_sets_joints_past_a_limit_back_with_zero_velocity`). Seed 152 (`limits`)
  has no clamp; under 200 random steps the robot pushes its elbow past the soft limit by more
  than 0.03 rad and less than 0.06 rad within a substep, and less than 0.04 rad at step ends
  (`test_limits_seed_has_soft_limits_alone_as_upstream`; measured 0.0586 and 0.0360 rad with the
  coupled servos, close to the 0.06 rad bound, and 0.0476 and 0.0314 rad with card #85's rule; the
  bounds are regression bounds, not parity). On tremor seeds 126 and 5, which have contact (38 and
  60 substeps with the coupled servos; 130 and 60 with card #85's rule, under which 126 had the most
  of the tremor seeds),
  each live joint is within its limits exactly after every substep and at every step end
  (`test_tremor_arm_stays_within_its_limits_under_contact`). Because no tremor seed reaches a
  limit (card #85 run 5, its rule; not rechecked with the coupled servos), the clamp under contact is tested on seed 152 with the clamp switched on by hand:
  every joint within its limits exactly, and clamps while the robot touches the person
  (`test_clamp_holds_the_arm_under_contact`). With `gravcomp` off on the arm and contacts
  switched off (a tremor human at `limit_scale` 1, and the clamp by hand at 0.6; 5 s), the hand
  sinks more than 0.1 m and never rises more than 1 cm above its start
  (`test_clamped_arm_under_gravity_sinks_and_never_rises`; with the limit margin set to 0 it
  fails, +0.63 and +0.59 m). With contacts on, from the port's own start poses, the hand never
  rises more than upstream's at the same pose plus 1 mm, for a `limits` human with and without the
  clamp and for a tremor human (`test_clamp_under_contact.py`, card #109; seeds 1 and 8, all 50
  under `-m slow`; limit margin 0 fails it, +536 mm).
* **`close()`** and **vec-env seeds**: as card #67.

## 6. Human model plan

* Card #67: capsule human from the reference's numbers, 41 joints in the asset, frozen in
  the task's pose at build time.
* Card #85 (now): masses `m × fraction` with inertia from the shapes; the ScratchItch human
  keeps its 10 right-arm joints live with upstream's reactive or tremor servos and
  `gravcomp`; the other bodies are welded, posed per reset by `SeatedPoser` with upstream's
  clipped seated pose for the drawn `limit_scale`. Two compiled models per task (male,
  female), cached per process and deep-copied per env, so a reset only switches models
  and rewrites the frozen bodies' poses.
* Card #69, full human model (`docs/mujoco-human.md`): any body size built in code
  (`envs/human_creation.py` `human_spec`); `Human.init`'s draws; the controllable human with position
  control (upstream's `take_step`) or torque control (not upstream), its action space; the
  impairments; the realistic arm-limit model (`arm_limits_model.py`, NumPy) after every
  substep; seated, lying (upstream's settle on the bed) and standing set-ups;
  `HumanTesting-v0`. Dressing's human (card #72, section 12) is the seated one with the left arm
  live.
* SMPL-X mesh humans (`*Mesh` envs) stay out of scope until the SMPL registration
  question is answered by the owner.

## 7. Not ported, and why

* The robots' second arm outside ArmManipulation (PR2 and Baxter use one arm in the other tasks,
  as upstream does; the other arm is frozen in upstream's pose), the Stretch's gripper and head.
* Dressing's whole gown, and upstream's cooperative `DressingHuman` envs (section 12). All six
  tasks are ported (sections 4, 9, 10, 11 and 12).
* ArmManipulation with the Stretch (section 11, difference 6).
* Cooperative `*Human` envs: Feeding's and Drinking's exist (section 10); ScratchItch's,
  BedBathing's and ArmManipulation's do not (upstream registers them); none has been trained
  (SB3 is single-agent).
* Rendering is ported (card #82, `docs/mujoco-rendering.md`); camera observations and depth
  images (the reference's `setup_camera`, `get_camera_image_depth`) are not.
* GPU backends (MJX, Warp): later, behind `core/sim.py`.

## 8. Follow-up cards this implies

Existing: #84 reference values from the original Assistive Gym, #85 ScratchItchJaco on the
original physics (this document; in review), #68 robots, #69 human, #70 Feeding/Drinking, #71
BedBathing/ArmManipulation, #72 Dressing, #73 PPO 3 × 1M MuJoCo vs PyBullet, #74
packaging/CI/legacy.
New, filed from card #67 into the inbox:

* Contact-force calibration MuJoCo vs PyBullet: compare force distributions under the
  same random-action protocol over full episodes, choose `solref`/`solimp` and friction
  (upstream's pairs have 0.25, the port's then had 1.0; difference 1), and decide whether the
  1000 N limit is the right test when contact happens. Done as card #81
  (`docs/mujoco-contact.md`): settings in `core/contact.py`; the 1000 N bound only catches
  blow-ups. Its finding for #102: card #85's servos gave way under contact (the person's arm
  moved 28–30 mm under a 2 N push, upstream's at most 0.3 mm; with card #102's servos 0.02–0.41 mm), and stiffer servos are what
  most raises the port's total time with force on the person, so #102 should cover the
  person's servos too.
* Rendering and a viewer for the MuJoCo envs (`rgb_array`, `env_viewer` equivalent).

New, filed from card #85 into the inbox:

* #102, exact emulation of Bullet's position motors in MuJoCo: solve the bounded joint-velocity
  problem of all servos together every step (difference 2), then rerun the arm-response
  parity test with a parity tolerance. Done (section 5, "Card #102"): the coupled servo rule,
  0.0028 / 0.0020 rad from upstream, test bound 0.005 rad.

New, filed from card #102 into the inbox:

* #120, the contact side of the coupled servos' reversals: do the port's contacts bounce where
  Bullet's hold still (speculative contact), and does a contact setting that acts before the
  bodies overlap remove it (difference 2, "Chatter").

New, filed from card #69 into the inbox (`docs/mujoco-human.md` section 6):

* #123, the bed settle's arm and head joints against upstream's (difference 7; the chest agreed
  within 17 mm, the arm and head joints differed by up to 2 rad). Handled in card #71 (section 11,
  difference 1).
* #124, force spikes after a controllable arm's realistic-limit reset (difference 8, over 100 paired
  seeds, port / upstream at step ends: 219 kN / 7.6 kN with card #85's servos; 4.6 / 7.6 kN with
  card #102's, where physics substeps still reach 430 kN), before any cooperative env.

## 9. The other five robots (card #68)

`ScratchItch{PR2,Baxter,Sawyer,Stretch,Panda}-v0` beside `ScratchItchJaco-v0`. Every robot
is upstream `fb799c3`'s `agents/<robot>.py` in ScratchItch: the same URDF, arm, gripper
opening, tool offsets, base offsets, gains, forces and action multipliers (copied into
`envs/agents/<robot>.py`, one docstring per robot naming the PyBullet joint and link indices).
`envs/agents/robot.py` `Robot` holds what they share; the Jaco keeps card #67's
scene code in `envs/agents/jaco.py`.

**Same as upstream.**

* **Arm and joints.** PR2 and Baxter drive the left arm (upstream ScratchItch's
  `Robot.left` choice; the right arm is frozen in upstream's pose), Sawyer `right_j0`–`j6`,
  Panda joints 1–7. The PR2's and the Baxter's right arm is there too (card #68 review,
  finding 1): `PR2(arm='right')` and `Baxter(arm='right')` swap in upstream's right-arm joints,
  gripper joints, gripper collision links, tool link and end-effector link (`Robot.right_arm`;
  sites `right_tool_mount` and `right_end_effector` from `envs/assets/build.py` `ROBOT_RIGHT_ARMS`),
  and the left arm is then welded at upstream's reset pose. A scene with it is a subclass with
  `robot_kwargs = {'arm': 'right'}`. No right-arm env is registered, because upstream's ScratchItch
  attaches its tool to the left arm (`scratch_itch.py:112`, `right=False`); in the port's right-arm
  scene the tool is on the right gripper. Every joint no servo drives is welded at upstream's value
  (`Robot.frozen_pose`: the robot's reset pose, the task's gripper opening, else 0,
  clipped to the limits), as `freeze_joints` does for the Jaco's fingers. Joint limits come
  from the URDF; continuous joints (PR2 forearm and wrist roll, Stretch wheels) have no
  limit and no control range (upstream: ±1e10).
* **Servos.** One servo per driven joint emulating Bullet's motor (`rate = gain/0.02 s`), upstream's
  gains and force limits: card #102's coupled rows by default (difference 2); card #85's position
  actuators (`kp = rate kv`, `kv = I_j/dt`) with `servo_rule='independent'`.
* **Gravity.** Upstream zeroes the per-body gravity of every robot that is not mobile:
  `gravcomp = 1` on PR2, Baxter, Sawyer and Panda bodies (and every tool). The Stretch keeps
  gravity. Under `servo_rule='independent'` its servos get a gravity feed-forward at reset
  (`biasprm[0]` = the gravity torque of the reset pose), because Bullet's motor holds a joint
  against gravity with no position error and a MuJoCo position servo would sag until the error
  pays for the weight. The default coupled servos are velocity constraints, like Bullet's motor,
  and get none.
* **The Stretch.** Free base on two wheels. Upstream's mass overrides (`agents/stretch.py`
  lines 72–80: base and wheels 10 kg, every other link with mass 0.1 kg; 32.5 kg in all in the
  port's model, hub `…card68-checks/stretch_mass.txt`), with inertia scaled by the same ratio.
  Five actions (right wheel, left wheel, lift, arm extension, wrist yaw) drive eight servos:
  the arm's target goes to the four telescoping joints (`action_duplication` [1, 1, 1, 4,
  1]), so the action space has 5 values and the observation the 3 non-wheel joints (26 in
  all). Base friction 0 (it slides on its caster), wheels 0.5 × the floor's friction draw
  (Bullet multiplies the pair's frictions, MuJoCo takes the larger: the base and wheel geoms
  get `priority = 1` and these values).
* **Placement.** Panda: wheelchair-mounted like the Jaco (base at the wheelchair + offset, yaw
  −π/2, initial arm pose by IK). PR2, Baxter, Sawyer: upstream's TOC base search
  (`Robot.position_robot_toc`, the same name in the port): 50 base poses at
  (−0.85, −0.4, 0) + offset + (U(−0.5, 0), U(−0.5, 0.5), 0), yaw U(−30°, 30°); per pose one IK
  of 100 iterations per goal (end-effector pose, then the person's shoulder, elbow, wrist;
  threshold 0.03); a pose counts if the end-effector goal is reached; the best has most goals,
  then the largest summed JLWKI. Stretch: base at offset ± 0.1 m in x and y, yaw π/2 ± 30°,
  lift 0.75 ± 0.1 m, and no IK, as upstream: its reset reports `ik_success = None` (card #68
  review, finding 2; run 1 reported `True`). Its reach is a separate check,
  `AssistiveMujocoEnv.mobile_reach`, below. The wheelchair's arm-mount post and bar exist only for mounted robots.
* **Self-collision.** Sawyer and Panda collide with themselves (`URDF_USE_SELF_COLLISION`;
  parent-child pairs skipped in both simulators; Sawyer's upstream filter as excludes); PR2,
  Baxter and Stretch do not (robot geoms `contype 2`, `conaffinity 1`).
* **Observation frame.** Upstream's `convert_to_realworld` uses the base pose PyBullet
  reports, the base link's centre-of-mass frame; the port reads the `base_frame` site there.

**Different, and why.**

* **Initial-pose rules (the fork's).** As for the Jaco: up to 20 placements until the robot and
  tool keep 5 cm from the person and touch nothing of the wheelchair, else `InitialPoseError`
  (upstream: 3, then keeps the last). The TOC search stops after 100 base poses when none
  counts (upstream loops on). New on this card: a TOC start pose where the robot penetrates
  itself does not count, and the initial-pose test rejects one. Without the rule the Sawyer
  started with its wrist in its pedestal on 10 of 20 seeds (up to 15.9 cm); MuJoCo pushed the
  arm out at up to 5.3 rad/s in five zero-action steps, and seed 2 went unstable
  (`self_penetration.txt`). Upstream starts in self-contact about as often (9 of its 20 seeds
  after one step, up to 6.5 cm; `tools/upstream_sawyer_self_contact.py`), but Bullet moves the
  arm out at most at 0.72 rad/s. With the rule
  every Sawyer reset of seeds 0–19 needs one search (about 1 s); the Panda never started in
  self-contact.
* **The Stretch's frictionless base contact uses `condim = 1`.** Friction 0 in the scene's
  pyramidal cone (four identical pyramid edges) let the solver feed energy into the free
  wheels and the base yaw: in 200 zero-action steps the robot tipped over on all 6 seeds
  tried (60–168°), drifting up to 11.6 m, and one seed went unstable. With `condim = 1` the
  base moves under 7 mm, tilts under 0.3° and the lift holds (`stretch_contact.txt`).
* **Visuals and meshes.** No visual geoms (rendering shows the collision hulls); flat
  marker meshes dropped (section 3).
* **Inertia.** Bullet computes every robot's inertia but the PR2's from the collision shapes
  (bounding boxes); the port keeps the URDF tensors and replaces only invalid or placeholder
  ones with the hulls' solid inertia. The arm responses therefore differ from upstream's.
  They were not compared for these robots (card #84 recorded the Jaco only); by the owner's
  2026-12-10 decision such a difference gets a card only if it would change #73's result.
* **IK solver.** The port's damped least squares (`core/ik.py`) instead of PyBullet's
  `calculateInverseKinematics`, with upstream's thresholds and iteration counts.

**Checks** (hub `experiments/2026-12-10-card68-five-robots.md`, `tools/robot_checks.py`,
`tests/mujoco/agents/test_robots.py`):

* FK in the ScratchItch scene, 20 random settings of the driven joints, every link, the base
  frame and the tool pose vs PyBullet: worst 5.1e-6 m and 2.7e-6 rad (PR2, Stretch).
* FK of the PR2's and the Baxter's right arm, the tool on it: worst 5.1e-6 m and 1.9e-6 rad.
* Joint limits of 57 driven joints (the Jaco and the right arms included): same limited flag as
  PyBullet, values within 4.7e-6 rad (6-digit rounding).
* Resets, seeds 0–19: TOC robots reach the end-effector goal and all 4 goals on every seed
  (end effector within 0.03 m of its target), mean reset 1.0–1.4 s; Panda IK reaches every
  target; Stretch 0.02 s, no IK. The right arm, same scene: PR2 all 4 goals on 20 of 20 seeds,
  Baxter on 18 (3 goals on 2), the end-effector goal on all.
* Stretch reach (`mobile_reach`: position only, within 0.03 m), seeds 0–19: with the base where
  reset put it, the start goal 20 of 20, the person's shoulder 11, elbow 16, wrist 6; with the
  base's planar pose free, all four goals 20 of 20. Kinematics only: neither the base's path nor
  the end pose is collision-checked.
* 200 random-action steps, seeds 0–4, all six robots and the two right arms: no instability, no
  non-finite value, joints at most 0.0067 rad past a limit (Sawyer; soft limits), fixed bases
  unmoved, the Stretch's base within 2.2 mm of its height. Force on the person (1000 N bound):
  the five robots' largest is 6.8 N read at control-step ends (what the reward sees) and 10.9 N
  after any physics substep (both Panda); the Jaco's are 2.8 N and 31.0 N. Single-process speed
  645–853 steps/s on the jetson (run 1; later runs read the force every substep, which slows them).
* `tests/mujoco/agents/test_robots.py` (50 tests): physics settings,
  gravcomp, spaces, seeding, joint limits, reward terms, two 200-step episodes per robot
  (finite, under 1000 N at step ends and substeps, fixed base unmoved, Stretch upright),
  placement ranges, the Stretch's action mapping, hold and reach, the right arm of the PR2 and
  Baxter, the Sawyer's reset without self-penetration, FK parity (`parity`).

**Servo rule.** Card #68's numbers above were measured with card #85's servo rule (now
`servo_rule='independent'`), with the Stretch's gravity feedforward. Card #102 merged after it: every
robot now gets the coupled servos (difference 2) through `set_servo_gains`, and the Stretch's
feedforward applies under the independent rule only, since a coupled servo supplies the holding
force itself up to its limit, as Bullet's motor does.

Card #102 reran the resets, rollouts and Stretch-contact checks with the coupled servos
(`tools/robot_checks.py`): no instability or non-finite value on the six robots or the two right
arms; peak force on the person (step ends / substeps) Jaco 17.9 / 47.7 N, Panda 10.3 / 17.2 N, 0
for the others; joints at most 0.0089 rad past a limit (Panda); the Stretch's base within 3.7 mm of
its height; under zero actions with `condim 1` its base moves at most 0.2 mm and its lift sags
0.4 mm. The new robots still have no upstream arm-response reference.

## 10. Feeding and Drinking (card #70)

`Feeding<Robot>-v0` and `Drinking<Robot>-v0` for Jaco, PR2, Baxter, Sawyer, Stretch and Panda, and
the cooperative `...<Robot>Human-v0` of each (24 ids). The specification is upstream `fb799c3`'s
`envs/feeding.py` and `envs/drinking.py`.

**Same as upstream.** Tools (the spoon and the cup, from upstream's meshes: mass 1 kg, Bullet's
inertia, convex parts with Bullet's 1 mm margin), table and bowl, 8 food or 64 water spheres of
radius 5 mm and 1 g under gravity, the person's head (head x, y, z drawn at +-30 degrees, neck 0,
tremor +-20 degrees, neck and head controllable in the `Human` envs), the start-pose search with the mouth as a
goal, observation, reward terms and weights, particle counting (within 3 cm of the mouth: rewarded
and removed; more than 10 cm from the tool: penalised once; touching the person: penalised once;
water inside the cup is neither), success at 75 % of the particles, 200 steps, the settle at reset
(0.5 s food, 1 s water).

**Differences, with the reason.**

1. **Feeding's physics step is 0.01 s, upstream's 0.02 s, and 0.0025 s in the settle at reset.**
   At 0.02 s a piece of food left the spoon during reset on most seeds. At 0.01 s it still did with
   the PR2 and the Stretch (one piece, 8 of 10 seeds for the PR2 and 8 of 80 pieces for the
   Stretch), where upstream keeps all 8: MuJoCo's soft contacts let the landing stack spread. So the
   0.5 s settle alone runs at 0.0025 s with the food's `solref` at 2 such steps
   (`Simulator.finer_physics`, `Particles.stiffness`); no piece was lost over 10 seeds with any of
   the six robots. The motors' rate and force and the 0.1 s control step are upstream's.
2. **Drinking's `numSubSteps=4` is emulated, not only reproduced as a smaller step.** Probes on
   upstream's engine (hub `experiments/files/2026-12-10-card70-upstream-ref/bullet_probes.json`):
   with four sub-steps a position motor acts with four times the rate and may use four times its
   force limit, and `getContactPoints` reports a quarter of the true force. The port's servos get
   both factors, and observation, reward and `info['total_force_on_human']` use the quarter
   reading (`REPORTED_FORCE_SCALE`), so they stay comparable with upstream's.
   `info['total_force_on_human_newtons']` is the true force.
3. **A drop of water does not turn** (three translation joints; upstream's spheres are free
   bodies). Friction stays upstream's 0.25, so a drop slides where upstream's can also roll.
   Frictionless water is faster still and was rejected: it leaves a fast-moving cup far more
   readily (checks below). Card #70's first review asked for free bodies, so the cost and the
   alternatives were measured (review 1, Jaco, hub `experiments/files/2026-12-12-card70-review1/`):
   - *Why it is slow.* 64 turning drops give 391 degrees of freedom against 199 (contacts 210
     against 202): the constraint stage of MuJoCo's Newton solver takes 13.0 ms per physics step
     against 2.4 ms, 3.1 against 13.6 env steps/s. A sparse or dense Jacobian (dense: 0.37 steps/s),
     islands, a tighter tolerance and damping on the spin change nothing.
   - *A setting that fixes the speed.* The projected Gauss-Seidel solver
     (`DrinkingEnv.SOLVER = 'pgs'`, `SOLVER_ITERATIONS = 20`) gives turning drops 11.1 steps/s
     with the Jaco, 10.6-11.3 with the other arms and 24.8 with the Stretch, against 12.5 for
     upstream's Jaco in the same session (50 iterations: 6.4-7.8 with the arms, 14.7 with the
     Stretch; Newton: 3.0 with the Jaco, 6.6 with the Stretch). With 20 iterations the five arms
     keep all 64 drops in all 25 paired episodes. CG with 20 iterations is not usable: 1 of 64
     drops left after 60 random actions (Jaco).
   - *Why they still do not replace the translation-only drops.* The rule set before measuring
     was: free bodies replace them if Drinking runs at at least half of upstream's steps/s and
     loses no more water in the paired runs. With the Stretch it does: after 200 random actions
     from upstream's reset states (mean of 5 seeds, of 64 left) upstream 47.8, translation-only
     drops 42.2 (Newton) and 36.4 (PGS 20), turning drops 20.8 (Newton) and 17.4, 24.4, 18.8,
     18.6 (PGS 10, 20, 30, 50). The loss comes with the turning, not with the solver (Newton, which
     solves the contacts exactly, loses as much). Its cause is not established; the Stretch's base
     already rocks more than upstream's (item 10). The criterion is therefore open for the owner:
     `PARTICLES_ROTATE = True` with `SOLVER = 'pgs'`, `SOLVER_ITERATIONS = 20` on a Drinking env
     class gives free-body water at the speed above (tested, `test_turning_water_option_builds_and_runs`),
     at the price of that Stretch difference.
4. **Particle contacts** have priority 1, `solref` (2 time steps, 1), card #81's `solimp` and
   friction 0.25 against everything. Upstream multiplies the two bodies' values, which gives 0.25
   against spoon, cup, person and bowl, but 0.5 against the table and 0.5 times the drawn floor
   friction on the floor, where a piece is already spilled.
5. **An eaten particle** goes 1–2 km away, as upstream's, and also loses collisions and weight:
   MuJoCo's floor plane is infinite and would catch it.
6. **PyBullet's default velocity damping** on bodies is not emulated; its effect was not measured.
7. **Cooperative interface.** `action_space` is one Box (the robot's actions, then the head's
   four) and `step` also takes upstream's `{'robot', 'human'}` dict; the observation is a `Dict`
   with the same two keys; the reward, which upstream gives to both, is one float.
8. **Spills** are tested by centre distance first, then `mj_geomDistance`: the same 10 cm rule.
9. **Elliptic friction cone** in these two tasks (ScratchItch keeps the pyramidal one). With the
   pyramidal cone a sliding contact also pushes along its normal: the cup's convex parts squeezed
   the person's forearm from above and below (true force peak 4903 N with the Stretch, 367 N with
   the elliptic cone), and more food and water were lost. The price is Feeding's speed (177 to
   143 steps/s).
10. **The Stretch loses food and water faster than upstream's** (table below). Under random
    actions its base tilts up to 2.2 degrees, upstream's 0.39 (Drinking, seed 0); a stiffer floor
    contact halves the mean tilt but keeps no more water. The cause is not established. With
    turning water it loses more still (item 3).
11. **The person's servos during the reset (live-head envs).** As upstream (`setup_joints(
    reactive_force=None)` disables the person's motors, `take_step` drives the head from the first
    control step): no servo acts on the head while the particles settle, and the task's gain and
    force are on, with the state's constraints solved again, when `reset` returns
    (`MouthTaskEnv.release_person` / `engage_person`). The earlier order, servos on during the
    settle, moved the head by at most 8.4e-11 rad from upstream's angles in the Jaco's 10 resets,
    and no observation differed (hub `-review1/head/`): a difference of order, not a measured effect.

### Checks

Review 1 of card #70 (Codex, 2026-12-11) asked for four things; the numbers below are from its
rework. Fork `2fbce5c` to `67489d8` (code the same; the later commits change comments, the doc and
tests), MuJoCo 3.17.0, jetson CPU with another training job beside (load 4.2-5.4 in the same-session
speed runs, 7 in the paired runs). Hub, `projects/hri-assistive-sim/experiments/files/`:
`2026-12-10-card70-port-checks/`, `2026-12-10-card70-probes/` and `2026-12-12-card70-review1/`.

- **Reset.** With the port's own reset, the spoon holds all 8 pieces on seeds 0-9 with every robot
  (`-probes/settle.txt`).
- **Counts.** Particles placed at the mouth, spilled, on the face, and untouched give the same
  reward, hits, successes and removals as upstream's own reward code.
- **Reset states.** At upstream's reset states the mouth target agrees within 9e-8 m. Jaco, PR2,
  Baxter, Sawyer and Panda: tool within 0.05 mm, observation within 1.3e-4. Stretch: tool within
  0.6 mm (Feeding) and 2.5 mm (Drinking). The cooperative Jaco env, from the port's own reset with
  upstream's draws: head angles within 7e-15 rad of upstream's after its reset, observations
  within 1.3e-4 (`-review1/head/`).
- **Random actions from upstream's reset states, matched in poses, particle places and motion.**
  The reference run now records what upstream's reset leaves moving
  (`-review1/upstream-state/`, bundled gzipped in `tests/mujoco/reference/upstream_fb799c3/card70/`):
  the floor's friction (drawn at every reset), each particle's velocity and spin, the robot's joint
  velocities and a free base's velocity. The port replays all of it (`tools/particle_checks.py
  --state`). The person's joint velocities are 0 in every upstream reset and the tool moves with
  the robot, so nothing recorded is left out; what stays unmatched is the engines' internal solver
  state (warm starts, contact manifolds). Particles still in play after 200 actions (port /
  upstream, mean of seeds 0-4), the largest step-end force reading, and the port's env steps per
  second from the first run (`b4fa71b`, load about 5):

| Robot | Food, of 8 | Water, of 64 | Largest step-end force, N: Feeding ; Drinking | Feeding steps/s | Drinking steps/s |
| --- | --- | --- | --- | --- | --- |
| Jaco | 4.4 / 4.6 | 64 / 64 | 0 / 0 ; 0 / 0 | 154 | 12.9 |
| PR2 | 4.4 / 4.0 | 64 / 64 | 0 / 0 ; 0 / 0 | 112 | 12.2 |
| Baxter | 3.6 / 3.4 | 64 / 64 | 0 / 0 ; 0 / 0 | 105 | 11.8 |
| Sawyer | 4.0 / 3.8 | 64 / 64 | 5.4 / 3.4 ; 15.1 / 4.6 | 166 | 13.3 |
| Stretch | 0.0 / 0.6 | 42.2 / 47.8 | 83.9 / 52.3 ; 129 / 14.5 | 222 | 14.6 |
| Panda | 2.0 / 3.2 | 64 / 64 | 19.1 / 31.2 ; 0 / 0 | 126 | 12.9 |

  Port / upstream; Drinking's reading is a quarter of the true force, as upstream's. Before the
  state was replayed (poses and particle places only) the Stretch kept 36.8 of 64 water, read
  147 N in Feeding and 31.3 N in Drinking, and the Sawyer read 17.1 N in Feeding. The replay moved
  those four numbers (42.2, 84, 129 and 5.4); no food count changed by more than 0.4 and the
  arms' water stays 64. The Stretch's trajectory is sensitive to its start state, which is why
  the replay matters. Upstream's Jaco in the same session as the port's speed runs of item 3:
  12.5 steps/s in Drinking, 80.1 in Feeding. No run, in either simulator, scored a success.
- **Water that turns** (item 3): speeds with 64 free-body drops in one session (upstream 12.5):
  Newton 3.0 (Jaco) and 6.6 (Stretch); projected Gauss-Seidel with 20 iterations 10.6-11.3 (arms)
  and 24.8 (Stretch). Frictionless water, measured before the elliptic cone, left the Stretch 2.0
  of 64.
- **Force on the person.** Two readings, over two sets of runs.
  - *Step-end reading, as upstream reads it* (the observation's and the reward's number; Drinking's
    is a quarter of the true force): at most 129 N in every run (Feeding 118 N in the port's own
    resets, 84 N from upstream's states), far under the card #44 bound of 1000 N; upstream's
    largest in the same runs 52 N (Feeding Stretch) and 14.5 N (Drinking Stretch).
  - *True force after any physics substep*, robot and tool on the person, unscaled (hook on every
    substep, `substep_force_probe`): the port's own resets, 6 robots x 2 tasks x passive and
    cooperative ids x seeds 0-4 x 200 random actions = 120 episodes (`-review1/force/force.csv`):
    at most 252 N in Feeding and 513 N in Drinking, all of it with the Stretch (the arms: at most
    23 N), nothing non-finite, 0 of 120 over 1000 N. Upstream's reset states replayed, 60
    episodes (Feeding 30, Drinking 30 with the port's water; `-review1/variants/`): **one episode,
    Stretch Drinking seed 4, has a substep of 1329 N** (its step-end reading was 129 N); the
    next largest are 514 N and 195 N (Stretch Drinking seeds 2 and 0), 121 N (Stretch Feeding)
    and 57 N (Sawyer Drinking). So the bound holds at step ends everywhere and after every
    substep in 179 of 180 episodes; it is not met after every substep in that one. Not covered:
    zero actions, other seeds, human draws other than each seed's own.
- **Tests** (`tests/mujoco/envs/test_mouth_tasks.py` and the rest): 484 passed, 63 deselected in 495 s (8 min 15 s) in a fresh clone of `9b1dd98` on the jetson with card #73 training
  beside (card #109's `arm_fall.json` copied in, card #167); `-m slow`: 63 passed in 718 s. Later commits change this
  paragraph only.

## 11. BedBathing and ArmManipulation (card #71)

`BedBathing<Robot>-v0` for Jaco, PR2, Baxter, Sawyer, Stretch and Panda, and
`ArmManipulation<Robot>-v0` for all of them but the Stretch (11 ids). The specification is upstream
`fb799c3`'s `envs/bed_bathing.py` and `envs/arm_manipulation.py`. The code is in `envs/bed_task.py`
(what the two share), `envs/bed_bathing.py` and `envs/arm_manipulation.py`.

**Same as upstream.** Physics step 0.02 s, 5 per control step. The person is let go above the bed
with every joint at uniform(-0.1, 0.1) rad and settles for 2 s at gravity -1, on a model of its
own, then is welded at the settled pose (but for the arm the task keeps live). No wheelchair: the
Jaco and the Panda are placed by the same base search as the other arms and get a nightstand beside
their base; the Stretch draws a base pose. Observation, reward terms and weights, success rules,
200 steps.

* **BedBathing:** the wiper (three boxes, 0.3 kg, with upstream's cloth link as the contact surface)
  in the left arm; wiping points about 3 cm apart on the right upper arm and forearm (male 81 + 48,
  female 56 + 35); a contact of the cloth with the person, the chest excepted, wipes every remaining
  point within 2.5 cm, each once (in a step: a contact of any of its five physics substeps, difference 2);
  5 reward per point; success at 30 % of the points.
* **ArmManipulation:** both arms of the PR2 and the Baxter, one scooper in each, motor force 20 N m;
  after the first settle the bed's friction drops from 5 to 0.3, the right arm is set to shoulder x
  60, shoulder y -60, elbow 0 degrees and falls for 2 s at gravity -1 with weak motors (gain 0.05,
  0.01 N m x strength) that stay on in the episode; the person has the world's -9.81 in the episode;
  the pressure penalty of `human_preferences` (force over the number of tool-person pairs within
  1 cm).

Not ported for these two tasks: upstream's cooperative `...Human` envs.

**Differences, with the reason.**

1. **The settle's contacts and the bed's friction (card #123).** Upstream's settle starts with
   parts of the body inside each other. Bullet moves them apart by position; MuJoCo's contacts push
   them apart with a velocity that threw the arms off. So in the settle alone the person's own
   contacts are soft (`SETTLE_SELF_SOLREF`, 0.1 s, critically damped; chosen on seeds 0-9, checked
   on seeds 100-131). Upstream's `set_friction` sets the bed's sliding, spinning and rolling
   friction alike. The port always sets the sliding and spinning parts (`condim` 4): with sliding
   alone the person slid about while settling, and in ArmManipulation the arm slid off in the
   episode, by up to 23 cm in a second, where upstream's moves 7 mm at most. It adds the rolling
   part (`condim` 6) in the two settles only: in an episode it held a trembling arm to a tenth of
   upstream's swing. A settled pose still differs from upstream's (numbers below).
2. **Wiping takes one contact per pair, the deepest.** PyBullet reports one new contact point per
   pair of shapes per step. MuJoCo gives two for the cloth lying along a capsule, and counting both
   wiped more points than upstream does from the same placement (numbers below). PyBullet also
   keeps earlier points of a pair while it stays in contact, so a wiper that moves along the arm
   or rests just above it need not wipe the same points in both. The pressure term of
   ArmManipulation counts tool-person pairs within 1 cm, one per pair, in both (numbers below).
   **Inside `step()` the wiper's contacts of all five substeps count** (card #71, review round 1).
   MuJoCo's contact list after a control step (`Simulator.forward`) is the end state's. A wiper that a
   placement puts 12 mm into the arm (the case traced: Jaco seed 21, 16 placements; the 3 and 6 mm
   placements were not traced one by one) leaves it within the step, in the port faster than in
   upstream, where a contact is still listed after the fifth substep: the deepest contact after
   substeps 1-5 is -12.0, -11.0, -9.9, -8.9, -8.0 mm in upstream (the cloth moves 5.2 mm in the step,
   a contact listed after every substep) and -12.0, -8.3, -5.6, -3.7, -2.1 mm in the port (the cloth
   moves 10.3 mm; over the 16 placements 7.6-39 mm, and in 3 of them the contact is gone by the
   fourth substep; hub `probes/upstream_substeps_Jaco_s21_12mm.txt`, `port_substeps_Jaco_s21_12mm.txt`).
   Whether PyBullet's contact manifold, which carries points from one substep to the next, also
   matters was not tested.
   Read at the step's end, as the first version did, the port found no cloth contact in 516 of the
   846 steps of the 18 design episodes, so it wiped nothing in them where upstream wiped in 300,
   wiped 345 of the 786 points upstream wiped in all (0.44) and reached the success count in none
   (upstream 17; `sequence-design/end_of_step_contacts_before.txt`, `episode_table_before.txt`). Now
   `BedBathingEnv.collect_substep_wiping`, a substep hook, keeps the deepest contact of the cloth
   with each part of the person after every substep, and the step wipes the points within 2.5 cm of
   any of them: 911 against 786 (1.16; 0.96-1.32 per episode), success in all 18 episodes (upstream
   17); on 18 held-out episodes recorded afterwards (seeds 40-43 and 40-41, other bodies and
   impairments), with nothing changed, 659 against 590 (1.12; 0.96-1.32), the success flag equal
   in all 18 (15 reach it, 3 do not in either; `sequence-heldout/episode_table_after.txt`). Why the
   port wipes 1.12-1.16 of upstream's points and not 1.00 was not traced. A call of `get_total_force`
   outside `step` (a scripted placement) still reads the present contacts, which the 55-point
   parity above does. Tried and dropped (hub `probes/`): reading MuJoCo's inactive contacts out
   to a `margin` of 5 and 20 mm (0.19-0.55 of upstream's), the contacts of the last substep only
   (0.23-0.64), and a softer cloth-person contact (`solref` 0.1 and 0.2 s with a higher priority;
   the cloth ends the step just as far out). **Not changed: the forces.** They are read at the step's
   end as before, where the wiper has left the arm: the port reads a tool force on the person in
   116 of the 846 steps, upstream in 391, so the preference term of the reward feels a pressing
   wiper less than upstream's does. Why the port's cloth leaves the arm about twice as far in the step (10.3 mm
   against 5.2 mm in the first placements; which body moves was not measured) was not traced: the
   first substep moves the cloth 3.7 mm with the cloth's contact at 0.04 or at 0.2 s;
   every geom at 0.2 s slows it to -12.0 ... -10.7 mm after five substeps, slower than upstream's -8.0,
   but that changes every contact in the scene, which card #81 chose (`probes/all_soft_*.txt`).
3. **A robot with one arm keeps upstream's 14 actions and 45 observations** in ArmManipulation.
   Upstream lists its joints twice: only actions 7-13 move the arm, actions 0-6 only cost reward,
   the one scooper counts as both, and the reward has the elbow term twice and no wrist term. It is
   odd, and it is the task's definition.
4. **The start-pose test.** Upstream takes the first of at most 3 placements in which robot and
   tool touch neither the person nor the bed, and keeps the third if all do. The port keeps the
   fork's way, as in the other tasks: up to 20 placements, then `InitialPoseError`. BedBathing
   also keeps its 5 cm from the person; ArmManipulation asks only for no contact, as upstream
   does, because its tools start close to the person. Two of upstream's 32 recorded BedBathing
   start poses touch the bed in the port (PR2 1 of 10, Baxter 1 of 3; why was not looked at), so
   the port would draw again. A Sawyer start pose with the arm inside itself is refused (section 9), and for the
   Jaco and the Panda too, which upstream also loads with self-collision: without this a start
   pose of the Jaco penetrated itself by centimetres and MuJoCo threw the wrist (seen on one
   seed while the card was worked).
5. **Overlaps at the start, and the force reading at reset.** The base search's poses can start with
   the PR2's scooper inside its own shoulder link or a Jaco link inside the nightstand, as in
   upstream. MuJoCo reports that contact's force (220 N in the PR2's ArmManipulation reset states of
   seeds 0-2, 376 N in a Baxter's); PyBullet's `getContactPoints` at that moment still holds the
   step before the tool was placed, so upstream's first observation reads 0 N and no wiped point.
   The port does the same: `reset()` builds the first observation inside
   `BedTaskEnv.no_contact_readings()` (forces 0, nothing wiped), and the next observation reads the
   contact. Card #71's first version returned the 220 N and no test compared forces (Codex review,
   round 1); `test_reset_matches_upstream` now compares the whole observation, forces included, and
   `test_first_observation_reads_no_contact_but_the_next_does` pins the second.
6. **No Stretch in ArmManipulation.** Upstream registers `ArmManipulationStretch-v1`, but its
   `wheel_both` joints are 8 for 5 actions and the env raises at its first step. The port's class
   raises a `ValueError` that says so. Making up an action space would change the task.
7. **Tools are welded to the hand.** Upstream holds them with a constraint of at most 500 N, which
   lets a tool trail its gripper: in upstream's recorded steps the tool's pose differs from the
   rigid one by under 1 mm in the median and 12 mm at most (`check_card71_parity.py tools`).
8. **The nightstand waits at (-5, -5) m while the arm falls**, and goes beside the robot after the
   base search. Upstream creates it only then.
9. **The falling arm ends a few centimetres from upstream's** (numbers below).
10. **A soft contact between the nightstand and the arm** (time constant 0.1 s, critically
    damped). In ArmManipulation upstream's Jaco starts 12-13 cm inside the nightstand
    (`parity.txt`, motion). Bullet eases the arm out; with the port's default contact the second
    joint is 0.24-0.26 rad from upstream's after one control step, with the soft one 0.07 rad at
    most over ten.

### Checks

Jetson CPU with another training job beside, MuJoCo 3.17.0. The commit of each output is in the
hub's record, `experiments/2026-12-11-card71-bed-tasks.md`. Files in the hub,
`projects/hri-assistive-sim/experiments/files/2026-12-11-card71-checks/`.

- **Reset states** (`parity.txt`; upstream's states replayed, seeds 0-2). Tool, wiping points,
  person's links and nightstand within 5e-6 m, joints within 1.1e-7 rad, for every env; the
  Stretch's tool within 0.12 mm. The observation's forces agreed (0 N) but for the PR2's in
  ArmManipulation (220 N) when the card was first done; since review round 1 the first observation
  reads no contact, as upstream's, and `test_reset_matches_upstream` compares forces too (item 5 above).
- **Steps.** The port's reward formula applied to upstream's recorded states gives upstream's
  rewards (`test_reward_terms_match_upstream_steps`).
- **Robot motion** (`parity.txt`; upstream's 10 recorded random actions from its reset state,
  seeds 0-2, Jaco and PR2): the largest joint difference is 0.069 rad in ArmManipulation, where
  upstream's joints move up to 0.45 rad, and 0.017 rad in BedBathing.
- **Wiping, placed anew** (upstream's 32 scripted placements): upstream wipes 55 points, the
  port 55 (every contact instead of the deepest per pair: 67).
- **Wiping, moving or hovering** (`parity.txt`). Moved along the arm in 1 cm moves the port
  wipes 15 and 18 points to upstream's 17 and 19 (2 seeds). Placed afresh above wiping points,
  both wipe the same within 2 of 61 when 1-3 mm into the surface; at 0 mm upstream wipes 49 and
  the port 27; 1-5 mm above it upstream 3 and the port 7-8; at 20 mm neither wipes any.
- **The pressure term's count** (`parity.txt`; 448 recorded upstream tool poses, Jaco and PR2):
  equal in 376, within one in 441; upstream's mean is 5.4, the port's 5.2, and in 10 poses the
  port finds no pair.
- **The settle** (`settle_check.txt`; elbows' and wrists' distance from upstream's, median / max;
  the chest at most):

| Settles | Before card #71 | Now | Chest, mm / deg (before; now) |
| --- | --- | --- | --- |
| seeds 0-9 (chosen on) | 110.6 / 716.1 mm | 8.7 / 47.7 mm | 17.4 / 9.9; 8.1 / 12.8 |
| seeds 100-131 (held out) | 109.9 / 714.9 mm | 9.8 / 55.1 mm | 16.4 / 14.8; 12.9 / 12.1 |

  A self-contact time constant of 0.08 s does slightly better than the 0.10 s used on the elbows
  and wrists (8.6 / 30.8 mm on seeds 0-9, 7.0 / 39.2 mm held out). 0.10 s is kept: it is further
  from 0.06 s, where the error doubles. One held-out settle ends with a joint still turning at
  1.81 rad/s. Card #123's head joints and largest joint error were not measured again.
- **The falling arm** (`parity.txt`, ArmManipulationJaco, seeds 0-9, both settles in the port with
  upstream's draws): the elbow ends a median 18 mm and at most 57 mm from upstream's, the wrist
  38 and 118 mm.
- **A trembling arm on the bed** (BedBathingJaco, seeds 0-19): it swings over 0.12 of its target
  range, upstream's over 0.15.
- **The arm at rest** (ArmManipulation, upstream's 10 recorded steps, which never touch the
  person): it moves 4-6 mm, upstream's 0-7 mm.
- **Random actions** (11 envs x 20 seeds x 200 steps; first run on `920e35a`, `sweep.txt`, `sweep.csv`;
  rerun for review round 1 on `56d426a`, same code but for the wording, hub `experiments/files/2026-12-12-card71-review1/sweep/`):
  220 of 220 episodes both times without a failed start pose, instability or non-finite value; the
  largest force on the person at a step end 242 N and 241.6 N (ArmManipulation, Sawyer), the force at
  reset 0 N in all; median step per env 1.4-2.5 ms and 1.4-2.6 ms, reset at most 4.5 s (both). Random
  actions wiped no point in the first run; in the rerun they wiped one point in one of the 120
  BedBathing episodes (Stretch, seed 17), which the substep rule makes possible. They never reached
  ArmManipulation's success distance (best distance -1.089 in the rerun).
- **Rewards, with upstream's own `env.step()` (review round 1,
  `tests/mujoco/envs/test_bed_tasks_contact.py`).** The recordings of `make_contact_steps.py`
  (upstream `fb799c3`; the source is not edited) are replayed in the port: the same person, robot
  joints and tool pose, then `env.step()`, and the port's reward, wiped points and `task_success`
  are read. Files `arm_poses`, `scooper`, `sequence`, SHA-256 in the reference folder's README.
  Output: hub `experiments/files/2026-12-12-card71-review1/`.
  * **ArmManipulation, arm poses** (17 poses of the arm, from far to near the target and back, seeds 20-21): Jaco and PR2
    agree on both seeds, Baxter and Sawyer on seed 21: the distance to the target within 2.6 cm of
    upstream's, the reward within 0.055 from the fourth pose on (0.222 at most in the first three,
    not looked into), `task_success` equal to upstream's everywhere but within 2.5 cm of
    the -0.7 threshold (one pose, PR2 seed 21 at -0.692, differs). The poses cross the threshold, so
    both outcomes are exercised through `step()`. **Baxter and Sawyer on seed 20 do not agree**
    (distance up to 0.79 m from upstream's after pose 8, then `SimulationUnstable` at the pose of shoulder
    90, 30 and -30 degrees). The same seed with the Jaco and the PR2 agrees. What differs is what the arm
    touches: with the Baxter's and the Sawyer's recorded person the arm meets the bed with 7.9 kN at pose
    8 and 4.2e5 N at pose 9, before the failure (at most 131 N in poses 0-7), where with the Jaco's person
    the largest is 145 N (`arm-poses/*_s20_contacts.txt`); the person's joint speed is 14-17 rad/s in
    poses 0 and 1 there, 4.4 with the Jaco's. Not traced further. Pinned by two strict xfails.
  * **ArmManipulation, the scooper on the forearm** (7, 5 and 3 cm above it, three steps each): the
    reward is within 0.25 (Jaco seed 20), 0.55 (PR2, both seeds) and 0.65 (Sawyer seed 20) of
    upstream's. **Jaco seed 21 and Sawyer seed 21 differ**: up to 1.2 and 2.4 in reward; the total
    force on the person is 33-146 N in the port against 0-28 N in upstream (Jaco), and 0-555 N against
    57-137 N (Sawyer); pinned by two strict xfails. On Jaco seed 20, where the rewards agree, the port
    also reads up to 38 N where upstream reads none.
  * **BedBathing, a sequential wipe, one placement per `step()`** (the port keeps its own mask; Jaco
    21, 22, 23, 26 and PR2 21, 22 at 3, 6 and 12 mm, 18 episodes, 846 placements, then the same on
    seeds 40-43 and 40-41, 18 episodes, 585 placements, recorded after the rule below was fixed): the
    bookkeeping holds in all (a point once, 5 per new point, the success flag is the count passing 30 %),
    and the reward without the wiping term is close to upstream's (median difference 0.028 over the 323
    steps of the design set with no force from anything but the tool; 94 % are within 0.25 and the rest
    go up to 18.8, where the tool-force readings differ, `sequence-design/stats_after.txt`; the largest
    episode median is 0.101 on the design set and 0.086 held out). The other 523 steps are not compared:
    they read a force the two do not read alike. **The counts, summed over the episodes** (upstream / port; design
    set before the rule / now; held out now):

| | design set, before | design set, now | held out, now |
| --- | --- | --- | --- |
| wiped points, all 18 episodes | 786 / 345 (0.44) | 786 / 911 (1.16) | 590 / 659 (1.12) |
| per episode, port / upstream | 0.07-0.60 | 0.96-1.32 | 0.96-1.32 |
| episodes reaching the success count | 17 / 0 | 17 / 18 | 15 / 15 |
| steps with a tool force on the person | 391 / 116 | 391 / 116 | 310 / 87 |

    Files: `sequence-design/episode_table_{before,after}.txt`, `sequence-heldout/episode_table_{before,after}.txt`
    in the hub's `experiments/files/2026-12-12-card71-review1/`. The success count is reached 1-17
    placements earlier in the port (design set) and from 1 later to 14 earlier (held out). With the tool
    within 5 mm of upstream's after the step the two wipe about alike (302 and 299 points over 257
    placements; before the rule 302 and 194); further out the port wipes more (within 10 mm 499 against
    487, within 20 mm 607 against 573, within 50 mm 748 against 669, `sequence-design/stats_after.txt`). What the rule does not change: the forces
    (difference 2). Pinned by `test_stepped_wipe_counts_like_upstream` (0.9-1.5 of upstream's),
    `..._reaches_success_like_upstream`, `test_a_wiper_that_leaves_the_arm_within_the_step_still_wipes`.
  * **Force.** Five of the 36 episodes read 1000 N or more on the person at a step end, each at a
    placement whose deep contacts (more than 2 mm) are the wiper 3.8-43 mm into the arm, chest or
    pecs, the gripper's fingers up to 35 mm into them, or the robot's links 4.3-80 mm into the bed: Jaco 21
    at 3 mm, placement 47, 23.3 kN; Jaco 43 (placement 28 at 3 and 12 mm, 31 at 6 mm) 42.8, 71.2 and
    89.6 kN at 3, 6 and 12 mm (at 6 mm also placement 56, 1058 N, a link in the bed); Jaco 40 at 12 mm,
    1005 N. Upstream reads 349, 384, 275 and 330 N at the four placements with the wiper deep in the
    person, and 42 N (0 N at placement 56) where the robot's links are in the bed
    (`probes/force_spike_*.txt`). Strict xfails. The other 31 episodes stay at 851 N at most (Jaco 40
    at 6 mm; upstream's largest in any episode is 568 N). None of the 220 random-action episodes of the sweep above reached 1000 N. These
    placements are teleported states, not ones a random policy reached.
  * **The success threshold through `step()`**: 38 points already wiped at the far end of the upper
    arm, the sequence stepped, `task_success` turns 1 on the step that takes the count to 39 or more.
- **Tests.** First version (`920e35a`): all of `tests/` 351 passed in 9 min 48 s. After review
  round 1, in a fresh clone of `b0a8f1c` on the jetson with card #73 training beside (card #109's
  `arm_fall.json` copied in, card #167): the default run 668 passed, 4 skipped, 63 deselected,
  9 xfailed in 493 s (8 min 13 s); `-m slow` 63 passed in 723 s (12 min 2 s)
  (hub `experiments/files/2026-12-12-card71-review1/suite/`). The 4 skips are the episodes where
  upstream itself does not reach the success count (PR2 seed 22 at 3 mm; PR2 seed 40 at 3, 6 and 12 mm); the 9 xfails are the two Baxter and Sawyer
  seed-20 arm poses, the two scooper cases and the five force episodes above, each with its
  measured numbers as the reason. The commits after `b0a8f1c` change wording, comments and the doc, and add
  one test of two cases (`test_reset_returns_an_observation_read_without_contacts`); the two bed-task modules
  after them: 244 passed, 4 skipped, 9 xfailed in 52 s; the whole suite was not run again.

## 12. Dressing (card #72)

`Dressing<Robot>-v0` for Jaco, PR2, Baxter, Sawyer, Stretch and Panda. The specification is upstream
`fb799c3`'s `envs/dressing.py`. Upstream's gown is a Bullet soft body, which MuJoCo does not have, so
this is a rebuild of the task, not a port of its physics. Code: `envs/dressing.py`,
`envs/dressing_envs.py` and `envs/agents/sleeve.py`.

**Same as upstream.** Observation (24 values for the Jaco), action, reward terms and weights, the
success rule, which cloth forces count (below the end effector less 5 cm, under 20 each), 200
steps. The seated person with the left arm live, gravity -1 on the body, the impairments; motor gain
0.01 under `numSubSteps` 8; the robot at the person's left (wheelchair mount turned +90 degrees, or
the base search there); the end effector's start near (0.45, -0.3, 1.0); 1 s of settling under half
gravity; no cloth force in the reset's observation; the cloth's anchor moving with the end effector
and keeping the world's orientation, so the cloth does not load the robot; the cloth's friction 0.39
and its colour.

**The sleeve.**

| Choice | Value | Why |
| --- | --- | --- |
| Shape | the gown's left sleeve alone: a truncated cone, 12 x 9 vertices, 0.22 m long, radius 0.11 to 0.075 m, 19 g (the gown's mass per area) | the task's observation and reward read only this sleeve; the whole gown is 3966 vertices |
| Length | the flex's edge equality, impedance 0.98-0.99 | stretches less than with MuJoCo's default 0.9 (largest length change in 8 random episodes 56 % against 122 %); at 0.995 it pressed up to 51 N in the scripted dressing (28 N registered) |
| Bending | spatial tendons across every second vertex, 0.5 N/m | stand in for the fabric's bending stiffness and hold the openings round |
| Why not MuJoCo's elasticity | | 3.17.0 refuses it with a mocap attachment ("flex elasticity does not support mocap attachments") |
| Physics step | 0.01 s, 10 per control step | MuJoCo holds a constraint's time constant to two steps or more, and the cloth's are 0.02 s; whether the task needs it is not established (Checks) |
| Grip | three armhole vertices, 5 g each, tied to a mocap body by `connect` constraints | see difference 3 |
| Contacts | person and wheelchair; priority over the other geom | see difference 6 |

**Differences, with the reason.**

1. **A sleeve, not a gown.** Nothing drapes over the chest or shoulder, and the two triangles the
   reward reads are on the sleeve's middle ring, not upstream's vertex numbers. The sleeve's shape
   is not the gown's either: the bending tendons hold its openings round, while upstream's sleeve
   hangs nearly flat (the six points were 4-5 cm apart across at reset in upstream and 14-19 cm in
   the port, 8 resets each, seen while the card was worked; no file). Getting the hand in is
   expected to be easier here than upstream.
2. **The sleeve is held below and beside the end effector:** 7.5 cm towards the hand's end and
   6.5 cm down. Upstream anchors its gown at the end effector (the four anchored vertices are within
   2.6 cm of it, `upstream_anchors.txt`), and its left sleeve hangs from there: centre 7.3 cm to the
   hand's side and 17.6 cm below, highest triangle point 6.2-7.4 cm below (8 resets). The 6.5 cm down is
   a design choice, not a match of upstream's geometry: upstream's force rule drops contacts above the
   end effector less 5 cm, and with the top of the port's sleeve held at the end effector's height the
   counted force in the scripted dressing peaked near 1 N while all contacts reached 11-16 N (a
   superseded run). Held 6.5 cm down (the depth of upstream's highest sleeve point) the largest counted
   and contact forces are equal in the test's scripted episodes (`test_seeds.txt`). Over 40 resets (`hang.txt`) the port's sleeve centre is on average 5.1 cm
   to the hand's side and 22.3 cm below, so it hangs about 5 cm lower than upstream's, and it is still
   swinging when the settle ends. No reset began with the forearm in it; held at the end effector
   itself, 10 of 23 male and 2 of 27 female resets did (a superseded run).
3. **The grip gives.** Upstream's anchor is rigid (`Sleeve.HOLD_MASS = None` gives that here). A
   contact beside an immovable vertex has no give in MuJoCo. Over 60 random episodes with the rigid
   anchor the Stretch blew the cloth up (29 kN on the person) and the other five robots reached 238 N;
   with the 5 g grip points (about 1.3 N per mm a vertex is held back, by MuJoCo's constraint formula)
   the figures are 140 N and 96 N, and 2 episodes of 60 exceed 100 N against 12 (control-step
   readings of the first folder's `rollout.txt` and `rollout_rigid.txt`). In the scripted
   dressing the Jaco dressed 18 of 20 with either, with peak cloth force at the control steps a median
   12.5 N (rigid: 52.8 N), at most 40 N (rigid: 526 N; `drive_jaco_20*.txt`). The price shows when the grip point is dragged along the same path: 9 of
   20 (rigid: 15).
4. **Forces are in newtons.** Upstream's cloth "forces" are Bullet's soft-body impulses times 10.
   The 0.01 weight and the 20 cut-off are upstream's numbers applied to newtons, so the force term
   and the observation's last value are not comparable between the two. The robot's own force on the
   person is divided by 8, as Bullet reads it under `numSubSteps`.
5. **The Stretch's servo rate** is not multiplied by 8 (upstream divides its gains by 8 here).
6. **What the cloth meets: the person and the wheelchair, not the robot** and not itself.
   Upstream's soft body meets the robot too. Here the grip can lie inside the robot's own arm (one
   Panda reset in 50: the sleeve then shook at over 5 m/s), and a Baxter without self-collision
   pushed its wrist into its own torso with the sleeve in between, where it flew apart (edges 20
   times their length, 46 m/s; both speeds are the largest single velocity component, as the first
   version read it, not a Euclidean norm, and were not read again). Both were seen in earlier versions (hub, `superseded/`). So the
   sleeve can pass through the robot. Only contacts with the
   person count as cloth force; upstream sums every contact of the cloth below the gripper.
7. **Not ported:** `DressingPR2Human` and the other cooperative envs, and the `*Mesh` human.
8. **Cloth margin and anchors.** Upstream loads the gown with `collisionMargin=0.04`; the port's
   fabric has a 5 mm radius and no margin. Upstream anchors four vertices; the port holds three. What
   either does to the forces, or to how easily the sleeve goes on, was not tested.
9. **The wheelchair's arm mount is drawn on the right.** For a mounted robot upstream loads
   `wheelchair_jaco_left.urdf` here. The post and bar have no collision in either, so this changes
   renders only.
10. **More in `info`:** `forearm_in_sleeve`, `upperarm_in_sleeve`, `cloth_force_on_human_newtons`,
   `total_force_on_human_newtons`, `reward_terms`.

**What the flex cannot do here.**

- **It is not inextensible.** MuJoCo's constraint stiffness grows with the mass moved, and a vertex
  weighs 0.2 g: a sleeve caught on the person and dragged on stretches. Under random actions an edge
  reached 5.5 times its rest length (7 of 60 episodes of seeds 0-9 went past 2.5 times) and, in the
  independent sweep of seeds 100-119, 8.1 times (9 of 120 episodes past 2.5 times; the tests stop at
  11 times); in the scripted comparisons with the registered settings it was at most about 1.4 times.
- **Nothing limits how hard it is dragged.** The anchor follows the end effector whatever the cloth
  does (as upstream's), so a caught sleeve pulls with what its edges and grip points allow. Cloth force
  on the person (the sum of the sleeve's contact forces with it) over 60 random episodes of seeds 0-9:
  at most 139.9 N read at the control steps, 143.5 N read over every physics substep
  (`rollout.txt`, review round 1). In the test's action stream the Stretch's base had moved the
  gripper half a metre and the sleeve pulled across the person's thighs: 212.2 N at the control steps,
  219.6 N over the substeps (`regression_stretch5.txt`, kept as a test). `env.step`'s
  `cloth_force_on_human_newtons` is a control-step reading: the force of the state the step ends in,
  which can miss one that acted within its ten substeps (per episode the substep reading was up to 1.8 times it
  in seeds 0-9 and 3.9 times in the sweep where the force was 1 N or more; in the Stretch's seed 5 the substep
  peak was above the step-end reading at 97 of 200 control steps, by up to 9.7 times: `regression_stretch5.txt`). The tests bound the substep reading under 300 N,
  `CLOTH_FORCE_LIMIT` in `tools/dressing_checks.py`: a detector of the cloth blowing up, **not** a safe
  force. Its value was chosen after seeds 0-9 and fixed before 120 episodes of fresh seeds were run
  (see Checks). An agent is held back only by the reward's penalty, which sees the contacts below the
  end effector less 5 cm and under 20 N each.
- **A thin object can pass through a triangle.** In 3.17.0 a 1 cm capsule through the middle of a
  triangle with 20 cm edges, or near the midpoint of an edge, gives no contact; at a vertex it does
  (`capsule_triangle.py`). The sleeve's edges are at most 6 cm at rest, less than the arm's diameter,
  but they stretch, so the arm slipping through a stretched sleeve is not ruled out.
- **No self-collision.** The sleeve passes through itself. What turning it on costs was not measured.
- **The openings stay round** (difference 1). A flat, loose sleeve was not made to go on.

**Cost, and whether it is usable for RL on the Jetson.** One process runs 34-71 env steps/s
(random actions; the six robots), with card #73's training beside; upstream's Dressing runs 1.35
steps/s on the same machine. Contact costs speed: random episodes went down to 21 steps/s
(`rollout.txt` of the first folder), and the scripted dressing ran at 28-34 (`test_seeds.txt`). A reset takes under 0.5 s
for the Jaco, Panda and Stretch and 2.9-3.7 s on average (longest 18.7 s) for the PR2, Baxter and Sawyer, which are
placed by the base search (`resets.txt` of the second folder, 50 resets each, under load). A one-worker
PPO smoke run reached 45 steps/s with updates, so 1M steps would take about 6 hours, more if the
policy keeps the cloth on the person: **usable for RL on the Jetson** as far as speed and stability
go. Whether PPO learns the task was not tested, and a policy may exploit the differences above (the
round opening, the stretch).

### Checks

Jetson CPU with another training job running, MuJoCo 3.17.0. Files in the hub under
`projects/hri-assistive-sim/experiments/files/`: `2026-12-11-card72-dressing/` (fork `4557751`: speed,
the scripted drives and pulls, variants, choices) and `2026-12-12-card72-review1/` (review round 1: random
rollouts and resets at `1e027a0`, the independent sweep at `f04f07a` after a first run at `1b27d86` was cut off). Card #118's changes to the fork came
between the two: the 60 random episodes were run again and give the same control-step cloth forces to 0.01 N
(`compare_rollout.txt`); the drives, pulls and variants were not repeated.

- **Upstream values** (tests): `sleeve_on_arm` equals upstream's on 300 constructed cases; at 8
  recorded upstream resets of `DressingJaco` with the same person, the arm in the robot's base frame
  is within 1 mm, and the base pose and observation length agree.
- **Random actions** (`rollout.txt` of `2026-12-12-card72-review1/`; 6 robots x 10 seeds x 200 steps):
  all 60 finite; cloth force on the person at most 139.9 N read at the control steps and 143.5 N over
  the physics substeps (median over episodes 0.4 N; 19 episodes over 20 N, 2 over 100 N), all forces
  on the person 181 N; fastest cloth vertex 12.2 m/s (largest Euclidean norm of a vertex's velocity,
  read at the control steps; the 10.7 m/s of the first version was the largest single velocity
  component); an edge reached 5.5 times its rest length. The rigid-anchor run is `rollout_rigid.txt` of
  the first folder.
- **Independent sweep** (`rollout_independent_100-119.txt` of `2026-12-12-card72-review1/`; 6 robots x 20
  seeds x 200 steps, `RandomState(seed)` actions, seeds not used for any choice; run at fork `f04f07a`,
  whose `CLOTH_FORCE_LIMIT` (300 N since `49df510`, written down with its decision rule at `1b27d86`) was fixed before any episode of these seeds was run;
  `threshold.md` has the decision rule, written first): **all 120 episodes finite and under the 300 N bound over the physics substeps**; largest cloth
  force 144.6 N (Stretch, seed 112; the same at the control steps), median over episodes 2.2 N, 42
  episodes over 20 N, 1 over 100 N. The substep reading was up to 3.9 times the control-step reading
  (episodes with 1 N or more; median 1.07): PR2 seed 113 read 3.1 N at the control steps and 12.0 N over
  the substeps, and Baxter seed 112, the largest gap, 10.1 N and 35.6 N; at the largest force, 144.6 N,
  the two agree. All forces on the person, the robot's contacts included, reached 307 N in the Stretch's
  seed 112 (the cloth never exceeded 144.6 N, and the sum is the robot's contacts with the person plus the cloth's, so at
  least 162 N of it was the robot's, which the cloth bound does not cover; the tests bound the sum under 1000 N, the card #44 threshold). Fastest cloth vertex 16.2 m/s and edge stretch 8.1 times the
  rest length: closer to the tests' bounds (30 m/s, 11 times) than the force is to its own. The first
  run of the same sweep, at `1b27d86` before fork `main`'s cards #70 and #71 were merged in, was cut off by a
  restart of the jetson after 119 of 120 episodes (`rollout_independent_100-119_interrupted_119_of_120_at_1b27d86.txt`);
  its 119 episodes equal the second run's in the five columns compared (all forces, cloth force at control
  steps and over substeps, vertex speed, edge stretch; not the steps/s or reset times: `compare_sweep.txt`). The bound is a
  detector of blow-up, tested on 120 + 60 random episodes, and says nothing about forces under other
  actions or a trained policy's.
- **Resets** (`resets.txt` of the second folder; 6 robots x 50 seeds): none failed, and none began with
  the forearm in the sleeve.
- **Scripted robot** (`drive_all.txt`, 10 seeds each): dressed Jaco 8, PR2 8, Baxter 8, Sawyer 7,
  Panda 9. The Stretch was not run (the script needs arm IK, which a mobile base does not have), so
  whether it can dress the arm is not known.
- **Tests** (review round 1; `pytest_whole_suite.txt` and `pytest_default_run.txt` of `2026-12-12-card72-review1/`;
  fresh detached worktree of `dd2de6c`, which differs from `f04f07a` in docs only; card #73 training
  beside; card #167's untracked `arm_fall.json` copied in): the whole suite, `-m ""`, 735 passed, 4
  skipped, 9 xfailed in 20 min 8 s, **over ten minutes**; the default run, 672 passed, 63 deselected, 4
  skipped, 9 xfailed, in 8 min 24 s. The skips and xfails are the bed tasks' (card #71). The six slow
  independent-seed cases of Dressing take 34-57 s each.
- **One change at a time** (`variants_drive.txt`, `variants_pull.txt`; Jaco, successes of 8 by the
  scripted robot / by dragging the grip point). With 8 seeds a difference of one or two is noise.

| Variant | Robot | Dragged |
| --- | --- | --- |
| as registered | 6 | 3 |
| physics step 0.02 s | 4 | 1 |
| physics step 0.005 s | 7 | 2 |
| no bending tendons | 6 | 3 |
| edge impedance 0.9 | 4 | 0 |
| edge impedance 0.995 | 5 | 1 |
| five held vertices | 3 | 1 |
| rigid anchor | 7 | 6 |
| grip points 1 g | 4 | 1 |
| grip points 20 g | 7 | 5 |
| narrower sleeve | 4 | 5 |

- **Physics step** (`choices.txt`): the deepest cloth contact in a scripted episode was a median 7 mm
  at 0.02 s, 5 mm at 0.01 s and 4 mm at 0.005 s. A 0.02 s step ran 1.3 to 1.5 times as many steps/s in
  the variant runs and is not ruled out.

## 13. Packaging, CI and the PyBullet package (card #74)

**Install.** `pip install -e ".[mujoco,train]"`. The base dependencies are gymnasium, NumPy, SciPy and
h5py; PyBullet, screeninfo and numpngw are in the `pybullet` extra (PyBullet has no PyPI wheel for
aarch64 or Python 3.12). MuJoCo is held to 3.17: the committed assets, the test bounds and the recorded
numbers were made with 3.17.0, so a newer minor version is a change to check, not a free upgrade.

**The reference.** `assistive_gym/` is now `legacy/assistive_gym/`, moved without edits except that its
`train_sb3.py` became an alias of `assistive_mujoco/train_sb3.py`, the trainer's new place. It is
installed under its old import name. The port still reads from it (`assistive_mujoco/reference.py`): at run time
`envs/arm_limits_model.py` and `realistic_arm_limits_model.h5`; to build assets, its URDFs and meshes.
A wheel built from this repository installs both packages side by side, but only the editable install
has been run.

**Checks.** `tools/env_sweep.py` (counts API, observation space, same-seed reset and same-seed rollout
apart); `tests/mujoco/test_packaging.py`, `test_env_sweep.py`, `test_readme.py`.

**CI.** `.github/workflows/mujoco-tests.yml` runs `pytest tests/mujoco` (the default set, without the
`slow` sweeps) on Python 3.10 and 3.12, x86-64, after a fresh `pip install` in a new venv. PyBullet is
installed for 3.10 only (it has no 3.12 wheel), so 3.12 skips the tests that compare with it, and
3.10 also runs `legacy/tests`.

**One latent fault it found.** The reference's Sawyer URDFs declare XML version "1". The jetson's expat
accepts that; the newer one in CI's Python rejects it, so the asset check failed there on both versions.
`envs/assets/build.py` `read_urdf` drops the declaration before parsing; the assets are unchanged.

**Rebuilding on x86.** With the files committed from the jetson, a rebuild on x86 differs in five of them
(Jaco, bed, spoon, cup, bowl): some geoms have `pos="0 0 0"` or `quat="1 0 0 0"` written on one machine
and left out on the other. `build.py --check` ignores those two default attributes on geoms, allows
numbers to differ by 1e-8, and prints what differed; meshes are still compared byte for byte.
