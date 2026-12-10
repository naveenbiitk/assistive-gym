# Moving Assistive Gym from PyBullet to MuJoCo

Card #67 (research hub `naveenbiitk/research-hub`), first migration step; card #85, the
switch to upstream physics. Owner decision of 2026-12-09: the project moves to MuJoCo. The
PyBullet package `assistive_gym/` stays untouched as the reference until parity is shown;
the port lives beside it in `assistive_mujoco/`. Task definitions stay Assistive Gym's, so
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

```
assistive_mujoco/
  __init__.py          registers assistive_mujoco/ScratchItchJaco-v0
  config.ini           task weights (copied; a test fails if they drift from assistive_gym/config.ini)
  core/sim.py          Simulator: the only code that steps MuJoCo; owns timestep, gravity, substeps
  core/contact.py      contact settings (solref, solimp, friction) for every colliding geom but the floor
                       (card #81, docs/mujoco-contact.md)
  core/scene.py        MjSpec scene building: load generated assets, attach, freeze poses, excludes
  core/ik.py           damped-least-squares IK for a site, random restarts
  core/transforms.py   quaternion and Euler helpers (PyBullet conventions where the reference uses them)
  core/render.py       rgb_array frames and the human-mode viewer (card #82, docs/mujoco-rendering.md)
  robots/jaco.py       Jaco constants (copied), servo settings, add_to_scene
  human/params.py      body dimensions and joint table of the capsule human (copied numbers)
  human/builder.py     capsule human as an MjSpec (with joints)
  human/human.py       attach the human (static bodies welded, live joints with servos), upstream's
                       self-collision rules, SeatedPoser (upstream's clipped seated pose per reset)
  tools/scratcher.py   the scratch tool, welded to the end effector
  tasks/base.py        AssistiveMujocoEnv: seeding, take_step, human_preferences, close
  tasks/scratch_itch.py ScratchItchEnv, ScratchItchJacoEnv
  env_viewer.py        python -m assistive_mujoco.env_viewer: random actions in the viewer (card #82)
  assets/build.py      generates every MJCF and mesh under assets/ from the PyBullet assets
  assets/<jaco|wheelchair|scratcher|human>/  generated, committed, never edited by hand
  training/            notes and config lookup; training itself runs through assistive_gym/train_sb3.py
tests/mujoco/          pytest suite (parity tests marked `parity`, skipped without pybullet)
tools/card67_mujoco_checks.py  numbers for the card #67 experiment note (fork physics; its servo
                               check no longer runs against the card #85 robot settings)
tools/card85_checks.py         numbers for the card #85 experiment note (upstream physics)
tools/card81_contact_checks.py contact probe and force comparisons for card #81 (docs/mujoco-contact.md)
```

| PyBullet reference (`assistive_gym/envs/`) | MuJoCo port (`assistive_mujoco/`) |
| --- | --- |
| `env.py` `AssistiveEnv` (connect, reset, `take_step`, `human_preferences`, `init_robot_pose`) | `tasks/base.py` `AssistiveMujocoEnv`; physics in `core/sim.py`; pose search in `tasks/<task>.py` with `core/ik.py` |
| `agents/agent.py` `Agent` (per-body wrapper around a PyBullet body id) | no per-body wrapper: ids resolved once per model (`ScratchItchEnv._resolve_ids`), queries on `Simulator` |
| `agents/robot.py` `Robot` (IK, TOC base placement) | `core/ik.py` `SiteIK` (`ik_random_restarts`); TOC base placement not ported yet (mobile robots, card #68) |
| `agents/jaco.py` and the other robots | `robots/jaco.py`; others in card #68 |
| `agents/human.py`, `human_creation.py` | `human/params.py`, `human/builder.py`, `human/human.py` |
| `agents/tool.py` | `tools/<tool>.py` (`tools/scratcher.py` now) |
| `agents/furniture.py` | `assets/build.py` (`build_wheelchair`) + `scene.attach_asset` |
| `scratch_itch.py`, `scratch_itch_envs.py` | `tasks/scratch_itch.py` |
| `util.py` (`point_on_capsule` and others) | inlined where used (`_point_on_capsule`); the rest when a task needs it |
| `assistive_gym/__init__.py` (registration) | `assistive_mujoco/__init__.py` (namespace `assistive_mujoco/`, version `-v0`) |
| `assistive_gym/train_sb3.py` | same file, extended: config key `env_module` imports the registering package in the trainer and every worker |
| `assistive_gym/config.ini` | `assistive_mujoco/config.ini` (copy, checked by a test) |

## 2. PyBullet calls and their MuJoCo equivalents

| Purpose | PyBullet (reference) | MuJoCo (port) |
| --- | --- | --- |
| World and settings | `p.connect(DIRECT)`, `resetSimulation`, `setTimeStep(0.02)`, `setGravity(0, 0, -9.81)` on every reset | one compiled `MjModel` per (task, gender), deep-copied per env; `Simulator.reset` = `mj_resetData` + `apply_settings` (timestep 0.02, gravity −9.81) + `mj_forward`; `Simulator.step` checks the settings every step and raises if they changed |
| Per-body gravity (Zackory's bullet3) | `body.set_gravity(0, 0, 0)` on robot, human and tool at the end of reset | `body_gravcomp = 1` on every robot, human and tool body (gravity compensation: MuJoCo applies the opposite of the body's weight); other bodies feel gravity |
| Loading bodies | `loadURDF`, `createMultiBody` at reset | `MjSpec` composition once per model (`core/scene.py`), generated MJCF only |
| Stepping | `stepSimulation` × `frame_skip` (5 × 0.02 s) | `mj_step` × 5 (0.02 s, `implicitfast`), then `mj_forward` so poses, velocities, contacts and contact forces belong to the new state |
| Joint control | `setJointMotorControlArray(POSITION_CONTROL, positionGains=0.05, forces=1)` (robot); human right arm 0.01 / 1 × strength, tremor 0.05 / 1 | position actuator per joint with `kp = rate kv`, `rate = gain / 0.02 s`, `kv = I_j / 0.02 s` recomputed every control step, force limit ± the reference force (section 4, difference 2) |
| Human joint limits | `human.enforce_joint_limits()` after every `stepSimulation` (`env.py:225`): a joint past its limit is reset to it with velocity 0 (`agents/agent.py:240`); Bullet's own limit constraint as well | `Simulator.clamp_joints` after every `mj_step` on the live joints (`set_joint_clamp`, the `limit_scale`-scaled `jnt_range`): angle set to the limit, velocity 0; MuJoCo's soft limit constraint as well, kept active at the limit by a 1e-6 rad limit margin (card #85 run 4; section 4, difference 3) |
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

`python -m assistive_mujoco.assets.build` writes everything under `assistive_mujoco/assets/`;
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
  settings added by `robots/jaco.py`, not part of the asset.
* **Wheelchair** (`wheelchair/wheelchair.xml`): `wheelchair_jaco.urdf`. Bullet builds one
  convex hull per object of a VHACD OBJ; MuJoCo builds one hull per mesh, so the build
  splits the VHACD file into one OBJ per convex part (44 parts). Visual OBJ copied without
  material lines; scale 0.15; the arm-mount post and bar are visual-only cylinders, as
  in the URDF.
* **Scratcher** (`scratcher/scratcher.xml`): `tool_scratch.urdf` as one body: handle box
  (PyBullet base), shaft cylinder and tip sphere (links 0 and 1), 0.1 kg each as in the
  URDF (0.3 kg; inertia from the three shapes), site `tool_tip` (link 1's frame).
* **Capsule human** (`human/human_{male,female}.xml`): built from `human/params.py`,
  which holds the numbers of `human_creation.py` (50th-percentile male 78.4 kg and female
  62.5 kg, `radius_scale = height_scale = 1`). PyBullet needs one link per joint (42
  links, 23 of them massless helpers); MuJoCo bodies carry several joints, so the model has
  the 19 links with a shape and all 40 hinge joints, with joint anchors placed so every
  body frame equals the matching reference link frame (`params.LINK_ALIASES` maps the
  reference names, e.g. `right_shoulder` → `right_upperarm`). Head: the VHACD mesh split
  into convex parts (8 male, 9 female), scale 0.89. Masses: `m × fraction` of
  `human_creation.py` per body; inertia from the body's collision shapes as uniform solids,
  scaled to that mass (`builder.set_inertia_from_geometry`). Joint limits are written to 6
  significant digits (at most 5e-6 rad from the reference's degrees).

Provenance: all source assets come from the fork's `assistive_gym/envs/assets/`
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
   `checks/friction.txt`); the card #85 force numbers in section 5 come from runs with 1.0.
   The floor keeps MuJoCo's defaults and its randomised friction, which pairs with the
   wheelchair as max(draw, 0.25) in the port and draw × 0.5 upstream; the wheelchair is
   fixed, so that has no effect here. The contact position is MuJoCo's `contact.pos`
   (between the surfaces), not the point on the human the reference reads. **What remains**:
   with random actions the port's forces on the person are lower than upstream's and its
   contacts shorter. With card #85 run 4's joint clamp (all impairments), at fork `e0a6199`:
   * The per-seed peak's 90th percentile, read in the last physics substep in both, is 3.54
     against 8.17 N; the step-end peak over 100 seeds is 15.14 against 19.27 N.
   * The port has force on the person in 808 steps against 1019, but only on 1793 physics
     substeps against 4766.
   * Card #81 runs 2–3 reported "402 against 973 contact steps". That compared the port's
     after-step read with upstream's last substep; card #81 run 4 counts both the same way.

   No contact setting tried closes the gap, though friction 1.0 lengthens the port's
   contacts. Stiffer person servos (difference 2; diagnostic) move contact duration most of
   the way. The last-substep 90th percentile comes close to upstream's only with the robot's
   servos stiffened too, and no change tried closes the gap (`docs/mujoco-contact.md`
   sections 3–4).
2. **Servo emulation.** Bullet's motors are velocity constraints solved together (and with
   contacts and the tool constraint) by its sequential-impulse solver, each limited to
   `force × dt` of impulse per step. MuJoCo has no bounded velocity constraint for
   actuators, so each servo is a position actuator, `τ = clip(kp (q* − q) − kv q̇, ±force)`
   with `kp = 2.5 s⁻¹ × kv` (same velocity target) and `kv = I_j / 0.02 s`, where
   `I_j = 1 / (M⁻¹)_jj` is the inertia joint j feels with the other joints free, recomputed
   before every control step (`AssistiveMujocoEnv.refresh_servo_damping`). That `kv` closes
   half the gap to the velocity target per step and cannot overshoot it within one step
   once the force is clipped. Two other rules chattered (double velocity reversals within a
   control step, 30 seeds × 200 random steps, `checks/chatter.txt`): `kv` from the
   mass-matrix diagonal `M_jj` at reset (30,840 robot reversals, up to 14 rad/s) and from
   `1/(M⁻¹)_jj` fixed at reset (185, up to 5 rad/s; run 2, with other initial poses, saw
   385 and 12.3 rad/s near singular poses, Jaco joints 1 and 3 aligned); the per-step rule
   gives 6 robot and 4 human reversals, robot joints at most 2.26 rad/s (run 4 numbers, after
   the human joint clamp of difference 3; run 3: 4 and 3; the cause of the change was not
   measured).
   **What remains** (section 5, `checks/response.txt`): from upstream's seed-0 pose, with
   card #84's action sequences, the port reaches upstream's free-space joint speeds (peak
   0.542 rad/s in both on the single-joint steps, `checks/response_steps.csv`) and holds
   the arm still at zero action, but its joint angles drift from upstream's by up to 0.095
   rad over 70 single-joint steps and 0.14 rad over 24 sine steps. Where the force limit
   decides the acceleration (joints 1 and 2; for joints 3–7 the estimate is meaningless),
   upstream accelerates as if the other joints were locked (joint 1 against 0.763 kg m²
   and joint 2 against 0.699, close to the locked inertias `M_jj` 0.746 and 0.683, not the
   free ones 0.255 and 0.186), because its solver holds the other joints with their own
   motors; the port's other servos give way in part (0.714 and 0.605). Stiffer
   `kv` rules reduce the drift but chatter (the clipping is applied to each actuator after
   the fact; Bullet solves the bounded problem jointly). An exact emulation (solve the
   bounded velocity problem every step) is a follow-up card (section 8).
3. **Constraint solver.** Bullet: sequential impulses, 50 iterations (card #84). MuJoCo:
   Newton (default 100 iterations, tolerance 1e-8), pyramidal friction cone, integrator
   `implicitfast`. Joint limits are MuJoCo soft constraints, so a joint pushed against its
   limit can pass it within a step; Bullet's limit constraints are part of its solver. (Zackory's bullet3 keeps the limits of
   `createMultiBody` joints, which card #84 recorded; stock pybullet reports (0, −1) for
   them.) **Human:** upstream also resets every human joint past a limit to the limit with
   velocity 0 after every physics step (`enforce_joint_limits`, see the table in section 2).
   The port does the same for the 10 live joints (`Simulator.clamp_joints`, card #85 run 4;
   the welded joints cannot move). MuJoCo activates a joint limit only while the joint is
   closer to it than its margin (default 0), so a joint the clamp had put exactly on its
   limit moved past it freely in the next substep, and its child joints got no reaction
   force from the limit. That clamp added energy: with the arm under gravity (`gravcomp`
   off on the arm) the hand rose up to 0.73 m above its start. The clamped joints therefore
   get a limit margin of 1e-6 rad (`Simulator.CLAMP_LIMIT_MARGIN`), which keeps the limit
   constraint active while a joint rests on its limit (meant to act like Bullet's limit
   constraint, which is part of its solver; Bullet's behaviour was not measured). The solver
   then holds the joint and its children together, and the clamp removes only what the soft
   constraint lets through. In that gravity test, with contacts switched off, the arm then
   sinks and never rises (`test_clamped_arm_under_gravity_sinks_and_never_rises`, which fails
   with margin 0; energy was checked in this setup only). With contacts on, the falling hand
   touches the robot's links 1 and 2 at `limit_scale` 0.6 and bounces up: 3 mm at `a2b4ad9`,
   1.15 cm with card #81's softer contact settings (fork PR #13); with contacts off it does not
   rise (measured on the merged code, `fd7b02d`). That rise is the contact, not the clamp. (Card #81 run 3
   adds: with the clamp off and contacts on the hand does not rise either, so the rise needs a
   contact pushing a clamped joint. Of card #81's settings only the friction changes behaviour
   (0.25 instead of 1.0), and it alone takes the rise from 2.9 mm to 1.15 cm. Hub
   `…card81-contact/port-r3/clamp-contact-rise/`; follow-up hub card #109.) Before run 4 the port had
   only the soft limits. Under contact the robot pushed the right elbow up to 0.050 rad past
   its limit: 64 of 1000 seeds went past a limit, and 17 of them were more than 0.02 rad past at
   a control-step end. Seed 152 ended step 1 0.037 rad past it (Codex review 2). Now,
   after every substep and at every step end, each live joint is within its limits
   exactly on all 1000 seeds. Within a substep a joint can still pass its limit before the clamp
   (up to 0.021 rad, seed 610); whether upstream's joints pass their limits within a Bullet
   step was not measured. The forces change mainly in the 53 touching resets (difference 8).
   There the elbow starts exactly on its clipped limit (all 53), and the limit constraint now
   holds it from the reset on. Their reset-state force rises by 0.3–32.4 N (median 6.2 N),
   with a largest first-substep force of 310.9 N instead of 300.3 N. This is consistent with
   the arm yielding less to link 1, which was not measured separately. Their peak force rises
   on 52 of the 53 and falls on one (seed 227, from 11.0 to 8.4 N). On the other 947 seeds the
   peak force is unchanged on 941 and at most 0.57 N higher on 6. No seed is unstable or over 1000 N
   (hub `experiments/files/2026-12-09-card85-run4-probes/`, `README.md`).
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
     (`checks/response.txt`), so the drift is the solver's, not the inertia's.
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
   (`ScratchItchEnv._initial_pose`, card #85 review, finding 1):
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
   in the reset state reaches 310.1 N (seed 831). The first physics substep starts from that
   state, and its force, recomputed with the first random action, reaches 310.9 N. Substeps
   2–5 of step 1 reach 176.6 N, and the state after step 1 holds at most 0.61 N (0 N on 31 of
   the 53). No later substep in 200 random steps exceeds 21.4 N (run 4 at fork `a2b4ad9`,
   hub probe `2026-12-09-card85-run3-probes/reset_transient.py`, output
   `2026-12-09-card85-run4-probes/reset_transient.csv`). Before run 4's joint clamp
   (difference 3) the elbow was not held at its limit: 299.5 N in the reset state, 300.3 N
   in the first substep, 0.58 N after step 1 (run 3).
   The moving links and tool keep at least 8.4 cm. Reset time: mean 0.439 s, and 0.965 s on the
   resets within 5 cm, which use all 100 restarts (run 4, machine shared with card #81's runs;
   run 3: 0.434 and 0.956 s).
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

### The real Jaco's limits beside the simulated ones

Upstream's arm (and so the port's) is 20–80 times weaker than the real Jaco and about as
fast. Real limits from Kinova's ROS description (`Kinovarobotics/kinova-ros` `924781d`,
`kinova_description/urdf/j2s7s300.xacro` lines 62–123; no Kinova datasheet was found on
this card), kept in `robots/jaco.py` `KINOVA_ROS_LIMITS`, not simulated:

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

Produced by `tools/card85_checks.py` and the test suite on the jetson (Orin Nano, CPU),
MuJoCo 3.17.0. The files are in the research hub under
`projects/hri-assistive-sim/experiments/files/`. In this document `checks/` means
`2026-12-09-card85-run4-checks/`: every check was rerun on card #85 run 4 at fork `a2b4ad9`,
with the human joint clamp of difference 3. Run 3's checks, at `c0a4ea9`, are in
`2026-12-09-card85-run3-checks/` and run 2's, at `0607396`, in `2026-12-09-card85-checks/`.
`ppo/` means `2026-12-09-card85-run4-ppo/`. Probe files are in `2026-12-09-card85-run4-probes/`
(joint limits, the clamp's energy, the reset transient) and `2026-12-09-card85-run3-probes/`
(link 1 sweep, and the reset-transient script). The record is
`experiments/2026-12-09-card85-upstream-physics.md`. Upstream values are card #84's
recordings (upstream `fb799c3` on Zackory's bullet3 `0e932fd`), its run 2 files in the hub's
`experiments/files/2026-12-09-card84-upstream-ref/` (SHA-256 in
`files/2026-12-09-card85-run3-card84-inputs.sha256`; card #85 run 2 read card #84 run 1's,
which differ only in the arm targets, the action text and wall times). They cover
20 resets (seeds 0–19), bodies and joints of seeds 0 and 1 (`limit_scale` 1) and three arm
sequences from seed 0.
Card #67's numbers (fork physics) are in its own record.

The table's numbers were taken at `a2b4ad9`, before card #81's contact settings (`solref`
0.04 s, friction 0.25; fork PR #13) were merged with run 4's clamp. On the merged code (`fd7b02d`:
both, plus the energy test with contacts off) the same checks were rerun except PPO
(`2026-12-09-card85-run4-merged-checks/`): 109 tests pass; masses, inertias and the arm response
are unchanged; force on the person at step ends, 100 seeds × 200 random steps, 8.74 N
(upstream 19.27 N), every substep after step 1 24.11 N, reset state 41.26 N (seed 30); on the
53 touching resets the reset state reaches 208.2 N and the first substep 210.0 N (310.1 / 310.9 N
in the table), 0.09 N left after step 1; on seeds 0–999 no live joint is past a limit after
any substep or at any step end (`probes/joint_limits_summary_merged.txt`).

| Check | MuJoCo port | Upstream (card #84) | File |
| --- | --- | --- | --- |
| Masses: Jaco links, human bodies, tool | equal to the URDF, `m × fraction` and 3 × 0.1 kg; human 78.4 / 62.5 kg | same (human base 0 kg when static, difference 5) | `checks/masses.txt`, `bodies.csv` |
| Gravity: 2 s of zero action | compensated: hand and end effector move 0 m; without `gravcomp` the end effector falls 0.745 m and the hand 0.268 m (run 3, without the human joint clamp: 0.745 and 0.059 m) | held bodies 0 m, a free body falls 4.65 m in 1 s (card #84 probe) | `checks/gravity.txt` |
| Servo chatter, 30 seeds × 200 random steps | 6 robot, 4 human double reversals; robot ≤ 2.26 rad/s (run 3: 4, 3) | n/a | `checks/chatter.txt` |
| Free-space arm response, card #84's sequences | zero action: 0 rad; joint steps: worst 0.095 rad (70 steps); sine: 0.14 rad (24 steps, until upstream's first contact) | (the reference) | `checks/response.txt`, `response_steps.csv` |
| Peak force on the human at control-step ends, 100 seeds × 10 / 200 random steps | max 0.02 / 8.47 N, 90th percentile 4.33 N, 0 seeds over 1000 N, 25 seeds with contact (run 3: 0.20 / 8.05 N) | max 15.79 / 19.27 N, 90th percentile 8.17 N, 0 seeds over 1000 N, 26 seeds with contact | `checks/forces_summary.txt`, `forces_vs_upstream.txt` |
| Peak tool force, same runs | 20.16 N | 21.27 N | same |
| Force on the human in the reset state, same seeds | max 40.48 N (seed 30; run 3: 35.72 N, seed 0) | not recorded | `checks/forces_summary.txt`, `forces.csv` |
| Peak force on the human in every physics substep, same runs: first substep of step 1 / substeps 2–5 of step 1 / steps 2–200 | 40.48 N (seed 30) / 8.27 N / 22.95 N (seed 15); 0 seeds over 1000 N; peak tool force 31.60 N (run 3, which did not split step 1: 35.61 N in step 1, 22.95 N in steps 2–200) | not recorded | same |
| Live human joints past their limits, same runs: clamps; largest excursion before the clamp / after it / at step ends | 980 clamps on 5 seeds; 0.0096 / 0 / 0 rad | (upstream clamps the same way) | same |
| Reset transient on the 53 resets of seeds 0–999 that start touching, 200 random steps each | reset state up to 310.1 N (seed 831); first substep up to 310.9 N; substeps 2–5 of step 1 up to 176.6 N; state after step 1 at most 0.61 N; substeps of steps 2–200 at most 21.36 N; step ends at most 9.51 N; 0 over 1000 N (run 3: 299.5 / 300.3 / 180.8 / 0.58 / 12.51 / 14.67 N) | not recorded | probe `reset_transient.csv` |
| Live human joints, seeds 0–999, 200 random steps each: seeds past a limit after a substep; before the clamp, largest excursion | 0 (before run 4, with soft limits only: 64, 17 of them more than 0.02 rad at a step end); 0.021 rad (seed 610) | (upstream clamps the same way) | probe `joint_limits_summary.txt` |
| Unstable episodes, same runs; fastest joint | 0; 2.26 rad/s (any joint; run 2: 5.77) | n/a | `checks/forces_summary.txt` |
| Initial pose, seeds 0–999 | IK reached 875; moving links and tool ≥ 0.084 m from the person; whole robot ≥ 5 cm on 900, closer without contact on 47, touching on 53 (difference 8); mean reset 0.439 s (0.965 s on the 100 within 5 cm) | not run | `checks/resets_summary.txt`, `resets.csv` |
| Steps/s, one process, random actions incl. resets | 360.0 (run 3: 382.0; run 2: 430.7, with shorter resets, 0.336 s mean). Run 4 shared the machine with card #81's runs (`checks/load.txt`); the cause of the gaps was not measured separately | n/a | `checks/speed.txt` |
| PPO 50k steps, 4 workers (`configs/ppo_scratchitch_jaco_mujoco.yaml`, as card #67) | 53,248 steps in 259.2 s (205.4 /s); eval 5 episodes mean −50.23 (run 3: 253.7 s, 209.9 /s, −46.05; run 2: 238.4 s, 223.4 /s, −39.46); uncontrolled load (card #81's runs on the same machine in run 4) | n/a | `ppo/episode_summary.txt` |
| Tests against card #84's files (`test_upstream_reference.py`): 8 parity tests, 1 regression bound (arm response), 1 checksum test of the bundled copies | 10 passed | | `checks/pytest-all.txt` |

The force numbers are not a calibration: both simulators use their own contact models
and friction (difference 1: MuJoCo's soft contacts, and pair friction 1.0 against upstream's
0.25) and the random streams differ. They show that on upstream physics the port's forces
are of upstream's order (card #67's fork physics reached 4326 N).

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
action's servo targets, so the two differ (seed 0: 38.46 N in the reset state, 38.36 N in
the first substep of the force bound's first random action; with a zero action the first
substep's force equals the reset state's, which a test checks; run 3, before the joint
clamp: 35.72 and 35.61 N). Codex review 2, finding 2:
run 3 called the reset state's force "the force the first substep applies"; the rows above
now keep the reset state, the first substep and the later substeps apart. Upstream has no
per-substep numbers.

### Reference files for the parity tests

`tests/mujoco/test_upstream_reference.py` (marker `parity`) reads card #84's output folder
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
significant digits in the generated XML), 0.15 rad for the arm response. That last one is a
regression bound, not a parity claim (difference 2).

### Acceptance criteria of the tests

* **Physics settings** (`test_physics_and_model.py`, `test_upstream_physics.py`): step 0.02 s,
  5 substeps, gravity −9.81, `implicitfast`; `gravcomp` 1 on exactly the robot, tool and
  human bodies; compensated bodies drift less than 1e-4 m in 20 steps, uncompensated ones
  fall more than 0.05 m; a free body falls under world gravity.
* **Masses**: URDF masses, `m × fraction`, totals 78.4 / 62.5 kg, tool 0.3 kg.
* **Actuators**: robot `kp/kv = 2.5 s⁻¹`, force limit ±1 N m, no armature; human servos as
  the impairment says (reactive 0.5 s⁻¹ and 1 N m × strength; tremor 2.5 s⁻¹, 1 N m,
  alternating targets); `kv` follows the configuration.
* **Force bound**: 100 seeds × 200 random steps, total force on the person under 1000 N in
  each of three samples, reported apart (`test_force_bound_100_seeds_200_random_steps`). The
  reset state's force: 40.48 N (seed 30). Every physics substep, read through
  `Simulator.on_substep`, which includes the first substep of step 1: 40.48 N. Every
  control-step end: 8.47 N. Steps 2–200 alone peak at 22.95 N. All are run 4 numbers.
* **Initial-pose IK** (card #67's criteria, with difference 8): every reset keeps the moving
  links and tool 5 cm from the person and off the wheelchair; resets with the whole robot
  within 5 cm are exactly the `limits` resets listed in the test (seeds 0, 16, 20, 27, 30 of
  0–39, all touching link 1) and have `limit_scale < 90/128`; the others have no contact
  force. The ranking itself is tested on made-up solutions, and seed 874 (run 2's
  0.4 mm contact) starts contact-free.
* **Joint limits under random actions**: robot: commanded targets within the limits
  exactly, measured angles within 0.02 rad (soft limits). Human (card #85 run 4): the clamp
  holds exactly the 10 live joints at their scaled ranges, sets a joint past a limit back to
  it with velocity 0 and leaves the others alone (`test_clamp_sets_joints_past_a_limit_back_with_zero_velocity`);
  on seeds 152, 0 and 16 under 200 random steps each live joint is within its limits exactly
  after every substep and at every step end, and seed 152 clamps while the robot touches the
  person (`test_live_arm_stays_within_its_limits_under_contact`). With `gravcomp` off on the arm
  and contacts switched off (`limit_scale` 1 and 0.6, 5 s), the hand sinks more than 0.1 m and
  never rises more than 1 cm above its start (`test_clamped_arm_under_gravity_sinks_and_never_rises`;
  with the limit margin set to 0 it fails, +0.73 and +0.59 m).
* **`close()`** and **vec-env seeds**: as card #67.

## 6. Human model plan

* Card #67: capsule human from the reference's numbers, 40 joints in the asset, frozen in
  the task's pose at build time.
* Card #85 (now): masses `m × fraction` with inertia from the shapes; the ScratchItch human
  keeps its 10 right-arm joints live with upstream's reactive or tremor servos and
  `gravcomp`; the other bodies are welded, posed per reset by `SeatedPoser` with upstream's
  clipped seated pose for the drawn `limit_scale`. Two compiled models per task (male,
  female), cached per process and deep-copied per env, so a reset only switches models
  and rewrites the frozen bodies' poses.
* Card #69, full human model: a controllable human (cooperative `*Human` envs), the
  realistic arm-limit model (`arm_limits_model.py`, NumPy) as a check on the arm pose,
  dressing.
* SMPL-X mesh humans (`*Mesh` envs) stay out of scope until the SMPL registration
  question is answered by the owner.

## 7. Not ported, and why

* Other robots (PR2, Baxter, Sawyer, Stretch, Panda), mobile-base TOC placement: card #68.
* Other tasks (Feeding, Drinking: #70; BedBathing, ArmManipulation: #71; Dressing on
  MuJoCo flex: #72); food particles and cloth with them.
* Cooperative `*Human` envs and the controllable human: #69 (SB3 is single-agent anyway).
* Rendering is ported (card #82, `docs/mujoco-rendering.md`); camera observations and depth
  images (the reference's `setup_camera`, `get_camera_image_depth`) are not.
* GPU backends (MJX, Warp): later, behind `core/sim.py`.
* `arm_manipulation` pressure terms of `human_preferences`: with #71.

## 8. Follow-up cards this implies

Existing: #84 reference values from the original Assistive Gym, #85 ScratchItchJaco on the
original physics (this document; in review), #68 robots, #69 human, #70 Feeding/Drinking, #71
BedBathing/ArmManipulation, #72 Dressing, #73 PPO 3 × 1M MuJoCo vs PyBullet, #74
packaging/CI/legacy.
New, filed from card #67 into the inbox:

* Contact-force calibration MuJoCo vs PyBullet: compare force distributions under the
  same random-action protocol over full episodes, choose `solref`/`solimp` and friction
  (upstream's pairs have 0.25, the port's 1.0; difference 1), and decide whether the
  1000 N limit is the right test when contact happens. Done as card #81
  (`docs/mujoco-contact.md`): settings in `core/contact.py`; the 1000 N bound only catches
  blow-ups. Its finding for #102: the port's servos give way under contact (the person's arm
  moves 28–30 mm under a 2 N push, upstream's at most 0.3 mm), and stiffer servos are what
  most lengthens the port's contacts, so #102 should cover the person's servos too.
* Rendering and a viewer for the MuJoCo envs (`rgb_array`, `env_viewer` equivalent).

New, filed from card #85 into the inbox:

* #102, exact emulation of Bullet's position motors in MuJoCo: solve the bounded joint-velocity
  problem of all servos together every step (difference 2), then rerun the arm-response
  parity test with a parity tolerance.
