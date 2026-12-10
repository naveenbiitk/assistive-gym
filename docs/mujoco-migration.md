# Moving Assistive Gym from PyBullet to MuJoCo

Card #67 (research hub `naveenbiitk/research-hub`), first migration step. Owner decision of
2026-12-09: the project moves to MuJoCo. The PyBullet package `assistive_gym/` stays
untouched as the reference until parity is shown; the port lives beside it in
`assistive_mujoco/`. Task definitions stay Assistive Gym's, so results stay comparable.

Physics: this card ports the fork's ScratchItchJaco (servo force 200, frozen mass-0 human,
the fork's observation tool link). The owner decided on 2026-12-09 (card #78) that the port
will reproduce the original Assistive Gym physics instead; that switch is card #85, with
reference values from card #84.

Fixed choices: the official `mujoco` Python bindings on CPU (3.17.0 on the jetson,
cp310 aarch64 wheel), Gymnasium 1.x, Stable-Baselines3. No JAX, MJX or Warp yet; the
simulator sits behind one small wrapper (`core/sim.py`) so a GPU backend can be added.

## 1. Package layout and module map

```
assistive_mujoco/
  __init__.py          registers assistive_mujoco/ScratchItchJaco-v0
  config.ini           task weights (copied; a test fails if they drift from assistive_gym/config.ini)
  core/sim.py          Simulator: the only code that steps MuJoCo; owns timestep, gravity, substeps
  core/scene.py        MjSpec scene building: load generated assets, attach, freeze poses, excludes
  core/ik.py           damped-least-squares IK for a site, random restarts
  core/transforms.py   quaternion and Euler helpers (PyBullet conventions where the reference uses them)
  core/render.py       rgb_array frames (mujoco.Renderer) and the human-mode passive viewer; the reference's camera
  robots/jaco.py       Jaco constants (copied), servo settings, add_to_scene
  human/params.py      body dimensions and joint table of the capsule human (copied numbers)
  human/builder.py     capsule human as an MjSpec (with joints)
  human/human.py       attach the human and freeze a pose
  tools/scratcher.py   the scratch tool, welded to the end effector
  tasks/base.py        AssistiveMujocoEnv: seeding, take_step, human_preferences, close
  tasks/scratch_itch.py ScratchItchEnv, ScratchItchJacoEnv
  env_viewer.py        python -m assistive_mujoco.env_viewer: random actions in the viewer (assistive_gym/env_viewer.py)
  assets/build.py      generates every MJCF and mesh under assets/ from the PyBullet assets
  assets/<jaco|wheelchair|scratcher|human>/  generated, committed, never edited by hand
  training/            notes and config lookup; training itself runs through assistive_gym/train_sb3.py
tests/mujoco/          pytest suite (parity tests marked `parity`, skipped without pybullet)
tools/card67_mujoco_checks.py  numbers for the card #67 experiment note
tools/record_mujoco_video.py   GIF of a policy or random actions through render_mode='rgb_array' (card #82)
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
| World and settings | `p.connect(DIRECT)`, `resetSimulation`, `setTimeStep(0.02)`, `setGravity` on every reset | one compiled `MjModel` per (task, gender), deep-copied per env; `Simulator.reset` = `mj_resetData` + `apply_settings` (timestep, gravity) + `mj_forward`; `Simulator.step` checks the settings every step and raises if they changed |
| Loading bodies | `loadURDF`, `createMultiBody` at reset | `MjSpec` composition once per model (`core/scene.py`), generated MJCF only |
| Stepping | `stepSimulation` × `frame_skip` (5 × 0.02 s) | `mj_step` × 20 (0.005 s), then `mj_forward` so poses, velocities, contacts and contact forces belong to the new state |
| Joint control | `setJointMotorControlArray(POSITION_CONTROL, positionGains=0.1, forces=200)` | position actuator per arm joint: `kp = 5 kv`, `kv = 150`, force limit ±200 N m, gravity compensation on arm bodies, 0.1 kg m² armature (section 4) |
| Reading joints | `getJointStates` | `data.qpos[qposadr]` |
| Setting joints | `resetJointState` | write `data.qpos`, then `mj_kinematics`/`mj_forward` |
| Link pose | `getLinkState(...)[4:6]` (link frame), `[0:2]` (COM frame) | `data.xpos`, `data.xquat` (body frame = URDF link frame); `data.xipos` for the COM; sites for named points |
| Base pose | `getBasePositionAndOrientation` | fixed bodies are placed at build time; `data.xpos[root]` |
| Velocity of a link | `getLinkState(computeLinkVelocity=True)[6]` | `mj_objectVelocity(mjOBJ_SITE, ...)` on the end-effector site |
| Contacts and forces | `getContactPoints(bodyA, bodyB)`: normal force `[9]`, position on B `[6]` | `data.contact[i]` with `geom1/geom2`, `contact.pos` (midpoint between the surfaces), normal force = first component of `mj_contactForce` (`Simulator.contacts`) |
| Distance queries | `getClosestPoints(distance=d)` | `mj_geomDistance(..., distmax=d)` over geom sets (`Simulator.min_distance`) |
| Collision filtering | `setCollisionFilterPair` | `<exclude>` body pairs (`scene.exclude_contacts`); bodies welded together never collide in MuJoCo |
| Static bodies | mass 0 | bodies without joints (welded to the world); a frozen human is static geometry |
| Making a pose static | set joint angles, mass 0 on every link | `scene.freeze_joints`: compile, set the angles, take MuJoCo's own forward kinematics, write the parent-relative poses, delete the joints |
| Fixed attachment (tool in gripper) | `createConstraint(JOINT_FIXED)`, `maxForce=500` | child body of the end effector (exactly rigid) |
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
  (PyBullet base), shaft cylinder and tip sphere (links 0 and 1), site `tool_tip`
  (link 1's frame).
* **Capsule human** (`human/human_{male,female}.xml`): built from `human/params.py`,
  which holds the numbers of `human_creation.py` (50th-percentile male 78.4 kg and female
  62.5 kg, `radius_scale = height_scale = 1`). PyBullet needs one link per joint (42
  links, 23 of them massless helpers); MuJoCo bodies carry several joints, so the model has
  the 19 links with a shape and all 40 hinge joints, with joint anchors placed so every
  body frame equals the matching reference link frame (`params.LINK_ALIASES` maps the
  reference names, e.g. `right_shoulder` → `right_upperarm`). Head: the VHACD mesh split
  into convex parts (8 male, 9 female), scale 0.89.

Provenance: all source assets come from the fork's `assistive_gym/envs/assets/`
(Assistive Gym, MIT). The Jaco description was generated from Kinova's
`j2s7s300_standalone.xacro` (named in the URDF header; its licence was not checked on
this card). Assistax's MJCF assets and MuJoCo Menagerie were not used.

## 4. ScratchItchJaco: what is the same and what differs

Same as the reference (`assistive_gym/envs/scratch_itch.py`, `env.py`, `agents/jaco.py`):

* Observation, 30 float32 values in the robot base frame: tool (handle) position, tool
  orientation `(x, y, z, w)`, tool minus target, target, 7 joint angles wrapped to
  [−π, π], right shoulder, elbow and wrist positions, total contact force on the tool.
* Action, 7 values in [−1, 1]: clipped, × 0.05, added 5 times to the measured joint
  angles (a joint whose next increment would cross a limit stops at the limit), sent as
  joint targets. Up to 0.25 rad per step.
* Reward: `−|target − tool tip|` (× 1.0) `− |action|` (× 0.01, unclipped action as in the
  reference) `+ 5` for a scratch (contact of shaft or tip within 2.5 cm of the target,
  moved more than 1 cm since the last scratch, under 10 N) `+` human preferences
  (`−0.25 |v_ee| − 0.01 (F_human − F_target) − 0.05 F_target if F_target ≥ 10 N`). Weights
  from `config.ini`. `info` keeps the reference's keys (`total_force_on_human`,
  `task_success` against the threshold 25, lengths) and adds `reward_terms`.
* Episode: 200 steps, ended by `truncated`; never `terminated`. Registered with
  `max_episode_steps=200` like the reference.
* Reset: the random draws before the IK are the reference's, in its order (floor friction,
  gender, impairment, impairment parameters, skin tone), so a seed gives the same gender
  and the same end-effector target `(-0.6, 0, 0.8) ± 5 cm` in both simulators. Seated
  pose `SITTING_POSE` (hips −1.57, knees 1.4, right shoulder 0.5, elbows −1.57 rad, all
  else 0), human at `(0, 0.03, 0.89 | 0.86)`, wheelchair at `(0, 0, 0.06)`, robot base at
  `(−0.35, −0.3, 0.36)` with yaw −π/2, tool offset `(0, 0, 0.02)` and rpy `(0, −π/2, 0)` on
  link 8, gripper at 1 rad, target on the right upper arm or forearm with the
  reference's `point_on_capsule`.

Differences, each a deliberate choice:

1. **Time step.** Same 0.1 s control period, as 20 × 0.005 s instead of 5 × 0.02 s;
   integrator `implicitfast`. 0.02 s is too coarse for MuJoCo's soft contacts and the
   arm servo.
2. **Arm servo.** Bullet's position motor is a velocity constraint, `q̇ = 0.1 (q* − q)/0.02
   = 5 (q* − q)`, force limit 200, no steady-state error. MuJoCo: position actuator with
   `kp/kv = 5 s⁻¹` (same rate), `kv = 150` (so `kp = 750`), force limit ±200 N m, gravity
   compensation on the arm bodies (no sag), 0.1 kg m² armature on each arm joint.
   * The armature is not in the URDF. Without it the light wrist links (principal inertias
     9.3 × 10⁻⁵ to 5.8 × 10⁻⁴ kg m² for links 6 and 7, `assets/jaco/jaco.xml` from the
     URDF) and the force-limited servo are unstable: 3 of 5 random-action episodes
     hit MuJoCo's QACC divergence within 1.3 s (`servo_armature0.txt`).
   * `kv` is set so that the largest target step of one control step (0.25 rad) asks for
     750 × 0.25 = 187.5 N m, under the 200 N m limit. Response of each joint alone to a
     0.25 rad step (`servo_step.csv`): with `kv = 150` all seven joints reach 38.8–39.6 % of
     the step after 0.1 s (PyBullet's first-order motor: 1 − e^{−0.5} = 39.3 %) and never
     reach the force limit; with `kv = 200` joints 3–7 saturate for 4–20 of the 20 substeps,
     overshoot (peak speed up to 7.9 × the first-order value) and reach 51.5–72.0 %.
   * Against PyBullet, from the same start and with the same constant action, the joint
     angles agree within 0.011 rad over the first four control steps (`servo.csv`). From
     step 5 the MuJoCo arm touches the human (the PyBullet side of that check loads the arm
     alone) and the two diverge.
3. **Gripper.** Fingers frozen at the task's opening (1 rad) as static geometry; the
   reference holds them with 500 N motors. The tool never touches them (excluded pairs,
   as in the reference).
4. **Tool.** A child body of the end effector: exactly rigid. The reference uses a
   fixed constraint limited to 500 N, and the URDF's handle inertia of 1 kg m² (not
   physical for a 0.1 kg, 5 cm box); the port uses the box's own inertia.
5. **Human.** Static geometry (joints frozen and removed). The reference makes the
   human static with mass-0 links and, since card #44, sends it no motor commands; the
   sampled impairment has no effect in either. Masses and inertias are defined (COM at
   the link frame, as in the reference) but unused while frozen.
6. **Contacts.** MuJoCo soft contacts with default `solref`/`solimp`. How many contact
   points each engine reports per pair of shapes was not compared. The contact position
   is MuJoCo's `contact.pos` (between the two surfaces), not the point on the human that
   the reference reads. Forces are read after the control step at the final state
   (`mj_forward`); the reference calls `getContactPoints` after its last `stepSimulation`
   (`agent.py` `get_contact_points`). Per-contact numbers therefore differ; the totals
   are compared in section 5.
7. **IK.** Damped least squares with active-set joint limits, rotation error weighted ½
   (the success test compares quaternions, about half the angle), starts drawn over each
   joint's range, at most 100 restarts (reference: PyBullet's IK, 1000 restarts × 3
   attempts, `env.py` `init_robot_pose`; from the 11th restart it draws each IK limit
   between 0 and the joint limit, `robot.py` `ik_random_restarts` and `agent.py` `ik`;
   not ported). Same success test (1 cm and `|q* − q| < 0.01`) and same clearance (robot and
   tool ≥ 5 cm from the human, not touching the wheelchair). When no start succeeds the
   port keeps the closest pose that respects the clearance; the reference keeps the
   closest pose even if it touches the person. If no restart's solution respects the
   clearance, `reset()` raises `InitialPoseError` instead of starting near the person. That
   is not expected to happen: on each of the 125 unreached targets of seeds 0–999, 98–100 of
   100 restart solutions respected the clearance, and the fix changed none of those 1000
   resets (card #67 run 4, `card67-run4/ik_summary.txt`). Some targets are out of
   reach in both simulators (seeds 11, 28, 34 of 0–39 fail in both).
8. **Random draws after the IK** differ (the IK consumes different numbers), so for the
   same seed the target point on the arm differs between the simulators.
9. **Observation quaternion sign.** `q` and `−q` are the same rotation; the port's sign
   can differ from PyBullet's for the same pose.
10. **Floor.** A plane at z = 0 instead of a 30 m box; its friction is randomised as in
    the reference (it touches nothing in this task).
11. **Reset info** carries `gender`, `impairment`, `ik_success`, `ik_restarts` (the
    reference returns `{}`).
12. **Rendering (card #82).** `render_mode` is `None` (default), `'rgb_array'` or `'human'`;
    see "Rendering" below. Same camera as the reference's GUI; the scene looks different
    (grey floor without the checker texture, black instead of light-blue sky, MuJoCo's
    lights and shadows), and the window is MuJoCo's viewer, not PyBullet's.

### Rendering (card #82)

```
MUJOCO_GL=egl python -c "import gymnasium as gym, assistive_mujoco; \
  e = gym.make('assistive_mujoco/ScratchItchJaco-v0', render_mode='rgb_array', width=640, height=360); \
  e.reset(seed=0); print(e.render().shape)"                          # (360, 640, 3) uint8
python -m assistive_mujoco.env_viewer --env assistive_mujoco/ScratchItchJaco-v0   # needs a monitor
MUJOCO_GL=egl python tools/record_mujoco_video.py --model runs/<run>/model.zip --seed 100000 --out ep.gif
```

* **`rgb_array`**: `env.render()` returns an `(height, width, 3)` uint8 frame of the current
  state (`width`, `height` are `gym.make` arguments, default 640 x 360). One offscreen
  `mujoco.Renderer` per gender model, made on first use; `close()` frees them. Rendering reads
  model and data only: observations and rewards are the same with and without it (test).
  Rendering the same state twice gives frames that differ by at most 1 intensity level in
  up to about a hundred pixels of a 160 x 120 frame on the jetson's EGL (GPU noise); they are
  not bit for bit equal.
* **OpenGL backend.** MuJoCo picks it from `MUJOCO_GL` when `mujoco` is first imported, so set
  it before Python starts. Headless: `egl` (works on the jetson, NVIDIA EGL) or `osmesa`
  (software; not installed on the jetson); with a display: unset or `glfw`.
  With `MUJOCO_GL` unset and no display, `render()` raises `RenderingUnavailable` with this
  hint. A backend named in `MUJOCO_GL` whose library is missing makes `import mujoco` itself
  fail, before any env exists (`osmesa` on the jetson: `AttributeError ... glGetError`).
* **Camera.** The reference's GUI camera (`AssistiveEnv.reset`: `resetDebugVisualizerCamera(
  distance 1.75, yaw -25, pitch -45, target (-0.2, 0, 0.4))`). Bullet's yaw 0 looks along +y,
  MuJoCo's azimuth 0 along +x, so the free camera has azimuth 65, elevation -45, the same
  distance and target; field of view 90 deg vertical, as the GUI's projection matrix
  (element [5] = 1). Checked against the GUI's own matrices and an image from PyBullet's
  OpenGL renderer with them (hub `experiments/files/2026-12-09-card82-rendering/`).
  `core/render.py` sets `vis.global_.fovy` and the offscreen buffer size on the env's own
  model copy (visual settings only).
* **`human`**: MuJoCo's passive viewer (`mujoco.viewer.launch_passive`, GLFW), drawn by the
  task after every `reset()` and `step()`, paced to real time (`render_fps` = 1 / control
  period = 10). Panels hidden. The env has one model per gender, so the window closes and
  reopens (keeping the camera) when a reset switches gender. Once the user closes it, it
  stays closed (`env.unwrapped.viewer_closed`), and `env_viewer` stops. The viewer needs a
  monitor: with no display, or an X server with no monitor connected (the jetson), the env
  raises `RenderingUnavailable` at `gym.make` instead of the viewer aborting the process
  (a C assertion in GLFW).
* **Tests** (`tests/mujoco/test_render.py`, GUI-free): `rgb_array` frames run in a child
  process with `MUJOCO_GL=egl`, else `osmesa`, and are skipped when neither renders; `human`
  and `env_viewer` run against a stub of the passive viewer.
* Not ported: camera observations for learning, the reference's `setup_camera` /
  `get_camera_image_depth` (depth images), GPU backends.

## 5. Checks against the reference (card #67)

Produced by `tools/card67_mujoco_checks.py` and the test suite on the jetson (Orin Nano,
CPU). The files are in the research hub under
`projects/hri-assistive-sim/experiments/files/2026-12-09-card67-*`; the record is
`experiments/2026-12-09-card67-mujoco-scratchitch-smoke.md`.

| Check | MuJoCo port | PyBullet reference | File |
| --- | --- | --- | --- |
| Jaco link frames, 20 random joint settings | worst 1.0e-7 m, 1.5e-6 rad | (the reference) | `checks/fk.txt` |
| Seated human link frames, male / female | worst 5.6e-8 / 2.4e-8 m, 8.0e-8 rad | (the reference) | `checks/human.txt` |
| Jaco collision boxes, `.dae` vs `.STL` (in PyBullet) | 1.5e-5 m | | `checks/meshes.txt` |
| Same start and action, joint angles after 1–4 steps | within 0.011 rad | | `checks/servo.csv` |
| Initial-pose IK success, seeds 0–39 | 37 / 40 (fails 11, 28, 34) | 36 / 40 (fails 11, 28, 34, 35) | `checks/ik.csv`, `ref_ik_rate_0_40.jsonl` |
| Reset time, seeds 0–39, mean | 0.26 s | 2.86 s | same |
| Peak force on the human, 100 seeds × 10 random steps | max 312 N, 0 seeds over 1000 N | max 0 N, 0 seeds over 1000 N | `checks/forces.csv`, `checks/forces_pybullet.csv` |
| Same, 100 seeds × 200 random steps | max 4326 N, 13 seeds over 1000 N | max 2034 N, 17 seeds over 1000 N | same |
| Same, seeds with any contact on the human / peak tool force | 40 / 1724 N | 46 / 191 N | `checks/forces_summary.txt` |
| Steps/s, one process, random actions incl. resets | 369 | 41.5 | `checks/speed.txt` |
| PPO 50k steps, 4 workers (card #30 config) | 53,248 steps in 273.4 s (195 /s) | 53,248 in 924.5 s (57.6 /s; card #30, before the card #60 fix: dt 1/240, no gravity) | `ppo-smoke/` |

The force numbers are not a parity result: contact parameters were not calibrated on this
card (difference 6), and the forces depend on how hard random actions drive the arm into
the person. Both simulators reach over 1000 N on the human in long random episodes (13 and
17 of 100 seeds; too few to call the rates equal or different). The tool force differs most (peak 1724 N vs 191 N): the port's tool is
rigid, the reference's is held by a fixed constraint limited to 500 N. Whether that
constraint is the reason was not checked; the contact-force calibration card should.

### Acceptance criteria of the tests

Where the card's test list leaves a choice, the suite (`tests/mujoco`) uses these, decided
after the Codex review of card #67:

* **Initial-pose IK.** On seeds 0–39 (40 targets, the same in both simulators: the
  reference's targets were recorded and are equal to the port's to 1e-6 m,
  `card67-run4/ref_ik_targets_0_40.jsonl`) the port must reach every target the PyBullet
  reference reaches, i.e. all but seeds 11, 28, 34 and 35 (36 targets; the port also reaches
  35). Reached means the reference's success test (1 cm, `|q* − q| < 0.01`). Every reset,
  reached or not, keeps 5 cm between robot plus tool and the person, does not touch the
  wheelchair and has no contact force. The IK never returns a pose that fails the clearance
  test (it returns the closest one that passes, or none).
* **Joint limits under random actions.** The commanded joint targets stay within the joint
  limits exactly; the measured joint angles stay within 0.02 rad of them, because MuJoCo's
  joint limits are soft constraints. Largest measured excursion on the test's seeds 0–2 ×
  200 steps: 0.01105 rad.
* **`close()`.** After `close()`, the `MjModel` and `MjData` of every simulator the env
  created are freed (checked with weak references), including the IK solver's references.
* **Vec-env seeds.** The first reset that `learn()` performs, after SB3 has seeded the
  vec env, gives worker `r` of run seed `s` the seed `1000 s + r` (checked through
  `train_sb3.train` for run seeds 1 and 2, and on the observations of forkserver
  `SubprocVecEnv` workers). This needs fork `main` at or after `25d2641` (card #60).

## 6. Human model plan

* Now (card #67): capsule human from the reference's numbers, 40 joints in the asset,
  frozen in the task's pose at build time. Two compiled models per task (male, female),
  cached per process and deep-copied per env, so a reset only switches models.
* Card #69, full human model: keep the joints for tasks with a moving human (cooperative
  `*Human` envs, tremor, dressing); joint limits with `limit_scale` (the builder already
  takes it); realistic arm-limit model (`arm_limits_model.py`, NumPy) as a check on the
  arm pose; masses and inertia checked against the reference's (Bullet computes inertia
  from the shapes; the builder approximates it from bounding boxes); per-body gravity is
  available in MuJoCo (`gravcomp`), so a controllable human need not be massless.
* SMPL-X mesh humans (`*Mesh` envs) stay out of scope until the SMPL registration
  question is answered by the owner.

## 7. Not ported, and why

* Other robots (PR2, Baxter, Sawyer, Stretch, Panda), mobile-base TOC placement: card #68.
* Other tasks (Feeding, Drinking: #70; BedBathing, ArmManipulation: #71; Dressing on
  MuJoCo flex: #72); food particles and cloth with them.
* Cooperative `*Human` envs and the controllable human: #69 (SB3 is single-agent anyway).
* Rendering is ported (card #82, section 4); camera observations and depth images
  (`setup_camera`, `get_camera_image_depth`) are not.
* GPU backends (MJX, Warp): later, behind `core/sim.py`.
* `arm_manipulation` pressure terms of `human_preferences`: with #71.

## 8. Follow-up cards this implies

Existing: #84 reference values from the original Assistive Gym, #85 ScratchItchJaco on the
original physics (next), #68 robots, #69 human, #70 Feeding/Drinking, #71
BedBathing/ArmManipulation, #72 Dressing, #73 PPO 3 × 1M MuJoCo vs PyBullet, #74
packaging/CI/legacy.
New, filed from card #67 into the inbox:

* Contact-force calibration MuJoCo vs PyBullet: compare force distributions under the
  same random-action protocol over full episodes, choose `solref`/`solimp` (and decide
  whether the 1000 N limit is the right test when contact happens).
* Rendering and a viewer for the MuJoCo envs (`rgb_array`, `env_viewer` equivalent): done
  in card #82.
