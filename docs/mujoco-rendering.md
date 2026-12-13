# Rendering the MuJoCo envs (card #82)

How `assistive_mujoco` renders: offscreen frames (`render_mode='rgb_array'`), MuJoCo's
interactive viewer (`render_mode='human'`), `python -m assistive_mujoco.env_viewer`, and
videos of policies (`tools/record_mujoco_video.py`). Code: `assistive_mujoco/core/render.py`,
the rendering section of `assistive_mujoco/envs/env.py`, `assistive_mujoco/env_viewer.py`.
Rendering is not needed for training and is off by default (`render_mode=None`). The
port's other differences from the PyBullet reference are in `docs/mujoco-migration.md`.

## Usage

```
MUJOCO_GL=egl python -c "import gymnasium as gym, assistive_mujoco; \
  e = gym.make('assistive_mujoco/ScratchItchJaco-v0', render_mode='rgb_array', width=640, height=360); \
  e.reset(seed=0); print(e.render().shape)"                          # (360, 640, 3) uint8
python -m assistive_mujoco.env_viewer --env assistive_mujoco/ScratchItchJaco-v0   # needs a monitor
MUJOCO_GL=egl python tools/record_mujoco_video.py --model runs/<run>/model.zip --seed 100000 --out ep.gif
```

`tools/record_mujoco_video.py` writes an animated GIF with Pillow (no ffmpeg needed) at the
env's `render_fps`, so it plays in real time, plus a per-step CSV and a JSON with the
inputs (model SHA-256, fork commit) and per-episode results. Without `--model` the actions
are random.

## Details

* **`rgb_array`**: `env.render()` returns an `(height, width, 3)` uint8 frame of the current
  state (`width`, `height` are `gym.make` arguments, default 640 x 360). One offscreen
  `mujoco.Renderer` per gender model, made on first use; `close()` frees them (renderers and
  viewers never closed are closed at exit, before mujoco terminates EGL). Rendering reads
  model and data only: observations and rewards are the same with and without it (test,
  seed 0, 5 steps).
  Rendering the same state twice gives frames that differ by at most 1 intensity level, in
  tens to a few hundred pixels of a 160 x 120 frame, on the jetson's EGL (GPU noise); they
  are not bit for bit equal (the test allows 2 levels).
* **OpenGL backend.** MuJoCo picks it from `MUJOCO_GL` when `mujoco` is first imported, so set
  it before Python starts. Headless: `egl` (works on the jetson, NVIDIA EGL) or `osmesa`
  (software; not installed on the jetson); with a display: unset or `glfw`.
  With `MUJOCO_GL` unset and no display, `render()` raises `RenderingUnavailable` with this
  hint (test). A backend named in `MUJOCO_GL` whose library is missing makes `import mujoco` itself
  fail, before any env exists (`osmesa` on the jetson: `AttributeError ... glGetError`).
* **Look.** The scene differs from the reference's GUI: grey floor without the checker
  texture, black instead of light-blue sky, MuJoCo's lights and shadows; the window is
  MuJoCo's viewer, not PyBullet's.
  Robots (card #192): the Baxter, Sawyer, Panda and Stretch are drawn with visual meshes from
  MuJoCo Menagerie and robosuite (`tools/import_robot_visuals.py`, `<robot>/visuals.json`, about
  20,000 to 28,000 vertices per robot): geoms in group 1 without contact or mass. Their collision
  geoms are in group 3, which MuJoCo does not draw by default (in the viewer, key `3` shows them).
  The Stretch's are a Stretch 2's on upstream's RE1 links, a few millimetres apart in places. The
  PR2 is drawn by its collision hulls. The fork branch `original-robot-models` is the port before
  these meshes.
* **Camera.** The reference's GUI camera (`AssistiveEnv.reset`: `resetDebugVisualizerCamera(
  distance 1.75, yaw -25, pitch -45, target (-0.2, 0, 0.4))`). Bullet's yaw 0 looks along +y,
  MuJoCo's azimuth 0 along +x, so the free camera has azimuth 65, elevation -45, the same
  distance and target; field of view 90 deg vertical, as the GUI's projection matrix
  (element [5] = 1). Checked against the GUI's own matrices and an image from PyBullet's
  OpenGL renderer with them (research hub,
  `projects/hri-assistive-sim/experiments/files/2026-12-09-card82-rendering/`).
  `core/render.py` sets `vis.global_.fovy` and the offscreen buffer size on the env's own
  model copy (visual settings only).
* **`human`**: MuJoCo's passive viewer (`mujoco.viewer.launch_passive`, GLFW), drawn by the
  task after every `reset()` and `step()`, paced to real time (`render_fps` = 1 / control
  period = 10). Panels hidden. The env has one model per gender, so the window closes and
  reopens (keeping the camera) when a reset switches gender. Once the user closes it, it
  stays closed (`env.unwrapped.viewer_closed`), and `env_viewer` stops. The viewer needs a
  monitor: with no display, or an X server with no monitor connected (the jetson), the env
  raises `RenderingUnavailable` at `gym.make` instead of the viewer aborting the process
  (a C assertion in GLFW). **Not yet seen in a real window:** card #82 ran on the jetson,
  which has no monitor; the human path is tested against a stub of the viewer only.
* **Tests** (`tests/mujoco/core/test_render.py`, GUI-free): `rgb_array` frames run in a child
  process with `MUJOCO_GL=egl`, else `osmesa`, and are skipped when neither renders; `human`
  and `env_viewer` run against a stub of the passive viewer.
* Not ported: camera observations for learning, the reference's `setup_camera` /
  `get_camera_image_depth` (depth images), GPU backends.

