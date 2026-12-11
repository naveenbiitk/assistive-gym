"""Rendering of the MuJoCo envs (card #82). The suite stays GUI-free:

* ``rgb_array`` runs in a child process with a headless OpenGL backend (``MUJOCO_GL=egl``, else
  ``osmesa``; MuJoCo fixes the backend when it is imported) and is skipped when neither works;
* ``human`` and ``env_viewer`` run against a stub of MuJoCo's passive viewer, so no window opens.
"""
import contextlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import gymnasium as gym

import mujoco
import mujoco.viewer

from assistive_mujoco import env_viewer
from assistive_mujoco.core import render
from assistive_mujoco.envs.scratch_itch_envs import ScratchItchJacoEnv
from conftest import ENV_ID, REPO


def test_render_modes_declared():
    assert ScratchItchJacoEnv.metadata['render_modes'] == ['human', 'rgb_array']
    env = ScratchItchJacoEnv()
    try:
        assert env.render_mode is None
        assert env.metadata['render_fps'] == round(1.0 / env.control_dt) == 10
    finally:
        env.close()
    made = gym.make(ENV_ID)
    assert made.render_mode is None
    made.close()


def test_render_mode_none_warns_and_returns_none(env):
    env.reset(seed=0)
    with pytest.warns(UserWarning, match='render_mode None'):
        assert env.render() is None


def test_bad_render_arguments():
    with pytest.raises(ValueError, match='render_mode'):
        ScratchItchJacoEnv(render_mode='rgb')
    with pytest.raises(ValueError, match='positive'):
        ScratchItchJacoEnv(render_mode='rgb_array', width=0)


def test_glfw_probe_without_display(monkeypatch):
    monkeypatch.delenv('DISPLAY', raising=False)
    monkeypatch.delenv('WAYLAND_DISPLAY', raising=False)
    assert render.probe_gl_backend('glfw') is False
    with pytest.raises(render.RenderingUnavailable, match='needs a display'):
        ScratchItchJacoEnv(render_mode='human')


def test_viewer_check_on_a_display_that_does_not_exist(monkeypatch):
    """The real monitor probe (child process): an X display nobody serves has no monitor, so
    human mode raises at construction instead of the viewer aborting the process."""
    monkeypatch.setenv('DISPLAY', ':4321')
    monkeypatch.delenv('WAYLAND_DISPLAY', raising=False)
    monkeypatch.setattr(render, '_monitor_checked', {})
    with pytest.raises(render.RenderingUnavailable, match='no monitor'):
        ScratchItchJacoEnv(render_mode='human')
    assert render._monitor_checked == {':4321': False}


def test_close_twice_and_render_after_close():
    env = ScratchItchJacoEnv(render_mode='rgb_array')
    env.reset(seed=0)
    env.close()
    env.close()
    with pytest.raises(RuntimeError, match='closed'):
        env.render()


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='GLFW without a display: Linux only')
def test_render_without_gl_raises_with_hint():
    """No headless backend and no display: render() raises RenderingUnavailable with the
    MUJOCO_GL hint (child process, since mujoco fixes its backend on import)."""
    code = ('import assistive_mujoco.core.render as r\n'
            'from assistive_mujoco.envs.scratch_itch_envs import ScratchItchJacoEnv\n'
            'e = ScratchItchJacoEnv(render_mode="rgb_array"); e.reset(seed=0)\n'
            'try:\n'
            '    e.render(); print("RENDERED")\n'
            'except r.RenderingUnavailable as ex:\n'
            '    print("UNAVAILABLE", "MUJOCO_GL=egl" in str(ex))\n'
            'e.close()\n')
    env = {k: v for k, v in os.environ.items() if k not in ('DISPLAY', 'WAYLAND_DISPLAY', 'MUJOCO_GL', 'PYOPENGL_PLATFORM')}
    env['PYTHONPATH'] = REPO
    res = subprocess.run([sys.executable, '-c', code], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-3000:]
    assert res.stdout.strip().splitlines()[-1] == 'UNAVAILABLE True'


# ---------------------------------------------------------------------- rgb_array (child process)

@pytest.fixture(scope='module')
def gl_backend():
    backend = render.first_offscreen_backend()
    if backend is None:
        pytest.skip('no headless OpenGL backend (EGL or OSMesa) renders on this machine')
    return backend


_CHILD = r'''
import gc, json, sys, weakref
import numpy as np
import gymnasium as gym
import assistive_mujoco  # noqa: F401
from assistive_mujoco.core import render

out = {}
env = gym.make(sys.argv[1], render_mode='rgb_array', width=160, height=120)
plain = gym.make(sys.argv[1])
out['render_mode'] = env.render_mode
rng = np.random.default_rng(0)
actions = rng.uniform(-1, 1, size=(5, 7)).astype(np.float32)
obs_r, info = env.reset(seed=0)
obs_p, _ = plain.reset(seed=0)
frames = [env.render()]
same_obs = [bool(np.array_equal(obs_r, obs_p))]
for a in actions:
    obs_r, rew_r = env.step(a)[:2]
    obs_p, rew_p = plain.step(a)[:2]
    same_obs.append(bool(np.array_equal(obs_r, obs_p)) and rew_r == rew_p)
    frames.append(env.render())
out['gender_first'] = info['gender']
out['shapes'] = [list(f.shape) for f in frames]
out['dtypes'] = [str(f.dtype) for f in frames]
out['std_first'] = float(frames[0].std())
diff = lambda x, y: np.abs(x.astype(int) - y.astype(int)).max(axis=2)
out['pixels_changed_after_steps'] = int((diff(frames[0], frames[-1]) > 10).sum())
out['same_obs_as_no_render'] = same_obs
out['repeat_max_diff'] = int(diff(env.render(), frames[-1]).max())
_, info2 = env.reset(seed=2)
f2 = env.render()
out['gender_second'] = info2['gender']
out['shape_second'] = list(f2.shape)
u = env.unwrapped
out['renderers'] = len(u._frames._renderers)
refs = [weakref.ref(s.model) for s in u._sims.values()]
env.close()
plain.close()
gc.collect()
out['models_freed'] = all(r() is None for r in refs)
big = gym.make(sys.argv[1], render_mode='rgb_array', width=800, height=600)  # above the default 640 x 480 buffer
big.reset(seed=0)
out['shape_big'] = list(big.render().shape)
# no close(): the atexit hook must free it before mujoco terminates EGL (stderr checked)
print(json.dumps(out))
'''


def test_rgb_array_frame(gl_backend):
    """``render_mode='rgb_array'`` returns (H, W, 3) uint8 frames of the current state, for both
    genders' models, without changing the simulation, and close() frees the renderers' models."""
    env = dict(os.environ, MUJOCO_GL=gl_backend, PYOPENGL_PLATFORM=gl_backend, PYTHONPATH=REPO)
    res = subprocess.run([sys.executable, '-c', _CHILD, ENV_ID], cwd=REPO, env=env, capture_output=True,
                         text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-3000:]
    assert 'Traceback' not in res.stderr and 'EGLError' not in res.stderr, res.stderr[-3000:]
    out = json.loads(res.stdout.strip().splitlines()[-1])
    assert out['render_mode'] == 'rgb_array'
    assert out['shapes'] == [[120, 160, 3]] * 6 and set(out['dtypes']) == {'uint8'}
    assert out['std_first'] > 1.0                       # not a blank frame
    assert out['pixels_changed_after_steps'] > 50       # the frame follows the state
    # rendering the same state twice: equal up to GPU rasterisation noise (on the jetson's
    # EGL, at most 1 intensity level, in tens to a few hundred pixels; card #82 log)
    assert out['repeat_max_diff'] <= 2
    assert all(out['same_obs_as_no_render'])            # same observations and rewards: physics untouched
    assert (out['gender_first'], out['gender_second']) == ('female', 'male')
    assert out['shape_second'] == [120, 160, 3] and out['renderers'] == 2
    assert out['models_freed']
    assert out['shape_big'] == [600, 800, 3]


def test_record_video_tool(gl_backend, tmp_path):
    """tools/record_mujoco_video.py with random actions: GIF of reset + 200 frames, CSV of 200
    steps, JSON summary; refuses to overwrite."""
    from PIL import Image
    env = dict(os.environ, MUJOCO_GL=gl_backend, PYOPENGL_PLATFORM=gl_backend)
    out = tmp_path / 'ep.gif'
    cmd = [sys.executable, os.path.join(REPO, 'tools', 'record_mujoco_video.py'), '--seed', '0',
           '--width', '96', '--height', '64', '--out', str(out)]
    res = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stderr[-3000:]
    assert 'Traceback' not in res.stderr, res.stderr[-3000:]
    with Image.open(out) as im:
        assert (im.n_frames, im.size, im.info['duration']) == (201, (96, 64), 100)
    rows = (tmp_path / 'ep.csv').read_text().strip().splitlines()
    assert rows[0] == 'episode,seed,step,reward,total_force_on_human,task_success' and len(rows) == 201
    meta = json.loads((tmp_path / 'ep.json').read_text())
    assert meta['algo'] == 'random' and meta['frames'] == 201 and meta['fps'] == 10
    assert len(meta['results']) == 1 and meta['results'][0]['steps'] == 200
    again = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
    assert again.returncode == 2 and 'exists' in again.stderr


# ---------------------------------------------------------------------- human (stub viewer)

class _FakeHandle:
    def __init__(self, model, data, log):
        self.model, self.data, self.log = model, data, log
        self.cam = mujoco.MjvCamera()
        self.running = True
        self.syncs = 0
        self.closed = False

    def is_running(self):
        return self.running and not self.closed

    def lock(self):
        return contextlib.nullcontext()

    def sync(self):
        assert self.is_running()
        self.syncs += 1
        self.log.append(('sync', self.model))

    def close(self):
        self.closed = True


@pytest.fixture
def fake_viewer(monkeypatch):
    """Replaces MuJoCo's passive viewer with a recorder, skips the monitor check and the
    real-time sleep; returns the list of launched handles and the requested sleeps."""
    handles, sleeps, log = [], [], []

    def launch_passive(model, data, **kwargs):
        assert kwargs == {'show_left_ui': False, 'show_right_ui': False}
        handle = _FakeHandle(model, data, log)
        handles.append(handle)
        return handle

    monkeypatch.setattr(mujoco.viewer, 'launch_passive', launch_passive)
    monkeypatch.setattr(render, 'check_viewer_display', lambda *a, **k: None)
    monkeypatch.setattr(render.time, 'sleep', sleeps.append)
    return handles, sleeps


def test_human_mode_syncs_viewer(fake_viewer):
    handles, sleeps = fake_viewer
    env = ScratchItchJacoEnv(render_mode='human')
    try:
        env.reset(seed=0)                            # female
        assert len(handles) == 1 and handles[0].syncs == 1
        h = handles[0]
        assert h.model is env.sim.model and h.data is env.sim.data
        assert (h.cam.azimuth, h.cam.elevation, h.cam.distance) == (65.0, -45.0, 1.75)
        np.testing.assert_allclose(h.cam.lookat, (-0.2, 0.0, 0.4))
        assert env.render() is None
        for a in np.zeros((3, 7)):
            env.step(a)
        assert h.syncs == 5
        assert sleeps and all(0 < s <= env.control_dt for s in sleeps)
        h.cam.azimuth = 100.0                        # the user turns the camera
        env.reset(seed=2)                            # male: another model, so a new window
        assert h.closed and len(handles) == 2
        assert env._viewer in render._LIVE          # closed at exit if the user never calls close()
        h2 = handles[1]
        assert h2.model is env.sim.model and h2.model is not h.model and h2.syncs == 1
        assert h2.cam.azimuth == 100.0               # camera kept across the switch
        h2.running = False                           # the user closes the window
        env.step(np.zeros(7))
        assert env.viewer_closed and len(handles) == 2 and h2.syncs == 1
        env.step(np.zeros(7))
        assert len(handles) == 2                     # not reopened
    finally:
        env.close()
    assert all(h.closed for h in handles)


def test_env_viewer_plays_episodes(fake_viewer, capsys):
    handles, _ = fake_viewer
    assert env_viewer.viewer(ENV_ID, seed=0, episodes=1) == 1
    assert len(handles) == 1 and handles[0].syncs == 1 + 200 and handles[0].closed
    printed = capsys.readouterr().out
    assert 'Observation size: (30,) Action size: (7,)' in printed


def test_env_viewer_stops_when_window_closed(fake_viewer, capsys):
    handles, _ = fake_viewer
    env = env_viewer.make_env(ENV_ID)
    real_step = env.unwrapped.step
    calls = []

    def step(action):
        calls.append(1)
        if len(calls) == 10:
            handles[-1].running = False
        return real_step(action)

    env.unwrapped.step = step
    assert env_viewer.viewer(ENV_ID, seed=0, episodes=None, env=env) == 0
    assert 'Viewer window closed.' in capsys.readouterr().out
    assert len(calls) == 10 and handles[-1].closed


def test_viewer_close_waits_for_the_window_thread(monkeypatch):
    """``handle.close()`` only asks MuJoCo's viewer thread to stop. The viewer must wait for it:
    on a real display the process aborted at exit, inside GLFW, when the interpreter ran
    mujoco's ``glfw.terminate`` while that thread was still destroying the window (card #106)."""
    import threading
    stop, destroyed = threading.Event(), threading.Event()

    class Handle(_FakeHandle):
        def close(self):
            super().close()
            stop.set()

    def window_thread():
        stop.wait(30)
        threading.Event().wait(0.3)  # the window takes a moment to go away
        destroyed.set()

    def launch_passive(model, data, **kwargs):
        threading.Thread(target=window_thread, daemon=True).start()
        return Handle(model, data, [])

    monkeypatch.setattr(mujoco.viewer, 'launch_passive', launch_passive)
    monkeypatch.setattr(render, 'check_viewer_display', lambda *a, **k: None)
    viewer = render.InteractiveViewer(period=0.0)
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size="0.1"/></worldbody></mujoco>')
    assert viewer.sync(model, mujoco.MjData(model))
    assert not destroyed.is_set()
    viewer.close()
    assert destroyed.is_set(), 'close() returned before the window thread had finished'
    viewer.close()  # idempotent
