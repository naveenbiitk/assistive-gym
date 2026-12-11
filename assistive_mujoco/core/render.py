"""Rendering of the MuJoCo envs (card #82): offscreen RGB frames and the interactive viewer.

Both read the simulator's model and data and never step physics.

* ``render_mode='rgb_array'``: :class:`FrameRenderer`, ``mujoco.Renderer`` on an offscreen
  OpenGL context. MuJoCo picks the OpenGL backend from ``MUJOCO_GL`` *when ``mujoco`` is
  first imported*: ``egl`` (headless, needs an EGL driver, e.g. NVIDIA), ``osmesa``
  (software) or ``glfw``/unset (needs a display). On a headless machine run with
  ``MUJOCO_GL=egl``. :func:`probe_gl_backend` tests a backend in a child process.
* ``render_mode='human'``: :class:`InteractiveViewer`, MuJoCo's passive viewer
  (``mujoco.viewer.launch_passive``, GLFW, needs a display), synced after every reset and
  step and paced to real time.

Camera: the reference's GUI camera. ``AssistiveEnv.render`` in ``assistive_gym/envs/env.py``
calls ``resetDebugVisualizerCamera(cameraDistance=1.75, cameraYaw=-25, cameraPitch=-45,
cameraTargetPosition=[-0.2, 0, 0.4])``. Bullet's yaw 0 looks along +y and MuJoCo's azimuth 0
along +x, so the same view is azimuth = yaw + 90 = 65 deg, elevation = pitch = -45 deg: the
GUI's view matrix equals ``computeViewMatrixFromYawPitchRoll`` with these values, whose
viewing direction is (0.2988, 0.6409, -0.7071) (card #82 log). The GUI's projection has a
vertical field of view of 90 deg (its ``projectionMatrix[5]`` is 1); the free camera uses
``REFERENCE_FOVY``.
"""
import atexit
import os
import subprocess
import sys
import threading
import time
import weakref
from typing import Optional

import numpy as np
import mujoco

REFERENCE_CAMERA = dict(lookat=(-0.2, 0.0, 0.4), distance=1.75, azimuth=65.0, elevation=-45.0)
REFERENCE_FOVY = 90.0
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 360

RENDER_MODES = ('human', 'rgb_array')


def reference_camera() -> mujoco.MjvCamera:
    """A free camera at the reference's GUI view."""
    cam = mujoco.MjvCamera()
    set_reference_camera(cam)
    return cam


def set_reference_camera(cam: mujoco.MjvCamera):
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = REFERENCE_CAMERA['lookat']
    cam.distance = REFERENCE_CAMERA['distance']
    cam.azimuth = REFERENCE_CAMERA['azimuth']
    cam.elevation = REFERENCE_CAMERA['elevation']


def set_visual_defaults(model: mujoco.MjModel, width: int = 0, height: int = 0):
    """Free-camera field of view and an offscreen buffer of at least ``width`` x ``height``.
    Visual settings only (``model.vis``); physics does not read them. Call it on the env's
    own model copy, never on a shared cached model."""
    model.vis.global_.fovy = REFERENCE_FOVY
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), int(width))
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), int(height))


class RenderingUnavailable(RuntimeError):
    """No OpenGL context could be made for the requested render mode."""


_HINT = ('MuJoCo chooses its OpenGL backend from MUJOCO_GL when mujoco is first imported '
         '(now MUJOCO_GL=%r). Headless: MUJOCO_GL=egl (EGL driver, e.g. NVIDIA) or '
         'MUJOCO_GL=osmesa (software); with a display: leave it unset or use glfw.')


class FrameRenderer:
    """Offscreen RGB frames of a simulator from the reference camera, one ``mujoco.Renderer``
    per model (the env keeps one simulator per gender, each with its own model)."""

    def __init__(self, width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT):
        if int(width) <= 0 or int(height) <= 0:
            raise ValueError('width and height must be positive, got %r x %r' % (width, height))
        self.width = int(width)
        self.height = int(height)
        self.camera = reference_camera()
        self._renderers = {}  # id(model) -> (model, mujoco.Renderer)
        _LIVE.add(self)

    def _renderer(self, model: mujoco.MjModel) -> mujoco.Renderer:
        entry = self._renderers.get(id(model))
        if entry is not None and entry[0] is model:
            return entry[1]
        set_visual_defaults(model, self.width, self.height)
        try:
            renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        except Exception as e:  # mujoco raises FatalError or backend-specific errors
            raise RenderingUnavailable('cannot make an offscreen OpenGL context: %s. %s'
                                       % (e, _HINT % os.environ.get('MUJOCO_GL'))) from e
        self._renderers[id(model)] = (model, renderer)
        _register_exit_hook()
        return renderer

    def render(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        """An ``(height, width, 3)`` uint8 frame of the current state."""
        renderer = self._renderer(model)
        renderer.update_scene(data, camera=self.camera)
        return renderer.render()

    def close(self):
        for _, renderer in self._renderers.values():
            renderer.close()
        self._renderers = {}


# Renderers and viewers the user did not close (no env.close()) are closed at exit while
# OpenGL still works; otherwise mujoco.Renderer.__del__ runs after mujoco's EGL module has
# terminated its display and prints EGLError tracebacks. mujoco registers that eglTerminate with
# atexit when it makes its first context, and atexit runs the last-registered handler first,
# so this hook is registered after the first renderer or viewer exists.
_LIVE = weakref.WeakSet()
_exit_hook = []


def _close_live_renderers():
    for obj in list(_LIVE):
        obj.close()


def _register_exit_hook():
    if not _exit_hook:
        atexit.register(_close_live_renderers)
        _exit_hook.append(True)


class InteractiveViewer:
    """MuJoCo's passive viewer on the env's current simulator.

    ``sync`` opens the window on first use, and closes and reopens it (keeping the camera)
    when the env has switched to the other gender's simulator, whose model differs. It paces
    calls to one per ``period`` seconds of wall time, so an episode plays in real time. When
    the user closes the window it stays closed and ``sync`` returns False. Raises
    :class:`RenderingUnavailable` at construction when GLFW finds no monitor."""

    def __init__(self, period: float, show_ui: bool = False):
        check_viewer_display()  # fail at gym.make, not inside the viewer thread
        self.period = float(period)
        self.show_ui = bool(show_ui)
        self.handle = None
        self.model = None
        self.closed_by_user = False
        self._last = None
        self._camera = reference_camera()
        self._thread = None

    def _launch(self, model, data):
        import mujoco.viewer  # imports GLFW; only needed for the window
        before = set(threading.enumerate())
        try:
            handle = mujoco.viewer.launch_passive(model, data, show_left_ui=self.show_ui,
                                                  show_right_ui=self.show_ui)
        except Exception as e:
            raise RenderingUnavailable('cannot open the MuJoCo viewer (it needs a display): %s' % e) from e
        # launch_passive runs the window in a thread of its own and keeps no reference to it
        self._thread = next((t for t in threading.enumerate() if t not in before), None)
        with handle.lock():
            _copy_camera(self._camera, handle.cam)
        self.handle, self.model = handle, model
        _LIVE.add(self)
        _register_exit_hook()

    def _join(self, timeout: float = 10.0):
        """Wait for the window's thread to finish. ``handle.close()`` only asks it to stop; if
        the process exits (mujoco's ``glfw.terminate`` at exit) or a new window opens while it
        is still destroying the old one, GLFW aborts the process."""
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def _drop(self):
        if self.handle is not None:
            if self.handle.is_running():
                with self.handle.lock():
                    _copy_camera(self.handle.cam, self._camera)
            self.handle.close()
            self._join()
        self.handle = None
        self.model = None

    def sync(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if self.closed_by_user:
            return False
        if self.handle is not None and not self.handle.is_running():
            self.handle.close()  # lets the viewer thread finish; harmless when it has
            self._join()
            self.handle = None
            self.model = None
            self.closed_by_user = True
            return False
        if self.handle is not None and self.model is not model:
            self._drop()
        if self.handle is None:
            self._launch(model, data)
        now = time.perf_counter()
        if self._last is not None and now - self._last < self.period:
            time.sleep(self.period - (now - self._last))
        self.handle.sync()
        self._last = time.perf_counter()
        return True

    @property
    def is_running(self) -> bool:
        return self.handle is not None and self.handle.is_running()

    def close(self):
        self._drop()


_MONITOR_PROBE = ('import sys, glfw\n'
                  'glfw.ERROR_REPORTING = "ignore"\n'
                  'sys.exit(0 if glfw.init() and glfw.get_primary_monitor() else 3)\n')
_monitor_checked = {}


def check_viewer_display(timeout: float = 30.0):
    """Raise :class:`RenderingUnavailable` unless GLFW finds a monitor. MuJoCo's passive viewer
    sizes its window from the primary monitor and aborts the whole process (a C assertion in
    ``glfwGetVideoMode``) when there is none, as on an X server with no monitor connected (the
    jetson, card #82). Tested once per display in a child process, so this process's GLFW
    state is untouched."""
    display = os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')
    if not display:
        raise RenderingUnavailable('render_mode="human" needs a display (DISPLAY is not set); '
                                   'use render_mode="rgb_array" for frames')
    if display not in _monitor_checked:
        try:
            code = subprocess.run([sys.executable, '-c', _MONITOR_PROBE], timeout=timeout,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        except (subprocess.TimeoutExpired, OSError):
            code = None
        _monitor_checked[display] = code == 0
    if not _monitor_checked[display]:
        raise RenderingUnavailable('GLFW finds no monitor on display %r: MuJoCo\'s viewer needs one (an X '
                                   'server without a connected monitor is not enough); use '
                                   'render_mode="rgb_array" for frames' % display)


def _copy_camera(src: mujoco.MjvCamera, dst: mujoco.MjvCamera):
    dst.type = src.type
    dst.lookat[:] = src.lookat
    dst.distance = src.distance
    dst.azimuth = src.azimuth
    dst.elevation = src.elevation


_PROBE = ('import mujoco\n'
          'm = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size=\'0.1\'/></worldbody></mujoco>")\n'
          'd = mujoco.MjData(m)\n'
          'r = mujoco.Renderer(m, 16, 16)\n'
          'r.update_scene(d)\n'
          'f = r.render()\n'
          'assert f.shape == (16, 16, 3)\n'
          'r.close()\n')


def probe_gl_backend(backend: str, timeout: float = 60.0) -> bool:
    """True when an offscreen frame can be rendered with ``MUJOCO_GL=backend``, tested in a
    child process (the backend is fixed once mujoco is imported, and a failing backend can
    abort the process). ``backend='glfw'`` with no display is reported as unavailable
    without trying."""
    if backend == 'glfw' and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        return False
    env = dict(os.environ, MUJOCO_GL=backend)
    if backend in ('egl', 'osmesa'):
        env['PYOPENGL_PLATFORM'] = backend
    try:
        result = subprocess.run([sys.executable, '-c', _PROBE], env=env, timeout=timeout,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (subprocess.TimeoutExpired, OSError):
        return False
    return result.returncode == 0


def first_offscreen_backend(candidates=('egl', 'osmesa')) -> Optional[str]:
    """The first headless backend that renders on this machine, or None."""
    for backend in candidates:
        if probe_gl_backend(backend):
            return backend
    return None
