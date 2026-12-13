"""Render the pictures shown in the README (``docs/images/``).

    MUJOCO_GL=egl python tools/render_readme_images.py [--out docs/images] [--only tasks robots clip]

Writes three files:

* ``tasks.jpg``: the six tasks, one robot each, at the state ``reset(seed)`` returns;
* ``robots.jpg``: the six robots in ScratchItch, at reset;
* ``random_actions.gif``: Feeding, Drinking and Dressing side by side for 10 s under random
  actions (no trained policy is involved).

These are pictures for a reader, not a record of the reference's view: the camera is closer and
lower than the reference's GUI camera that ``env.render()`` uses (``core/render.py``), the field of
view is 45 deg instead of 90, and MuJoCo's headlight is turned up. Only ``model.vis`` and the
camera are changed; nothing is stepped differently. The seeds and the camera of every picture are
in the tables below.

Run from the fork root. Fonts: DejaVu Sans if Pillow finds it, else Pillow's built-in font.
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import gymnasium as gym  # noqa: E402

import assistive_mujoco  # noqa: E402,F401
from assistive_mujoco.core.render import FrameRenderer  # noqa: E402

FOVY = 45.0
HEADLIGHT_AMBIENT = 0.2
HEADLIGHT_DIFFUSE = 0.3

SEATED = dict(lookat=(-0.1, -0.1, 0.75), distance=3.0, azimuth=110.0, elevation=-35.0)
CLOSE = dict(lookat=(-0.1, -0.15, 0.85), distance=2.3, azimuth=110.0, elevation=-30.0)
BED = dict(lookat=(0.0, 0.0, 0.75), distance=3.2, azimuth=150.0, elevation=-32.0)

# (env, label, seed, camera)
TASKS = [
    ('ScratchItchJaco', 'ScratchItch · Jaco', 1, SEATED),
    ('BedBathingPR2', 'BedBathing · PR2', 1, BED),
    ('FeedingBaxter', 'Feeding · Baxter', 1, SEATED),
    ('DrinkingPanda', 'Drinking · Panda', 1, SEATED),
    ('DressingStretch', 'Dressing · Stretch', 1, SEATED),
    ('ArmManipulationSawyer', 'ArmManipulation · Sawyer', 1, BED),
]

ROBOTS = [('ScratchItch%s' % r, r, 1, SEATED) for r in ('Jaco', 'PR2', 'Baxter', 'Sawyer', 'Stretch', 'Panda')]

CLIP = [
    ('FeedingSawyer', 'Feeding · Sawyer', 3, CLOSE),
    ('DrinkingJaco', 'Drinking · Jaco', 3, CLOSE),
    ('DressingPanda', 'Dressing · Panda', 3, CLOSE),
]
CLIP_STEPS = 100  # 10 s at the envs' 10 Hz control rate


def _font(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()


def _label(frame, text, size):
    """The frame with ``text`` on a dark strip along its lower edge."""
    im = Image.fromarray(frame).convert('RGB')
    w, h = im.size
    strip = int(size * 1.9)
    draw = ImageDraw.Draw(im, 'RGBA')
    draw.rectangle([0, h - strip, w, h], fill=(20, 20, 20, 190))
    draw.text((int(size * 0.7), h - strip + int(size * 0.35)), text, fill=(255, 255, 255, 255), font=_font(size))
    return np.asarray(im)


class Shot:
    """One env with its own offscreen renderer and a reader-friendly camera."""

    def __init__(self, env_name, seed, camera, width, height):
        self.env = gym.make('assistive_mujoco/%s-v0' % env_name)
        self.env.reset(seed=seed)
        self.env.action_space.seed(seed)
        self.frames = FrameRenderer(width, height)
        cam = self.frames.camera
        cam.lookat[:] = camera['lookat']
        cam.distance, cam.azimuth, cam.elevation = camera['distance'], camera['azimuth'], camera['elevation']
        self._styled = None

    def frame(self):
        sim = self.env.unwrapped.sim
        if self._styled is not sim.model:
            self.frames.render(sim.model, sim.data)  # makes the renderer, which sets the reference's 90 deg
            sim.model.vis.global_.fovy = FOVY
            sim.model.vis.headlight.ambient[:] = HEADLIGHT_AMBIENT
            sim.model.vis.headlight.diffuse[:] = HEADLIGHT_DIFFUSE
            self._styled = sim.model
        return self.frames.render(sim.model, sim.data).copy()

    def close(self):
        self.frames.close()
        self.env.close()


def _grid(tiles, columns):
    rows = [np.concatenate(tiles[i:i + columns], axis=1) for i in range(0, len(tiles), columns)]
    return np.concatenate(rows, axis=0)


def stills(entries, path, width, height, columns, font):
    tiles = []
    for env_name, label, seed, camera in entries:
        shot = Shot(env_name, seed, camera, width, height)
        tiles.append(_label(shot.frame(), label, font))
        shot.close()
    Image.fromarray(_grid(tiles, columns)).save(path, quality=88, optimize=True)
    print('wrote %s (%d tiles)' % (path, len(tiles)))


def clip(entries, path, width, height, steps, font):
    shots = [Shot(env_name, seed, camera, width, height) for env_name, _, seed, camera in entries]
    frames = []
    for step in range(steps + 1):
        tiles = [_label(shot.frame(), label, font) for shot, (_, label, _, _) in zip(shots, entries)]
        frames.append(Image.fromarray(_grid(tiles, len(tiles))))
        if step < steps:
            for shot in shots:
                _, _, terminated, truncated, _ = shot.env.step(shot.env.action_space.sample())
                if terminated or truncated:
                    raise RuntimeError('episode ended inside the clip; shorten CLIP_STEPS')
    fps = shots[0].env.unwrapped.metadata['render_fps']
    for shot in shots:
        shot.close()
    # one shared 128-colour palette keeps the file small and stops colours flickering between frames
    palette = frames[len(frames) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    quantized = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    quantized[0].save(path, save_all=True, append_images=quantized[1:], duration=int(round(1000 / fps)),
                      loop=0, optimize=False)
    print('wrote %s (%d frames at %d fps)' % (path, len(frames), fps))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--out', default=os.path.join(REPO, 'docs', 'images'))
    p.add_argument('--only', nargs='+', choices=('tasks', 'robots', 'clip'), default=('tasks', 'robots', 'clip'))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if 'tasks' in args.only:
        stills(TASKS, os.path.join(args.out, 'tasks.jpg'), 640, 480, columns=3, font=22)
    if 'robots' in args.only:
        stills(ROBOTS, os.path.join(args.out, 'robots.jpg'), 640, 480, columns=3, font=22)
    if 'clip' in args.only:
        clip(CLIP, os.path.join(args.out, 'random_actions.gif'), 320, 240, CLIP_STEPS, font=13)


if __name__ == '__main__':
    main()
