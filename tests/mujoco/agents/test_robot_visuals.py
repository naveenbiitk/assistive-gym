"""The visual meshes of Baxter, Sawyer, Panda and Stretch change pictures only (card #192).

``tools/import_robot_visuals.py`` took them from MuJoCo Menagerie and robosuite;
``assets/build.py`` adds them as geoms without contact and without mass. These tests remove them
again in memory and require the same model and the same episode, bit for bit, on this machine."""
import json
import os
import re

import numpy as np
import pytest
import gymnasium as gym

import mujoco
import assistive_mujoco  # noqa: F401
from assistive_mujoco.core import scene
from assistive_mujoco.envs import env as env_mod
from assistive_mujoco.envs import human_setups
from assistive_mujoco.envs.agents import robot as robot_mod

DRESSED = ('baxter', 'sawyer', 'panda', 'stretch')
EPISODES = {'baxter': 'BedBathingBaxter', 'sawyer': 'FeedingSawyer', 'panda': 'ScratchItchPanda', 'stretch': 'DrinkingStretch'}
STEPS = 25


VISUAL_NAME = re.compile(r'_visual\d+$')   # build.py's names; the Baxter also has links called *_visual


def _is_visual(g):
    return g.contype == 0 and g.conaffinity == 0


def _added(name):
    return VISUAL_NAME.search(name) is not None


ROBOT_FILES = {'%s/%s.xml' % (r, r) for r in DRESSED}


def _stripped(relpath, load=scene.load_asset_spec):
    """The asset; a dressed robot without its visual geoms (other assets keep theirs)."""
    spec = load(relpath)
    if relpath in ROBOT_FILES:
        for g in [g for g in spec.geoms if _is_visual(g) and _added(g.name)]:
            spec.delete(g)
    return spec


@pytest.mark.parametrize('robot', DRESSED)
def test_visual_geoms_carry_no_contact_and_no_mass(robot):
    with_visuals = scene.load_asset_spec('%s/%s.xml' % (robot, robot))
    visuals = [g for g in with_visuals.geoms if _added(g.name)]
    with open(scene.asset_path(robot, 'visuals.json')) as f:
        meta = json.load(f)
    assert len(visuals) == len(meta['geoms']) > 0
    assert all(_is_visual(g) and g.group == 1 for g in visuals)
    dressed = {g.parent.name for g in visuals} | set(meta.get('hide_collision_bodies', []))
    for g in with_visuals.geoms:
        if not _is_visual(g):   # a collision geom is hidden exactly when its body has a visual
            assert (g.group == 3) == (g.parent.name in dressed), g.name
    a, b = with_visuals.compile(), _stripped('%s/%s.xml' % (robot, robot)).compile()
    for field in ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat', 'body_pos', 'body_quat', 'jnt_range',
                  'dof_damping', 'dof_armature'):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=field)
    colliding = lambda m: [(m.geom(i).name, tuple(m.geom_size[i]), tuple(m.geom_pos[i]), tuple(m.geom_quat[i]))
                           for i in range(m.ngeom) if m.geom_contype[i] or m.geom_conaffinity[i]]
    assert colliding(a) == colliding(b)
    assert a.ngeom - b.ngeom == len(visuals)


@pytest.mark.parametrize('robot', DRESSED)
def test_visual_files_are_there_and_attributed(robot):
    with open(scene.asset_path(robot, 'visuals.json')) as f:
        meta = json.load(f)
    for g in meta['geoms']:
        assert os.path.isfile(scene.asset_path(robot, 'meshes', g['mesh'])), g['mesh']
    assert meta['vertices_written'] == sum(g['vertices'] for g in meta['geoms']) <= 1.5 * meta['vertex_budget']
    assert os.path.getsize(scene.asset_path(robot, 'VISUALS_LICENSE')) > 500
    with open(scene.asset_path(robot, 'VISUALS_SOURCE.md')) as f:
        text = f.read()
    assert meta['commit'] in text and meta['source'] in text


def _episode(name, seed=3):
    env_mod._MODEL_CACHE.clear()
    human_setups.BedSettler._models.clear()
    env = gym.make('assistive_mujoco/%s-v0' % name)
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    observations, rewards = [obs], []
    for _ in range(STEPS):
        obs, reward, *_ = env.step(env.action_space.sample())
        observations.append(obs)
        rewards.append(reward)
    ngeom = env.unwrapped.sim.model.ngeom
    env.close()
    return np.array(observations), np.array(rewards), ngeom


@pytest.mark.parametrize('robot', DRESSED)
def test_episode_is_the_same_without_the_visuals(robot, monkeypatch):
    """Reset and 25 random steps with the visual geoms and with them removed: every observation and
    reward equal, bit for bit. The scene caches are emptied around each build."""
    try:
        obs_a, rew_a, ngeom_a = _episode(EPISODES[robot])
        original = scene.load_asset_spec
        strip = lambda relpath: _stripped(relpath, original)
        monkeypatch.setattr(scene, 'load_asset_spec', strip)
        monkeypatch.setattr(robot_mod, 'load_asset_spec', strip)
        obs_b, rew_b, ngeom_b = _episode(EPISODES[robot])
    finally:
        monkeypatch.undo()
        env_mod._MODEL_CACHE.clear()
        human_setups.BedSettler._models.clear()
    with open(scene.asset_path(robot, 'visuals.json')) as f:
        assert ngeom_a - ngeom_b == len(json.load(f)['geoms'])   # the second run really had none
    np.testing.assert_array_equal(obs_a, obs_b)
    np.testing.assert_array_equal(rew_a, rew_b)


def test_pr2_and_jaco_are_untouched():
    for robot in ('pr2', 'jaco'):
        assert not os.path.exists(scene.asset_path(robot, 'visuals.json'))
    pr2 = mujoco.MjModel.from_xml_path(scene.asset_path('pr2', 'pr2.xml'))
    assert not any(_added(pr2.geom(i).name) for i in range(pr2.ngeom))
