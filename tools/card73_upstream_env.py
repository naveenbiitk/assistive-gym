"""Gymnasium adapter for the original Assistive Gym's ScratchItchJaco-v1 (card #73).

The env is upstream ``fb799c3``, unmodified, on the old ``gym`` API and Zackory's patched pybullet 2.4.8
(venv ``~/venvs/agym-upstream-sb3``; ``assistive_gym`` there is the upstream checkout, not this fork).
Importing this module registers ``Upstream/ScratchItchJaco-v1`` with Gymnasium, so
``assistive_gym/train_sb3.py`` trains it through the same code as the MuJoCo port
(config keys ``env_id`` and ``env_module: card73_upstream_env``). Only the API is adapted:

* ``reset(seed=s)`` calls upstream's ``set_seed(s)`` (``np_random.seed``; card #84), then ``reset()``;
* ``step`` returns upstream's observation, reward and info; its ``done`` (200 control steps) is ``truncated``.
"""
import numpy as np
import gym as old_gym
import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.registration import register, registry

import assistive_gym  # upstream's package (registers the old-gym ids)

ENV_ID = 'Upstream/ScratchItchJaco-v1'


class UpstreamEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, upstream_id='ScratchItchJaco-v1'):
        # unwrapped: old gym's TimeLimit is left out, upstream itself ends the episode at 200 steps
        self.env = old_gym.make('assistive_gym:' + upstream_id).unwrapped
        a, o = self.env.action_space, self.env.observation_space
        self.action_space = spaces.Box(low=np.array(a.low), high=np.array(a.high), dtype=np.float32)
        self.observation_space = spaces.Box(low=np.array(o.low), high=np.array(o.high), dtype=np.float32)

    @property
    def task_success(self):
        """Upstream's count of scratches in this episode."""
        return self.env.task_success

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.env.set_seed(seed)
        return np.asarray(self.env.reset(), dtype=np.float32), {}

    def step(self, action):
        obs, reward, done, info = self.env.step(np.asarray(action, dtype=np.float64))
        return np.asarray(obs, dtype=np.float32), float(reward), False, bool(done), info

    def close(self):
        if self.env is not None:
            self.env.disconnect()
            self.env = None


if ENV_ID not in registry:
    register(id=ENV_ID, entry_point='card73_upstream_env:UpstreamEnv', max_episode_steps=200)
