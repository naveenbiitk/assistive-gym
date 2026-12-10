"""Watch a MuJoCo env with random actions (card #82): ``assistive_gym/env_viewer.py`` for
``assistive_mujoco``.

    python -m assistive_mujoco.env_viewer --env assistive_mujoco/ScratchItchJaco-v0

Opens MuJoCo's passive viewer (``render_mode='human'``; needs a display) and plays episodes of
random actions in real time, one after another, printing the observation and action sizes at
the start of each, until the window is closed, Ctrl-C, or ``--episodes`` episodes are done.
The window closes and reopens when an episode switches between the male and female model.
Drag with the mouse to move the camera; the viewer's panels are hidden (Tab and Shift+Tab
show them; changing physics settings there makes the next step fail its settings check).
"""
import argparse

import numpy as np
import gymnasium as gym

import assistive_mujoco  # noqa: F401  (registers the envs)


def make_env(env_name, render_mode='human', **kwargs):
    # the passive env checker would warn on the first render() call; the reference disables it too
    return gym.make(env_name, render_mode=render_mode, disable_env_checker=True, **kwargs)


def viewer(env_name, seed=1001, episodes=None, env=None):
    """Random actions in ``env_name`` (or a given env) until the viewer window is closed, Ctrl-C, or
    ``episodes`` episodes. Returns the number of finished episodes."""
    env = make_env(env_name) if env is None else env
    env.action_space.seed(seed)
    done_episodes = 0
    try:
        observation, info = env.reset(seed=seed)
        while episodes is None or done_episodes < episodes:
            print('Observation size:', np.shape(observation), 'Action size:', env.action_space.shape,
                  '| reset info:', info)
            done = False
            while not done:
                observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
                done = terminated or truncated
                if env.unwrapped.viewer_closed:
                    print('Viewer window closed.')
                    return done_episodes
            done_episodes += 1
            if episodes is None or done_episodes < episodes:
                observation, info = env.reset()
    except KeyboardInterrupt:
        print('\nExiting viewer.')
    finally:
        env.close()
    return done_episodes


def main(argv=None):
    parser = argparse.ArgumentParser(description='Assistive Gym (MuJoCo) environment viewer')
    parser.add_argument('--env', default='assistive_mujoco/ScratchItchJaco-v0',
                        help='Environment to view (default: assistive_mujoco/ScratchItchJaco-v0)')
    parser.add_argument('--seed', type=int, default=1001, help='Seed of the first reset and of the actions (default 1001, as the reference)')
    parser.add_argument('--episodes', type=int, default=None, help='Stop after this many episodes (default: run until closed)')
    args = parser.parse_args(argv)
    viewer(args.env, seed=args.seed, episodes=args.episodes)


if __name__ == '__main__':
    main()
