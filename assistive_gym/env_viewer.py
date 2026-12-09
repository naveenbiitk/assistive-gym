import sys, argparse, importlib
import numpy as np
import gymnasium as gym

# Importing assistive_gym registers all environments and applies NumPy shims
import assistive_gym  # noqa: F401

if sys.version_info < (3, 0):
    print('Please use Python 3')
    exit()


def make_env(env_name, coop=False, seed=1001):
    """Create an environment without importing learn.py (which pulls in ray)."""
    if not coop:
        try:
            # Disable gym's passive env checker so the demo console stays clean
            env = gym.make(env_name, disable_env_checker=True)
        except TypeError:
            env = gym.make(env_name)
    else:
        module = importlib.import_module('assistive_gym.envs')
        env_class = getattr(module, env_name.split('-')[0] + 'Env')
        env = env_class()
    try:
        env.reset(seed=seed)
    except Exception:
        pass
    return env


def sample_action(env, coop):
    if coop:
        return {'robot': env.action_space_robot.sample(), 'human': env.action_space_human.sample()}
    return env.action_space.sample()


def _unpack_reset(result):
    """Support both `obs` and `(obs, info)` reset return styles."""
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        return result[0]
    return result


def _unpack_step(result):
    """Support both 4-tuple (obs, reward, done, info) and 5-tuple
    (obs, reward, terminated, truncated, info) step return styles,
    including dict-valued done/terminated for multi-agent (coop) envs."""
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
    else:
        obs, reward, terminated, info = result
        truncated = False

    if isinstance(terminated, dict):
        done = terminated.get('__all__', any(terminated.values()))
        if isinstance(truncated, dict):
            done = done or truncated.get('__all__', any(truncated.values()))
        else:
            done = done or bool(truncated)
    else:
        done = bool(terminated) or bool(truncated)
    return obs, reward, done, info


def viewer(env_name):
    coop = 'Human' in env_name
    env = make_env(env_name, coop=coop)

    # Some gym wrappers require reset() before render(). Reset once, switch on
    # the GUI, then reset again inside the loop so the scene is rebuilt in the
    # GUI window.
    env.reset()
    env.render()

    try:
        while True:
            done = False
            observation = _unpack_reset(env.reset())
            action = sample_action(env, coop)
            if coop:
                print('Robot observation size:', np.shape(observation['robot']),
                      'Human observation size:', np.shape(observation['human']),
                      'Robot action size:', np.shape(action['robot']),
                      'Human action size:', np.shape(action['human']))
            else:
                print('Observation size:', np.shape(observation), 'Action size:', np.shape(action))

            while not done:
                observation, reward, done, info = _unpack_step(env.step(sample_action(env, coop)))
    except KeyboardInterrupt:
        print('\nExiting viewer.')
    finally:
        try:
            env.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Assistive Gym Environment Viewer')
    parser.add_argument('--env', default='ScratchItchJaco-v1',
                        help='Environment to test (default: ScratchItchJaco-v1)')
    args = parser.parse_args()

    viewer(args.env)
