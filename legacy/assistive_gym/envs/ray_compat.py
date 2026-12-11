"""Optional RLlib hooks for the cooperative (robot + human) environments.

Ray is no longer a dependency: training uses Stable-Baselines3 (see
assistive_gym/train_sb3.py). If Ray is installed, the *Human envs are still
registered with RLlib as MultiAgentEnv; otherwise they are plain classes
whose step returns per-agent dicts.
"""
try:
    from ray.rllib.env.multi_agent_env import MultiAgentEnv
    from ray.tune.registry import register_env
except ImportError:
    class MultiAgentEnv:
        pass

    def register_env(name, creator):
        return None
