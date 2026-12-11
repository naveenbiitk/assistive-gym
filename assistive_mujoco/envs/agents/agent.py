"""Base class of the agents (upstream ``envs/agents/agent.py``): the part of a scene that one
robot, person, tool or piece of furniture owns.

Upstream's ``Agent`` wraps a PyBullet body id. In MuJoCo the whole scene is one compiled model, so
an agent here is bound to it at each reset (:meth:`Agent.bind`): it looks its joints, bodies, sites
and geoms up by name, all prefixed with :attr:`Agent.prefix`, and reads the state through the
simulator wrapper (``core/sim.py``). Each subclass keeps the ids it needs.
"""
import mujoco


class Agent:
    prefix = ''
    sim = None   # the core.sim.Simulator the agent is bound to; None before bind() and after unbind()

    def n(self, local_name: str) -> str:
        """The scene name of one of this agent's joints, bodies, sites, geoms or actuators."""
        return self.prefix + local_name

    def bind(self, sim):
        self.sim = sim

    def unbind(self):
        """Drop the simulator, so that nothing refers to its model and data after ``env.close()``."""
        self.sim = None

    def close(self):
        self.unbind()

    def name2id(self, kind: mujoco.mjtObj, local_name: str) -> int:
        return mujoco.mj_name2id(self.sim.model, kind, self.n(local_name))
