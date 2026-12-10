"""The simulator wrapper: the only place that steps MuJoCo.

It owns the timestep, gravity and the number of physics substeps per control step,
and re-applies them on every :meth:`Simulator.reset` and checks them on every
:meth:`Simulator.step`. Card #60 found that the PyBullet reference silently ran with
the default timestep and zero gravity after a reconnect; here the settings live in one
object and the unit tests read them back from the model.

A GPU backend (MJX, Warp) can later implement the same small interface.
"""
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import mujoco


class PhysicsSettingsError(RuntimeError):
    pass


class SimulationUnstable(RuntimeError):
    """MuJoCo reported NaN/Inf/huge accelerations (and reset the state to qpos0)."""


class Simulator:
    def __init__(self, model: mujoco.MjModel, timestep: float, gravity: Sequence[float], n_substeps: int):
        self.model = model
        self.data = mujoco.MjData(model)
        self.timestep = float(timestep)
        self.gravity = np.array(gravity, dtype=np.float64)
        self.n_substeps = int(n_substeps)
        self._closed = False
        self._force = np.zeros(6)
        # optional, for measurements: called after every physics substep, when data.contact and
        # data.efc_force hold the contacts and forces that acted during that substep
        self.on_substep: Optional[Callable[[], None]] = None
        # per-substep rules of the model itself, called after the joint clamp and before on_substep,
        # in order (card #69: upstream's realistic arm limits for a controllable human); cleared by reset()
        self.substep_hooks: List[Callable[[], object]] = []
        # joints held inside their limits after every substep (set_joint_clamp); cleared by reset()
        self._clamp: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
        # the model's own joint-limit margins, restored by reset() (set_joint_clamp raises them)
        self._jnt_margin0 = model.jnt_margin.copy()
        self.apply_settings()

    # ------------------------------------------------------------------ settings
    @property
    def control_dt(self) -> float:
        return self.timestep * self.n_substeps

    def apply_settings(self):
        self.model.opt.timestep = self.timestep
        self.model.opt.gravity[:] = self.gravity

    def check_settings(self):
        if self.model.opt.timestep != self.timestep or not np.array_equal(self.model.opt.gravity, self.gravity):
            raise PhysicsSettingsError('physics settings changed: timestep %r gravity %r, expected %r %r' % (
                self.model.opt.timestep, self.model.opt.gravity, self.timestep, self.gravity))

    # ------------------------------------------------------------------ state
    def reset(self):
        self._assert_open()
        mujoco.mj_resetData(self.model, self.data)
        self.apply_settings()
        self._clamp = None
        self.substep_hooks = []
        self.model.jnt_margin[:] = self._jnt_margin0
        mujoco.mj_forward(self.model, self.data)

    # Limit margin of clamped joints (rad). MuJoCo activates a joint-limit constraint only while
    # the distance to the limit is below the joint's margin (default 0), so a joint the clamp has
    # put exactly on its limit would have no limit constraint in the next substep: it would move
    # past the limit freely, its child joints would get no reaction force from the limit, and
    # the clamp would then stop only the joint itself. That adds energy: in a card #85 run 4
    # probe (the live arm under gravity, gravcomp off) the hand rose 0.73 m above its start.
    # With this margin the constraint stays active while the joint rests on its limit (meant to
    # act like Bullet's limit constraint inside its solver; Bullet was not measured), the solver
    # holds the joint and its children together,
    # and the clamp removes only what the soft constraint lets through. The constraint then aims
    # at 1e-6 rad inside the limit, which is negligible.
    CLAMP_LIMIT_MARGIN = 1e-6

    def set_joint_clamp(self, joint_ids: Sequence[int]):
        """Hold these hinge or slide joints inside their limits (``model.jnt_range`` now; call
        again after changing the range) after every physics substep, as upstream does for the
        human (card #85 run 4): ``AssistiveEnv.take_step`` calls ``Agent.enforce_joint_limits``
        after every ``stepSimulation``, which resets a joint past a limit to the limit with
        velocity 0. Also sets the joints' limit margin to at least :attr:`CLAMP_LIMIT_MARGIN`.
        Joints without limits are ignored. :meth:`reset` clears the clamp and restores the
        model's own margins, so a model reused for an episode without the clamp has none of it
        (card #85 run 5)."""
        m = self.model
        ids = np.array([j for j in joint_ids if m.jnt_limited[j]], dtype=int)
        if np.any((m.jnt_type[ids] != mujoco.mjtJoint.mjJNT_HINGE) & (m.jnt_type[ids] != mujoco.mjtJoint.mjJNT_SLIDE)):
            raise ValueError('only hinge and slide joints can be clamped')
        m.jnt_margin[ids] = np.maximum(m.jnt_margin[ids], self.CLAMP_LIMIT_MARGIN)
        self._clamp = (m.jnt_qposadr[ids].copy(), m.jnt_dofadr[ids].copy(),
                       m.jnt_range[ids, 0].copy(), m.jnt_range[ids, 1].copy())

    def clamp_joints(self) -> int:
        """Upstream ``Agent.enforce_joint_limits`` for the joints of :meth:`set_joint_clamp`: a
        joint below its lower limit (above its upper limit) is set to that limit with velocity 0.
        :meth:`step` calls it after every substep. Returns the number of joints clamped."""
        if self._clamp is None:
            return 0
        qadr, dofadr, lower, upper = self._clamp
        q = self.data.qpos[qadr]
        below = q < lower
        above = q > upper
        out = below | above
        if not out.any():
            return 0
        self.data.qpos[qadr[below]] = lower[below]
        self.data.qpos[qadr[above]] = upper[above]
        self.data.qvel[dofadr[out]] = 0.0
        return int(out.sum())

    def forward(self):
        mujoco.mj_forward(self.model, self.data)

    def kinematics(self):
        """Positions only (bodies, geoms, sites); enough for poses and distances."""
        mujoco.mj_kinematics(self.model, self.data)

    def step(self, ctrl: Optional[np.ndarray] = None):
        """One control step: hold ``ctrl`` for ``n_substeps`` physics steps, clamping the joints
        of :meth:`set_joint_clamp` and running :attr:`substep_hooks` after each, then recompute
        positions, velocities, contacts and contact forces for the new state. Contact forces read
        after this are those of the new state (the ones the next substep applies), not the ones
        that acted during the substeps; :attr:`on_substep` (called after the clamp and the hooks)
        sees those."""
        self._assert_open()
        self.check_settings()
        if ctrl is not None:
            self.data.ctrl[:] = ctrl
        bad = self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
            self.clamp_joints()
            for hook in self.substep_hooks:
                hook()
            if self.on_substep is not None:
                self.on_substep()
        if self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number != bad:
            # MuJoCo has already reset the state; continuing would hide a physics failure
            raise SimulationUnstable('MuJoCo reported unstable accelerations at time %.4f' % self.data.time)
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------------ queries
    def body_pose(self, body_id: int) -> Tuple[np.ndarray, np.ndarray]:
        return self.data.xpos[body_id].copy(), self.data.xquat[body_id].copy()

    def site_pose(self, site_id: int) -> Tuple[np.ndarray, np.ndarray]:
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, self.data.site_xmat[site_id])
        return self.data.site_xpos[site_id].copy(), q

    def site_linear_velocity(self, site_id: int) -> np.ndarray:
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, site_id, v, 0)
        return v[3:].copy()

    def contacts(self, geoms_a: Iterable[int], geoms_b: Optional[Iterable[int]] = None):
        """Contacts between a geom of set A and a geom of set B (any other geom if B is None).
        Yields (geom_a, geom_b, position, normal force in N)."""
        set_a = set(geoms_a)
        set_b = None if geoms_b is None else set(geoms_b)
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in set_a and (set_b is None or g2 in set_b) and not (set_b is None and g2 in set_a):
                ga, gb = g1, g2
            elif g2 in set_a and (set_b is None or g1 in set_b) and not (set_b is None and g1 in set_a):
                ga, gb = g2, g1
            else:
                continue
            if c.efc_address < 0:  # excluded or not active
                continue
            mujoco.mj_contactForce(self.model, d, i, self._force)
            yield ga, gb, c.pos.copy(), float(self._force[0])

    def min_distance(self, geoms_a: Iterable[int], geoms_b: Iterable[int], distmax: float) -> float:
        """Smallest signed distance between the two geom sets, capped at ``distmax``.
        Needs current positions (call :meth:`kinematics` after changing qpos)."""
        best = distmax
        geoms_b = list(geoms_b)
        for ga in geoms_a:
            for gb in geoms_b:
                dist = mujoco.mj_geomDistance(self.model, self.data, ga, gb, best, None)
                if dist < best:
                    best = dist
        return best

    # ------------------------------------------------------------------ lifetime
    @property
    def closed(self) -> bool:
        return self._closed

    def close(self):
        """Drop the model and data so their memory is released. Idempotent."""
        self.model = None
        self.data = None
        self._closed = True

    def _assert_open(self):
        if self._closed:
            raise RuntimeError('simulator is closed')


def geoms_of_bodies(model: mujoco.MjModel, body_ids: Iterable[int], collision_only: bool = True) -> List[int]:
    body_ids = set(int(b) for b in body_ids)
    out = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] in body_ids:
            if collision_only and model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
                continue
            out.append(g)
    return out


def subtree_body_ids(model: mujoco.MjModel, root_id: int) -> List[int]:
    out = []
    for b in range(model.nbody):
        x = b
        while x != 0 and x != root_id:
            x = model.body_parentid[x]
        if x == root_id:
            out.append(b)
    return out
