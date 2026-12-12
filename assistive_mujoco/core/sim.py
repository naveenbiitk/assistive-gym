"""The simulator wrapper: the only place that steps MuJoCo.

It owns the timestep, gravity and the number of physics substeps per control step,
and re-applies them on every :meth:`Simulator.reset` and checks them on every
:meth:`Simulator.step`. Card #60 found that the PyBullet reference silently ran with
the default timestep and zero gravity after a reconnect; here the settings live in one
object and the unit tests read them back from the model.

A GPU backend (MJX, Warp) can later implement the same small interface.
"""
from contextlib import contextmanager
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import mujoco


_FRICTION_DOF = mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF

# Impedance of the servo rows (card #102): MuJoCo's largest, 0.9999, so a row's regularisation
# R = (1 - d) / d x its diagonal estimate is 1e-4 of it and the row is nearly hard, as Bullet's motor
# rows are. Softer rows track worse: at d = 0.99 the arm-response difference from upstream grew
# from 0.003 to 0.06 rad (hub card #102 record).
SERVO_SOLIMP = (0.9999, 0.9999, 0.001, 0.5, 2.0)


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
        # position servos solved as Bullet's motors (set_servos); per actuator id
        self.servo_rate = np.zeros(model.nu)
        self._servo_on = np.zeros(model.nu, dtype=bool)
        self._servo = None
        self._servo_rows = None
        self.apply_settings()

    # ------------------------------------------------------------------ settings
    @property
    def control_dt(self) -> float:
        return self.timestep * self.n_substeps

    def apply_settings(self):
        self.model.opt.timestep = self.timestep
        self.model.opt.gravity[:] = self.gravity

    @contextmanager
    def finer_physics(self, timestep: float):
        """Within the block :meth:`step` covers the same control step with physics steps of
        ``timestep`` (card #70: the particles' settle in reset)."""
        coarse, substeps, control_dt = self.timestep, self.n_substeps, self.control_dt
        fine = int(round(control_dt / timestep))
        if timestep > coarse or abs(fine * timestep - control_dt) > 1e-9:
            raise PhysicsSettingsError('a physics step of %r does not fit %d steps of %r' % (timestep, substeps, coarse))
        self.timestep, self.n_substeps = float(timestep), fine
        self.apply_settings()
        try:
            yield
        finally:
            self.timestep, self.n_substeps = coarse, substeps
            self.apply_settings()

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
        self.forward()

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

    # ------------------------------------------------------------------ servos (card #102)
    def set_servos(self, actuator_ids: Sequence[int], rate, force_limit):
        """Make these joint actuators position motors that work as upstream's PyBullet
        ``POSITION_CONTROL`` motors do (``btMultiBodyJointMotor``, Zackory bullet3 ``0e932fd``).

        Bullet's motor is one row of its constraint solver: in every physics step it drives the
        joint velocity to ``rate (q* - q)`` (``rate = positionGain / timestep``, ``q*`` the target,
        ``q`` the angle at the start of the step) with an impulse of at most ``force x dt``, and
        the solver finds all motor, contact, joint-limit and weld impulses together. Here each
        servo is the same row in MuJoCo's solver: a dof friction-loss row, whose force MuJoCo
        bounds by ``dof_frictionloss`` (set to the force limit), with its reference acceleration
        replaced before every physics step by ``(rate (q* - q) - qdot) / dt``
        (:meth:`_servo_reference`), so the row drives the joint velocity to the target velocity
        within one step unless that needs more than the force limit. MuJoCo's Newton solver
        then solves every servo together with the contacts, joint limits and welds, as Bullet's
        solver does. The rows' impedance is :data:`SERVO_SOLIMP` (nearly hard).

        The actuator is kept only to hold the target in ``data.ctrl``: its gains are set to 0,
        so it applies no force, and its ``forcerange`` records the limit. ``rate`` and
        ``force_limit`` are scalars or one value per actuator; a force limit of 0 gives no row
        (Bullet's motor with zero impulse adds none either). Kept by :meth:`reset`; call again
        to change rates or limits."""
        m = self.model
        ids = np.asarray(actuator_ids, dtype=int).ravel()
        if np.any(m.actuator_trntype[ids] != mujoco.mjtTrn.mjTRN_JOINT):
            raise ValueError('servos must drive a joint')
        joints = m.actuator_trnid[ids, 0]
        if np.any((m.jnt_type[joints] != mujoco.mjtJoint.mjJNT_HINGE) & (m.jnt_type[joints] != mujoco.mjtJoint.mjJNT_SLIDE)):
            raise ValueError('servos must drive hinge or slide joints')
        force = np.broadcast_to(np.asarray(force_limit, dtype=np.float64), ids.shape)
        if np.any(force < 0):
            raise ValueError('force limits must be >= 0')
        dofs = m.jnt_dofadr[joints]
        m.actuator_gainprm[ids, 0] = 0.0
        m.actuator_biasprm[ids, :3] = 0.0
        m.actuator_forcerange[ids, 0] = -force
        m.actuator_forcerange[ids, 1] = force
        m.dof_frictionloss[dofs] = force
        m.dof_solimp[dofs] = SERVO_SOLIMP
        self.servo_rate[ids] = np.broadcast_to(np.asarray(rate, dtype=np.float64), ids.shape)
        self._servo_on[ids] = True
        act = np.flatnonzero(self._servo_on)
        jnt = m.actuator_trnid[act, 0]
        slot = -np.ones(m.nv, dtype=int)
        slot[m.jnt_dofadr[jnt]] = np.arange(len(act))
        self._servo = (act, m.jnt_dofadr[jnt].copy(), m.jnt_qposadr[jnt].copy(), slot)
        # Fast path of _servo_reference: MuJoCo puts the dof friction-loss rows right after the
        # equality rows, one per dof with friction loss, in dof order. When those dofs are exactly
        # the servos with a non-zero limit (and no tendon has friction loss), the servo rows are
        # efc rows ne .. ne + nf - 1 in that order.
        live = act[m.dof_frictionloss[m.jnt_dofadr[jnt]] > 0]
        order = np.argsort(m.jnt_dofadr[m.actuator_trnid[live, 0]])
        live = live[order]
        ljnt = m.actuator_trnid[live, 0]
        exact = (np.array_equal(np.flatnonzero(m.dof_frictionloss > 0), m.jnt_dofadr[ljnt])
                 and not np.any(m.tendon_frictionloss > 0))
        self._servo_rows = ((live, m.jnt_dofadr[ljnt].copy(), m.jnt_qposadr[ljnt].copy(),
                             self.servo_rate[live].copy()) if exact and len(live) else None)

    @property
    def has_servos(self) -> bool:
        return self._servo is not None

    def _servo_reference(self):
        """Set the servo rows' reference accelerations for the state MuJoCo has just computed
        (after mj_step1, or mj_fwdVelocity): ``(rate (q* - q) - qdot) / dt``."""
        d = self.data
        fast = self._servo_rows
        if fast is not None:
            ne, nf = d.ne, d.nf
            act, dof, qadr, rate = fast
            if nf == len(dof) and np.array_equal(d.efc_id[ne:ne + nf], dof):
                d.efc_aref[ne:ne + nf] = (rate * (d.ctrl[act] - d.qpos[qadr]) - d.qvel[dof]) / self.timestep
                return
        act, dof, qadr, slot = self._servo
        rows = np.flatnonzero(d.efc_type[:d.nefc] == _FRICTION_DOF)
        if rows.size == 0:
            return
        k = slot[d.efc_id[rows]]
        keep = k >= 0               # friction loss of other dofs keeps MuJoCo's own reference
        rows, k = rows[keep], k[keep]
        target = self.servo_rate[act[k]] * (d.ctrl[act[k]] - d.qpos[qadr[k]])
        d.efc_aref[rows] = (target - d.qvel[dof[k]]) / self.timestep

    def physics_step(self):
        """One physics step (``mj_step``, with the servo rows of :meth:`set_servos`); no joint
        clamp and no :attr:`on_substep`. :meth:`step` calls it ``n_substeps`` times."""
        m, d = self.model, self.data
        if self._servo is None:
            mujoco.mj_step(m, d)
            return
        mujoco.mj_step1(m, d)
        self._servo_reference()
        mujoco.mj_step2(m, d)

    def forward(self):
        """``mj_forward``, with the servo rows' reference accelerations of :meth:`set_servos`, so
        the constraint forces of the state (contacts included) are those the next physics step
        applies with the current targets."""
        m, d = self.model, self.data
        if self._servo is None:
            mujoco.mj_forward(m, d)
            return
        # mj_forward's stages (engine_forward.c), with the servo reference set after the velocity stage
        mujoco.mj_fwdPosition(m, d)
        mujoco.mj_sensorPos(m, d)
        mujoco.mj_energyPos(m, d)
        mujoco.mj_fwdVelocity(m, d)
        mujoco.mj_sensorVel(m, d)
        mujoco.mj_energyVel(m, d)
        self._servo_reference()
        mujoco.mj_fwdActuation(m, d)
        mujoco.mj_fwdAcceleration(m, d)
        mujoco.mj_fwdConstraint(m, d)
        mujoco.mj_sensorAcc(m, d)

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
            self.physics_step()
            self.clamp_joints()
            for hook in self.substep_hooks:
                hook()
            if self.on_substep is not None:
                self.on_substep()
        if self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number != bad:
            # MuJoCo has already reset the state; continuing would hide a physics failure
            raise SimulationUnstable('MuJoCo reported unstable accelerations at time %.4f' % self.data.time)
        self.forward()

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

    def contact_points(self, geoms_a: Iterable[int], geoms_b: Iterable[int]):
        """As :meth:`contacts` between the two sets, with the point of the contact on geom B's surface
        (PyBullet's ``positionOnB``) in place of MuJoCo's midpoint: (geom_a, geom_b, point, force,
        signed distance, negative in penetration)."""
        set_a, set_b = set(geoms_a), set(geoms_b)
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            # the normal (frame[0:3]) points from geom1 to geom2 and dist is negative in penetration
            if g1 in set_a and g2 in set_b:
                ga, gb, side = g1, g2, 0.5
            elif g2 in set_a and g1 in set_b:
                ga, gb, side = g2, g1, -0.5
            else:
                continue
            if c.efc_address < 0:
                continue
            mujoco.mj_contactForce(self.model, d, i, self._force)
            yield ga, gb, c.pos + side * c.dist * c.frame[:3], float(self._force[0]), float(c.dist)

    def flex_contacts(self, flex_id: int, geoms: Iterable[int]):
        """Contacts between flex ``flex_id`` and a geom of ``geoms``: (geom, contact point, force,
        signed distance). ``force`` is the contact's full force (normal and friction) on the geom, in
        N, in world coordinates; ``dist`` is negative in penetration."""
        geoms = set(geoms)
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            side = 0 if c.flex[0] == flex_id else 1 if c.flex[1] == flex_id else None
            if side is None:
                continue
            geom = int(c.geom[1 - side])
            if geom not in geoms or c.efc_address < 0:
                continue
            mujoco.mj_contactForce(self.model, d, i, self._force)
            # the force in the contact frame acts on the second object, along +normal
            force = c.frame.reshape(3, 3).T @ self._force[:3]
            yield geom, c.pos.copy(), force if side == 0 else -force, float(c.dist)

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
