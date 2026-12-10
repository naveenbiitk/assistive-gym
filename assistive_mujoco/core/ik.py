"""Inverse kinematics for a site, with random restarts.

Replaces PyBullet's ``calculateInverseKinematics`` (null-space IK towards a random
rest pose) used by ``Robot.ik_random_restarts`` in the reference. Here: damped least
squares on position and orientation from a random start inside the joint limits,
joint limits enforced as an active set (a joint at a limit that the step would push
further is held there). The reference's success test is
kept: position error below the threshold and ``|q_target - q|`` (or its antipode)
below the same threshold.
"""
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import mujoco

from .transforms import quat_error


ROT_WEIGHT = 0.5


def quat_distance(q_target, q) -> float:
    """The reference's orientation test, ``min(|qt - q|, |qt + q|)``; independent of the
    quaternion storage order."""
    q_target, q = np.asarray(q_target), np.asarray(q)
    return float(min(np.linalg.norm(q_target - q), np.linalg.norm(q_target + q)))


class SiteIK:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, site_id: int, joint_ids: Sequence[int],
                 damping: float = 1e-2, max_step: float = 0.5):
        self.model, self.data, self.site_id = model, data, site_id
        self.qadr = np.array([model.jnt_qposadr[j] for j in joint_ids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in joint_ids])
        # continuous joints (no limits: the PR2's rolls) get PyBullet IK's +-2 pi (Agent.update_joint_limits)
        limited = np.array([bool(model.jnt_limited[j]) for j in joint_ids])
        self.lower = np.where(limited, [model.jnt_range[j][0] for j in joint_ids], -2 * np.pi)
        self.upper = np.where(limited, [model.jnt_range[j][1] for j in joint_ids], 2 * np.pi)
        # random starts cover each joint's range; joints with more than one turn of range
        # (the Jaco's continuous joints are limited to +-2 pi) start in [-pi, pi]
        wide = self.upper - self.lower > 2 * np.pi + 1e-9
        self.sample_lower = np.where(wide, -np.pi, self.lower)
        self.sample_upper = np.where(wide, np.pi, self.upper)
        self.damping, self.max_step = damping, max_step
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def close(self):
        """Drop the references to the model and data (the env's ``close()`` calls this so
        the simulator's memory can be freed). The solver cannot be used afterwards."""
        self.model = None
        self.data = None

    def site_pose(self):
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, self.data.site_xmat[self.site_id])
        return self.data.site_xpos[self.site_id].copy(), q

    def _update(self):
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def solve(self, target_pos, target_quat, q0, max_iters: int = 100, tol: float = 1e-4) -> Tuple[np.ndarray, float, float]:
        """Damped least squares from q0. Returns (q, position error, quat distance).
        ``target_quat=None`` solves for position only (quat distance is then 0)."""
        q = np.clip(np.array(q0, dtype=np.float64), self.lower, self.upper)
        lam2 = self.damping ** 2
        rows = 3 if target_quat is None else 6
        for _ in range(max_iters):
            self.data.qpos[self.qadr] = q
            self._update()
            pos, quat = self.site_pose()
            e = target_pos - pos
            if target_quat is not None:
                # rotation weighted by 1/2: |q_target - q| (the success test) is about half the angle
                e = np.concatenate([e, ROT_WEIGHT * quat_error(target_quat, quat)])
            if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < tol:
                break
            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)
            J = np.vstack([self._jacp[:, self.dadr], ROT_WEIGHT * self._jacr[:, self.dadr]])[:rows]
            # active set: a joint at a limit that the step would push further is taken out of the
            # Jacobian, so the other joints compensate (plain clipping would undo their compensation)
            free = np.ones(len(q), dtype=bool)
            for _ in range(len(q)):
                Jf = J * free
                dq = Jf.T @ np.linalg.solve(Jf @ Jf.T + lam2 * np.eye(rows), e)
                blocked = free & (((q <= self.lower) & (dq < 0)) | ((q >= self.upper) & (dq > 0)))
                if not blocked.any():
                    break
                free &= ~blocked
            n = np.abs(dq).max()
            if n > self.max_step:
                dq *= self.max_step / n
            q = np.clip(q + dq, self.lower, self.upper)
        self.data.qpos[self.qadr] = q
        self._update()
        pos, quat = self.site_pose()
        rot = 0.0 if target_quat is None else quat_distance(target_quat, quat)
        return q, float(np.linalg.norm(target_pos - pos)), rot

    def solutions(self, rng: np.random.Generator, target_pos, target_quat, max_restarts: int = 100,
                  success_threshold: float = 0.01, max_iters: int = 100):
        """Solve from random starts, one per restart, and yield ``(restart number, q, reached,
        error)`` for each: ``reached`` is the reference's success test (position error and quat
        distance both below ``success_threshold``), ``error`` their sum. After each yield the
        model holds ``q`` (kinematics updated), so the caller can test the pose in the scene.
        The caller picks the solution it prefers and puts it in ``qpos``."""
        for r in range(max_restarts):
            q0 = self.sample_lower + (self.sample_upper - self.sample_lower) * rng.random(len(self.qadr))
            q, pos_err, rot_err = self.solve(target_pos, target_quat, q0, max_iters=max_iters)
            yield r + 1, q, bool(pos_err < success_threshold and rot_err < success_threshold), pos_err + rot_err

    def random_restarts(self, rng: np.random.Generator, target_pos, target_quat, max_restarts: int = 100,
                        success_threshold: float = 0.01, accept: Optional[Callable[[np.ndarray], bool]] = None,
                        max_iters: int = 100):
        """The reference's ``ik_random_restarts``: try random starts until the pose is reached
        within ``success_threshold`` and ``accept(q)`` holds (e.g. clearance from the human).

        Returns (success, q, restarts used). When no start reaches the target (it can lie just
        outside the arm's reach), q is the closest solution that ``accept`` allows. When no
        solution at all passes ``accept``, q is None and the joints are put back where they were:
        an unchecked pose is never returned (the reference keeps the closest solution whether
        or not it collides; card #67 review, finding 3).
        """
        q_entry = self.data.qpos[self.qadr].copy()
        best_ok, best_ok_err = None, np.inf
        for n, q, reached, err in self.solutions(rng, target_pos, target_quat, max_restarts, success_threshold,
                                                 max_iters):
            if reached:
                if accept is None or accept(q):
                    self.data.qpos[self.qadr] = q
                    self._update()
                    return True, q, n
            elif err < best_ok_err and (accept is None or accept(q)):
                best_ok, best_ok_err = q, err
        if best_ok is None:
            self.data.qpos[self.qadr] = q_entry
            self._update()
            return False, None, max_restarts
        self.data.qpos[self.qadr] = best_ok
        self._update()
        return False, best_ok, max_restarts
