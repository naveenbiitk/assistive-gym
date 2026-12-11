"""Small pose helpers shared by the MuJoCo port.

Conventions
-----------
* MuJoCo stores quaternions as ``(w, x, y, z)``; PyBullet as ``(x, y, z, w)``.
  Everything inside ``assistive_mujoco`` uses MuJoCo's order. Observations that
  the PyBullet reference exposes as quaternions are converted back to
  ``(x, y, z, w)`` with :func:`wxyz_to_xyzw` so the observation layout stays the
  same (see docs/mujoco-migration.md).
* Euler angles follow PyBullet's ``getQuaternionFromEuler`` / URDF ``rpy``:
  roll about the fixed X axis, then pitch about fixed Y, then yaw about fixed Z,
  i.e. ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``. MuJoCo's own default ``eulerseq``
  is different, so code here never passes Euler angles to MuJoCo directly.
"""
import numpy as np
import mujoco


def quat_from_euler(rpy):
    """PyBullet getQuaternionFromEuler, returned as MuJoCo (w, x, y, z)."""
    r, p, y = (float(a) for a in rpy)
    cr, sr = np.cos(r / 2), np.sin(r / 2)
    cp, sp = np.cos(p / 2), np.sin(p / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def euler_from_quat(q) -> np.ndarray:
    """PyBullet getEulerFromQuaternion (roll, pitch, yaw) of a MuJoCo (w, x, y, z) quaternion."""
    w, x, y, z = (float(a) for a in q)
    sarg = -2.0 * (x * z - w * y)
    if sarg <= -0.99999:
        return np.array([0.0, -0.5 * np.pi, 2.0 * np.arctan2(x, -y)])
    if sarg >= 0.99999:
        return np.array([0.0, 0.5 * np.pi, 2.0 * np.arctan2(-x, y)])
    return np.array([np.arctan2(2.0 * (y * z + w * x), w * w - x * x - y * y + z * z), np.arcsin(sarg),
                     np.arctan2(2.0 * (x * y + w * z), w * w + x * x - y * y - z * z)])


def wxyz_to_xyzw(q):
    q = np.asarray(q, dtype=np.float64)
    return np.array([q[1], q[2], q[3], q[0]])


def xyzw_to_wxyz(q):
    q = np.asarray(q, dtype=np.float64)
    return np.array([q[3], q[0], q[1], q[2]])


def quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    return out


def quat_inv(q):
    out = np.zeros(4)
    mujoco.mju_negQuat(out, np.asarray(q, dtype=np.float64))
    return out


def rotate(q, v):
    out = np.zeros(3)
    mujoco.mju_rotVecQuat(out, np.asarray(v, dtype=np.float64), np.asarray(q, dtype=np.float64))
    return out


def mat_to_quat(mat):
    out = np.zeros(4)
    mujoco.mju_mat2Quat(out, np.asarray(mat, dtype=np.float64).reshape(9))
    return out


def multiply_transforms(pos_a, quat_a, pos_b, quat_b):
    """Pose a * pose b (PyBullet multiplyTransforms, MuJoCo quaternion order)."""
    return np.asarray(pos_a, dtype=np.float64) + rotate(quat_a, pos_b), quat_mul(quat_a, quat_b)


def invert_transform(pos, quat):
    qi = quat_inv(quat)
    return -rotate(qi, pos), qi


def to_frame(frame_pos, frame_quat, pos, quat=None):
    """Express a world pose in the frame (frame_pos, frame_quat): the reference's
    ``Agent.convert_to_realworld``."""
    ip, iq = invert_transform(frame_pos, frame_quat)
    if quat is None:
        quat = np.array([1.0, 0.0, 0.0, 0.0])
    return multiply_transforms(ip, iq, pos, quat)


def quat_error(target, current):
    """Rotation vector (world frame) that turns ``current`` into ``target``."""
    dq = quat_mul(target, quat_inv(current))
    if dq[0] < 0:
        dq = -dq
    out = np.zeros(3)
    mujoco.mju_quat2Vel(out, dq, 1.0)
    return out
