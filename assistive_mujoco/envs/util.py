"""Small geometry helpers shared by the tasks (upstream ``envs/util.py``, ``Util``). The rest of
upstream's helpers come when a task needs them."""
import numpy as np


def point_on_capsule(rng, p1, p2, radius, theta_range=(0, np.pi * 2)):
    """``Util.point_on_capsule`` of the reference (same distribution and draw order)."""
    axis = p2 - p1
    length = rng.uniform(radius, np.linalg.norm(axis))
    axis = axis / np.linalg.norm(axis)
    m = np.argmax(np.abs(axis))
    y = np.zeros(3)
    y[(m + 1) % 3] = 1
    ortho = np.cross(axis, y)
    ortho = ortho / np.linalg.norm(ortho)
    normal = np.cross(axis, ortho)
    theta = rng.uniform(theta_range[0], theta_range[1])
    return p1 + length * axis + radius * np.cos(theta) * ortho + radius * np.sin(theta) * normal
