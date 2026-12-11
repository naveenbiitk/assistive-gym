"""Small geometry helpers shared by the tasks (upstream ``envs/util.py``, ``Util``). The rest of
upstream's helpers come when a task needs them."""
import numpy as np


def capsule_points(p1, p2, radius, distance_between_points=0.05):
    """``Util.capsule_points`` of the reference: rings of points on the surface of a capsule's
    cylinder from ``p1`` to ``p2``, rings and the points of a ring about ``distance_between_points``
    apart (BedBathing's wiping points)."""
    axis = p2 - p1
    axis_length = np.linalg.norm(axis)
    axis = axis / axis_length
    m = np.argmax(np.abs(axis))
    y = np.zeros(3)
    y[(m + 1) % 3] = 1
    ortho = np.cross(axis, y)
    ortho = ortho / np.linalg.norm(ortho)
    normal = np.cross(axis, ortho)
    sections = int(axis_length / distance_between_points)
    section_length = (p2 - p1) / (sections + 1)
    per_section = int(2 * np.pi * radius / distance_between_points)
    theta_dist = distance_between_points / radius
    points = [p1 + section_length * (i + 1) + radius * np.cos(theta_dist * j) * ortho
              + radius * np.sin(theta_dist * j) * normal
              for i in range(sections) for j in range(per_section)]
    return np.array(points)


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
