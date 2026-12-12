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


def line_intersects_triangle(p0, p1, p2, q0, q1) -> bool:
    """``Util.line_intersects_triangle``: whether the segment ``q0``-``q1`` crosses the triangle."""
    def signed_volume(a, b, c, d):
        return np.dot(np.cross(b - a, c - a), d - a) / 6.0
    if np.sign(signed_volume(q0, p0, p1, p2)) != np.sign(signed_volume(q1, p0, p1, p2)):
        if (np.sign(signed_volume(q0, q1, p0, p1)) == np.sign(signed_volume(q0, q1, p1, p2))
                == np.sign(signed_volume(q0, q1, p2, p0))):
            return True
    return False


def sleeve_on_arm(triangle1_points, triangle2_points, shoulder_pos, elbow_pos, wrist_pos, hand_radius,
                  elbow_radius, shoulder_radius) -> dict:
    """``Util.sleeve_on_arm_reward``: where the sleeve is on the arm, from two triangles of points
    around it (Dressing). The forearm axis runs from beyond the hand to behind the elbow, the upper
    arm axis from there to above the shoulder. A part is *in the sleeve* when the six points lie on
    both sides of two planes through its axis and the axis crosses one of the triangles. Upstream's
    values, by name; the sleeve's centre is the mean of the six points."""
    tri1, tri2 = np.asarray(triangle1_points, dtype=np.float64), np.asarray(triangle2_points, dtype=np.float64)
    shoulder, elbow, wrist = (np.asarray(p, dtype=np.float64) for p in (shoulder_pos, elbow_pos, wrist_pos))
    unit = lambda v: v / np.linalg.norm(v)
    hand_end = wrist + unit(wrist - elbow) * hand_radius * 2
    elbow_end = elbow + (elbow - wrist) / np.linalg.norm(wrist - elbow) * elbow_radius
    shoulder_end = shoulder + unit(shoulder - elbow) * shoulder_radius
    points = np.concatenate([tri1, tri2], axis=0)

    def surrounds(start, end, origin):
        normal = unit(end - start)
        tangent = unit(np.cross(np.array([1.0, 1.0, 0.0]), normal))   # assumes the axis is not along [1, 1, 0]
        binormal = unit(np.cross(tangent, normal))
        t = (points - origin) @ tangent
        b = (points - origin) @ binormal
        return bool(np.any(t > 0) and np.any(t < 0) and np.any(b > 0) and np.any(b < 0))

    def crosses(start, end):
        return (line_intersects_triangle(tri1[0], tri1[1], tri1[2], start, end)
                or line_intersects_triangle(tri2[0], tri2[1], tri2[2], start, end))

    center = points.mean(axis=0)
    # upstream: the forearm's normal points from the elbow end to the hand end, the upper arm's from
    # the shoulder end to the elbow end, with the planes through the hand end and the shoulder end
    forearm_in = surrounds(elbow_end, hand_end, hand_end) and crosses(hand_end, elbow_end)
    upperarm_in = surrounds(shoulder_end, elbow_end, shoulder_end) and crosses(elbow_end, shoulder_end)
    return {
        'forearm_in_sleeve': forearm_in,
        'upperarm_in_sleeve': upperarm_in,
        'distance_along_forearm': float(np.linalg.norm(center - hand_end)),
        'distance_along_upperarm': float(np.linalg.norm(center - elbow)),     # from the elbow, not elbow_end
        'distance_to_hand': float(np.linalg.norm(hand_end - center)),
        'distance_to_elbow': float(np.linalg.norm(elbow_end - center)),
        'distance_to_shoulder': float(np.linalg.norm(shoulder_end - center)),
        'forearm_length': float(np.linalg.norm(hand_end - elbow_end)),
        'upperarm_length': float(np.linalg.norm(elbow - shoulder)),
    }
