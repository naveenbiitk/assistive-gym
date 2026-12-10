"""Card #69: a tremor human trembles without the solver diverging (the card #44 failure): 100 seeds x
200 steps, forces bounded, no NaN (``tools/card69_human_checks.py`` ``tremor`` has every case with
100 seeds and upstream's numbers)."""
import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from assistive_mujoco.human.model import draw_human, group_joints  # noqa: E402
from assistive_mujoco.tasks.human_testing import HumanSceneEnv  # noqa: E402

# Card #69 tremor_summary.txt: largest peak force over 100 seeds 34.5 N (port) and 16 N (upstream,
# seated right arm); a bound well above both and far below the kN of a diverging solver.
FORCE_BOUND = 100.0


def _run(env, seeds, steps=200, random_actions=False):
    peaks, ratios, speeds = [], [], []
    for seed in seeds:
        env.reset(seed=seed)
        rng = np.random.RandomState(seed)
        q, peak = [], 0.0
        for _ in range(steps):
            a = rng.uniform(-1, 1, size=env.action_space.shape) if random_actions else np.zeros(env.action_space.shape)
            _, _, _, _, info = env.step(a)
            d = env.sim.data
            assert np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)), 'seed %d' % seed
            peak = max(peak, info['total_force_on_human'])
            q.append(env.human.joint_angles())
            speeds.append(np.abs(d.qvel[env.human.dofadr]).max())
        q = np.array(q[-20:])
        ratios.append(np.median((q.max(0) - q.min(0)) / (2 * np.abs(env.draws.tremors))))
        peaks.append(peak)
    return np.array(peaks), np.array(ratios), max(speeds)


@pytest.mark.parametrize('name,setup,group,seeds', [
    ('seated right arm (ScratchItch)', 'seated', 'right_arm', range(100)),
    ('seated head (Feeding, Drinking)', 'seated', 'head', range(100)),
    ('seated left arm', 'seated', 'left_arm', range(25)),
    ('lying right arm (BedBathing)', 'lying', 'right_arm', range(25)),
])
def test_tremor_human_trembles_with_bounded_forces(name, setup, group, seeds):
    env = HumanSceneEnv(setup=setup, controllable_joints=group_joints(group), human_impairment='tremor')
    try:
        peaks, ratios, speed = _run(env, seeds)
    finally:
        env.close()
    assert peaks.max() < FORCE_BOUND, name
    assert speed < 5.0, name   # tremor speeds: at most 1.5 rad/s (tremor_summary.txt)
    # it trembles: each joint swings over a part of its +-tremor target range (median 0.04 lying and
    # 0.08 seated in the port, 0.11-0.13 upstream: the servo emulation, card #85 difference 2 / #102)
    assert 0.03 < np.median(ratios) < 0.5, name


def test_tremor_amplitude_matches_the_servo_rule():
    """The tremor target flips sign every control step; each joint swings at a fraction of the target
    swing set by the servos. Over 10 seeds, the median per-seed ratio lies within 0.06-0.11 (port
    0.08 over 100 seeds; upstream 0.128, which is Bullet's motor rule (1 - 0.95^5) / (1 + 0.95^5))."""
    env = HumanSceneEnv(setup='seated', controllable_joints=group_joints('right_arm'), human_impairment='tremor')
    try:
        _, ratios, _ = _run(env, range(10), steps=60)
    finally:
        env.close()
    assert 0.06 < np.median(ratios) < 0.11


def _upstream_draws(env, seed):
    """The human upstream draws for ``seed`` (``RandomState(seed)``: floor friction, then
    ``Human.init``), as ``tools/card69_human_checks.py`` pairs its runs with upstream's."""
    rs = np.random.RandomState(seed)
    rs.uniform(0.025, 0.5)
    d = draw_human(rs, env.controllable_indices, env.gender_arg, env.impairment_arg)
    return dict(gender=d.gender, impairment=d.impairment, limit_scale=d.limit_scale, strength=d.strength,
                tremors=d.tremors, skin_value=d.skin_value)


def test_controllable_tremor_arm_stays_finite():
    """A controllable tremor arm with random actions, upstream's humans for seeds 50-54 and 90-94: no
    NaN and no solver failure. With seeds 52 and 92 a realistic-limit reset puts the upper arm into
    the wheelchair and the step-end force reaches 219 kN and 25 kN (card #69 pinch.txt; upstream has
    such spikes too, up to 7.6 kN), so this checks only that the simulation stays finite."""
    env = HumanSceneEnv(setup='seated', controllable_joints=group_joints('right_arm'), controllable=True,
                        human_impairment='tremor')
    try:
        for seed in list(range(50, 55)) + list(range(90, 95)):
            env.reset(seed=seed, options=dict(human_draws=_upstream_draws(env, seed)))
            rng = np.random.RandomState(seed)
            for _ in range(200):
                env.step(rng.uniform(-1, 1, size=env.action_space.shape))
                d = env.sim.data
                assert np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)), 'seed %d' % seed
                assert np.isfinite(env.total_force_on_human)
                assert np.abs(d.qvel[env.human.dofadr]).max() < 500
    finally:
        env.close()
