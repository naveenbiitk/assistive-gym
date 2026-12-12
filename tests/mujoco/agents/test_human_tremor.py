"""Card #69: a tremor human trembles without the solver diverging (the card #44 failure): 200 steps,
forces bounded at every physics substep, no NaN, over 100 seeds for the seated right arm and head and
25 for the seated left and lying right arms (``tools/human_checks.py`` ``tremor`` runs every
case with 100 seeds, beside upstream's step-end numbers). Those sweeps are marked ``slow``; the
default run takes the first 10 seeds of each case (card #140, ``tests/README.md``).

The force bound holds for the non-controllable cases only. A controllable tremor arm with random
actions does NOT meet it, in the port or upstream (card #69 excludes that case; card #124)."""
import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from assistive_mujoco.envs.agents.human import draw_human, group_joints  # noqa: E402
from assistive_mujoco.envs.human_params import SITTING_POSE  # noqa: E402
from assistive_mujoco.envs.human_testing import HumanSceneEnv  # noqa: E402

# A bound well above the non-controllable tremor cases' peak force at any physics substep (card #69
# tremor_summary.txt, review 1 rerun) and far below the kN of a diverging solver.
FORCE_BOUND = 100.0
# upstream_tremor.py's head case: Feeding's arm and leg angles (ScratchItch's without the shoulder)
FEEDING_POSE = {k: v for k, v in SITTING_POSE.items() if k != 'j_right_shoulder_x'}


def _run(env, seeds, steps=200):
    """Peaks are over the reset state, every physics substep and every step end."""
    peaks, ratios, speeds = [], [], []
    for seed in seeds:
        _, info = env.reset(seed=seed)
        q, step_end, substeps = [], [info['total_force_on_human']], []
        env.sim.on_substep = lambda: substeps.append(env.force_on_human())
        try:
            for _ in range(steps):
                _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
                d = env.sim.data
                assert np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)), 'seed %d' % seed
                step_end.append(info['total_force_on_human'])
                q.append(env.human.joint_angles())
                speeds.append(np.abs(d.qvel[env.human.dofadr]).max())
        finally:
            env.sim.on_substep = None
        assert len(substeps) == steps * env.n_substeps
        q = np.array(q[-20:])
        ratios.append(np.median((q.max(0) - q.min(0)) / (2 * np.abs(env.draws.tremors))))
        peaks.append(max(step_end + substeps))
    return np.array(peaks), np.array(ratios), max(speeds)


# case, set-up, controllable joint group, seeds of the full sweep
TREMOR_CASES = (('seated right arm (ScratchItch)', 'seated', 'right_arm', 100),
                ('seated head (Feeding, Drinking)', 'seated', 'head', 100),
                ('seated left arm', 'seated', 'left_arm', 25),
                ('lying right arm (BedBathing)', 'lying', 'right_arm', 25))
QUICK_SEEDS = 10   # per case in the default run


@pytest.mark.parametrize('name,setup,group,seeds', [
    pytest.param(name, setup, group, range(n), id='%s-%d seeds' % (name, n), marks=marks)
    for name, setup, group, full in TREMOR_CASES
    for n, marks in ((QUICK_SEEDS, ()), (full, pytest.mark.slow))
])
def test_tremor_human_trembles_with_bounded_forces(name, setup, group, seeds):
    env = HumanSceneEnv(setup=setup, controllable_joints=group_joints(group), human_impairment='tremor',
                        pose=FEEDING_POSE if group == 'head' else None)
    try:
        peaks, ratios, speed = _run(env, seeds)
    finally:
        env.close()
    assert peaks.max() < FORCE_BOUND, name
    assert speed < 5.0, name   # tremor speeds: at most 1.5 rad/s (tremor_summary.txt)
    # it trembles: each joint swings over a part of its +-tremor target range (0.11-0.13 upstream; card
    # #85's independent servos gave the port 0.04 lying and 0.08 seated, card #102's coupled ones more)
    assert 0.03 < np.median(ratios) < 0.5, name


# a Bullet position motor, gain 0.05 per physics step, its target flipped every 5 steps, swings by this
# share of the target swing; upstream measured 0.128 (card #69 tremor_summary.txt)
BULLET_TREMOR_RATIO = (1 - 0.95 ** 5) / (1 + 0.95 ** 5)


@pytest.mark.parametrize('servo_rule,low,high', [
    ('coupled', BULLET_TREMOR_RATIO - 0.002, BULLET_TREMOR_RATIO + 0.002),   # card #102
    ('independent', 0.06, 0.11),                                            # card #85: 0.08
])
def test_tremor_amplitude_matches_the_servo_rule(servo_rule, low, high):
    """The tremor target flips sign every control step; each joint swings at a fraction of the target
    swing set by the servos. Median per-seed ratio over 10 seeds."""
    env = HumanSceneEnv(setup='seated', controllable_joints=group_joints('right_arm'), human_impairment='tremor',
                        servo_rule=servo_rule)
    try:
        _, ratios, _ = _run(env, range(10), steps=60)
    finally:
        env.close()
    assert low < np.median(ratios) < high


def _upstream_draws(env, seed):
    """The human upstream draws for ``seed`` (``RandomState(seed)``: floor friction, then
    ``Human.init``), as ``tools/human_checks.py`` pairs its runs with upstream's."""
    rs = np.random.RandomState(seed)
    rs.uniform(0.025, 0.5)
    d = draw_human(rs, env.controllable_indices, env.gender_arg, env.impairment_arg)
    return dict(gender=d.gender, impairment=d.impairment, limit_scale=d.limit_scale, strength=d.strength,
                tremors=d.tremors, skin_value=d.skin_value)


def test_controllable_tremor_arm_stays_finite():
    """A controllable tremor arm with random actions, upstream's humans for seeds 50-54 and 90-94: no
    NaN and no solver failure. This case does NOT meet the card's force bound: with seeds 52 and 92 the
    step-end force reaches 219 kN and 25 kN, in steps with a realistic-limit reset, with the upper arm
    against the wheelchair (card #69 pinch.txt); upstream's reaches 7.6 kN. So this checks only that
    the simulation stays finite (cause: card #124)."""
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
