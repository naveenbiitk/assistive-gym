"""Card #69: the controllable human (HumanTesting), its action space and control, impairments at run
time, upstream's joint clamp and the realistic arm limits (``envs/agents/human.py`` ``HumanController``)."""
import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')
import gymnasium as gym  # noqa: E402

import assistive_mujoco  # noqa: E402,F401  registers the envs
from assistive_mujoco.envs.agents.human import (ACTION_MULTIPLIER, FRAME_SKIP, HumanController, arm_limits_model,  # noqa: E402
                                          arm_pose_features, arm_pose_valid, group_joints)
from assistive_mujoco.envs.human_testing import HumanSceneEnv, HumanTestingEnv  # noqa: E402


def upstream_targets(q, action, lower, upper, tremors=None, target=None, iteration=1, controllable=True):
    """``AssistiveEnv.take_step`` for one human agent, copied from upstream env.py:189-208."""
    q = np.array(q, dtype=np.float64)
    a = np.clip(np.array(action, dtype=np.float64), -1, 1) * ACTION_MULTIPLIER if controllable else None
    target = None if target is None else np.array(target, dtype=np.float64)
    for _ in range(FRAME_SKIP):
        if controllable:
            below = q + a < lower
            above = q + a > upper
            a[below] = 0
            a[above] = 0
            q[below] = lower[below]
            q[above] = upper[above]
        if tremors is not None:
            if controllable:
                target += a
            q = target + tremors * (1 if iteration % 2 == 0 else -1)
        else:
            q += a
    return q, target


@pytest.fixture(scope='module')
def testing_env():
    e = HumanTestingEnv()
    yield e
    e.close()


def test_human_testing_registered_spaces_and_api(testing_env):
    env = gym.make('assistive_mujoco/HumanTesting-v0')
    try:
        obs, info = env.reset(seed=0)
        assert env.action_space == gym.spaces.Box(-1.0, 1.0, (20,), np.float32)
        assert obs.shape == (0,) and obs.dtype == np.float32
        assert info['impairment'] == 'none' and len(info['live_joints']) == 20
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert r == 0.0 and not term and np.all(np.isfinite(env.unwrapped.sim.data.qpos))
        for _ in range(199):
            obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert trunc   # max_episode_steps 200, as upstream registers it
    finally:
        env.close()
    testing_env.reset(seed=0)
    assert testing_env.human.action_space == testing_env.action_space


def test_human_testing_pose_and_gravity(testing_env):
    """Standing on the floor at upstream's zero pose (joints clipped to their limits, e.g. the shoulders'
    x joints at +-5 degrees), fixed base, human gravity 0 (gravcomp 1, world -9.81)."""
    env = testing_env
    env.reset(seed=1)
    m, d = env.sim.model, env.sim.data
    assert np.array_equal(m.opt.gravity, [0, 0, -9.81])
    assert np.all(m.body_gravcomp[env.human_bodies] == 1.0)
    q = env.human.joint_angles()
    names = env.human.controllable_joints
    assert q[names.index('j_right_shoulder_x')] == pytest.approx(np.deg2rad(5), abs=1e-6)
    assert q[names.index('j_left_shoulder_x')] == pytest.approx(np.deg2rad(-5), abs=1e-6)
    lowest = np.inf
    for g in env.human_geoms:
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            continue   # the head
        half = m.geom_size[g, 1] * abs(d.geom_xmat[g, 8]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0
        lowest = min(lowest, d.geom_xpos[g, 2] - half - m.geom_size[g, 0])
    assert lowest == pytest.approx(0.0, abs=1e-6)   # the lowest point on the floor (Agent.get_heights)


def test_position_control_is_upstream_take_step(testing_env):
    """Targets are upstream's: the measured angles plus 5 x 0.05 x action, with upstream's limit rule;
    the servos get the human's motor gain 0.05 and force 1."""
    env = testing_env
    env.reset(seed=2)
    h = env.human
    rng = np.random.default_rng(0)
    for k in range(30):
        a = rng.uniform(-1.5, 1.5, size=20)   # beyond [-1, 1] on purpose: clipped
        q = h.joint_angles()
        expected, _ = upstream_targets(q, a, h.lower, h.upper)
        env.step(a)
        np.testing.assert_array_equal(env.sim.data.ctrl[h.actuator_ids], expected)
    assert np.all(h.servo_rates == pytest.approx(0.05 / 0.02)) and np.all(h.force_limit == 1.0)
    assert np.all(env.sim.model.actuator_forcerange[h.actuator_ids] == [-1.0, 1.0])


def test_action_moves_a_joint_at_the_motor_gain(testing_env):
    """Action -1: the target is 0.25 rad past the joint every step, and a Bullet position motor with
    gain 0.05 closes about 5 % of the error per 0.02 s substep: about 0.05 rad per step (0.04-0.054 for
    the elbow in card #69 control.txt)."""
    env = testing_env
    env.reset(seed=3)
    h = env.human
    j = h.controllable_joints.index('j_right_elbow')
    a = np.zeros(20)
    a[j] = -1.0
    q0 = h.joint_angles()[j]
    for _ in range(5):
        env.step(a)
    moved = h.joint_angles()[j] - q0
    assert -5 * 0.07 < moved < -5 * 0.03


def test_torque_control():
    env = HumanTestingEnv(control='torque')
    try:
        env.reset(seed=0)
        h = env.human
        m = env.sim.model
        assert np.all(m.actuator_gainprm[h.actuator_ids, 0] == 1.0) and np.all(m.actuator_biasprm[h.actuator_ids, :3] == 0)
        assert len(env.servo_ids) == 0   # no servo damping refresh: plain motors
        a = np.linspace(-1.2, 1.2, 20)
        env.step(a)
        np.testing.assert_allclose(env.sim.data.ctrl[h.actuator_ids], np.clip(a, -1, 1) * 1.0)
        j = h.controllable_joints.index('j_right_elbow')
        a = np.zeros(20)
        a[j] = -0.5
        q0 = h.joint_angles()[j]
        env.step(a)
        assert h.joint_angles()[j] < q0 - 0.01
    finally:
        env.close()
    weak = HumanSceneEnv(setup='seated', controllable=True, control='torque', human_impairment='weakness')
    try:
        _, info = weak.reset(seed=0)
        assert np.all(weak.human.force_limit == pytest.approx(info['strength']))
    finally:
        weak.close()
    trem = HumanSceneEnv(setup='seated', controllable=True, control='torque', human_impairment='tremor')
    try:
        with pytest.raises(ValueError, match='tremor needs position control'):
            trem.reset(seed=0)
    finally:
        trem.close()
    with pytest.raises(ValueError):
        HumanSceneEnv(control='velocity')


@pytest.mark.parametrize('controllable', [False, True])
def test_tremor_targets_alternate_as_upstream(controllable):
    """A tremor human in env.agents: targets = target_joint_angles +- tremors, sign alternating with the
    step counter; a controllable one also adds 5 x 0.05 x action to target_joint_angles every step."""
    env = HumanSceneEnv(setup='seated', controllable=controllable, human_impairment='tremor')
    try:
        _, info = env.reset(seed=4)
        h = env.human
        assert info['impairment'] == 'tremor' and h.in_agents and np.count_nonzero(h.draws.tremors) == 10
        target = h.target_joint_angles.copy()
        rng = np.random.default_rng(1)
        for k in range(1, 7):
            a = rng.uniform(-1, 1, size=10) if controllable else np.zeros(0)
            q = h.joint_angles()
            expected, target = upstream_targets(q, a, h.lower, h.upper, h.draws.tremors, target, k, controllable)
            env.step(a)
            np.testing.assert_allclose(env.sim.data.ctrl[h.actuator_ids], expected, atol=1e-12)
            np.testing.assert_allclose(h.target_joint_angles, target, atol=1e-12)
        assert np.all(h.servo_rates == pytest.approx(2.5)) and np.all(h.force_limit == 1.0)
    finally:
        env.close()


@pytest.mark.parametrize('impairment,reactive,controllable,rate,force,clamped', [
    ('none', 1.0, False, 0.01 / 0.02, 1.0, False),        # ScratchItch's reactive servos
    ('weakness', 1.0, False, 0.01 / 0.02, None, False),   # force x strength
    ('tremor', 1.0, False, 0.05 / 0.02, 1.0, True),       # in env.agents: take_step's gain and force
    ('none', None, True, 0.05 / 0.02, 1.0, True),         # controllable
    ('weakness', None, True, 0.05 / 0.02, 1.0, True),     # upstream ignores strength in take_step
])
def test_servo_settings_and_clamp_per_case(impairment, reactive, controllable, rate, force, clamped):
    env = HumanSceneEnv(setup='seated', controllable=controllable, human_impairment=impairment,
                        reactive_force=reactive, reactive_gain=0.01)
    try:
        _, info = env.reset(seed=5)
        h = env.human
        assert np.all(h.servo_rates == pytest.approx(rate))
        assert np.all(h.force_limit == pytest.approx(force if force is not None else info['strength']))
        assert (env.sim._clamp is not None) == clamped
        if clamped:
            assert set(env.sim._clamp[0]) == set(h.qadr)
        assert (h._hook is not None) == controllable   # realistic arm limits: controllable only
    finally:
        env.close()


def test_no_live_joints_when_nothing_drives_them():
    """Upstream Feeding's human (head, no reactive force): static unless it has a tremor."""
    env = HumanSceneEnv(setup='seated', controllable_joints=group_joints('head'), human_impairment='limits')
    try:
        _, info = env.reset(seed=0)
        assert info['live_joints'] == () and env.sim.model.njnt == 0 and env.action_space.shape == (0,)
        env.step(np.zeros(0))
    finally:
        env.close()


# --------------------------------------------------------------------------- realistic arm limits
def test_arm_limit_model_and_transform():
    """The fork's NumPy model (arm_limits_model.py, loaded by path) with upstream's transform and Keras's
    predict_classes threshold; the left arm is the mirror image."""
    m = arm_limits_model()
    assert [k.shape for k, b, act in m.layers] == [(4, 64), (64, 64), (64, 64), (64, 1)]
    f = arm_pose_features(0.3, -0.2, 0.1, -0.5, right=True)
    np.testing.assert_allclose(f, [[2 * np.pi - 0.3, 2 * np.pi - 0.2, -0.1, 0.5]])
    np.testing.assert_allclose(arm_pose_features(-0.3, -0.2, -0.1, -0.5, right=False), f)
    assert arm_pose_valid(np.deg2rad(30), 0, 0, np.deg2rad(-90), True)
    assert not arm_pose_valid(np.deg2rad(5), np.deg2rad(60), 0, np.deg2rad(-120), True)
    assert not arm_pose_valid(np.deg2rad(-5), np.deg2rad(60), 0, np.deg2rad(-120), False)
    rng = np.random.default_rng(0)
    lim = np.deg2rad([[5, 198], [-188, 61], [-90, 90], [-128, 0]])
    q = rng.uniform(lim[:, 0], lim[:, 1], size=(2000, 4))
    valid = m.predict(np.concatenate([arm_pose_features(*r, right=True) for r in q]))[:, 0] > 0.5
    assert 0.35 < valid.mean() < 0.5   # 0.430 on 4000 poses (card #69 arm_limits.txt)


def test_realistic_limits_move_an_invalid_arm_back():
    """A controllable arm pushed into an invalid pose is set back to its last valid pose after every
    substep (upstream enforce_realistic_joint_limits), so no step ends in an invalid pose."""
    env = HumanSceneEnv(setup='seated', controllable=True, gender='male', human_impairment='none')
    try:
        env.reset(seed=0)
        a = np.zeros(10)
        a[3], a[4], a[6] = -1.0, 1.0, -1.0
        h = env.human
        for _ in range(60):
            env.step(a)
            q = env.sim.data.qpos[h.arm_qadr]
            assert arm_pose_valid(*q, right=True)
        assert h.realistic_limit_resets > 50
    finally:
        env.close()


def test_controller_rejects_joints_that_are_not_live(testing_env):
    with pytest.raises(KeyError):
        HumanController(testing_env.sim.model, ('j_right_knee',))
    with pytest.raises(ValueError):
        HumanController(testing_env.sim.model, group_joints('right_arm'), control='velocity')


@pytest.mark.parametrize('setup', ['standing', 'seated', 'lying'])
def test_joint_order_does_not_change_the_pose(setup):
    """``controllable_joints`` in any order: the same reset pose, and the same motion when the action
    is permuted with it (card #69 review 1: a reversed right arm started with the seated elbow at 0)."""
    arm = group_joints('right_arm')
    shuffled = tuple(arm[i] for i in np.random.RandomState(0).permutation(len(arm)))
    action = dict(zip(arm, np.linspace(-1, 1, len(arm))))
    runs = []
    for joints in (arm, arm[::-1], shuffled):
        env = HumanSceneEnv(setup=setup, controllable_joints=joints, controllable=True, gender='male',
                            human_impairment='none')
        try:
            env.reset(seed=3)
            start = dict(zip(joints, env.human.joint_angles()))
            for _ in range(5):
                env.step(np.array([action[j] for j in joints]))
            runs.append((start, env.sim.data.qpos.copy()))
        finally:
            env.close()
    if setup == 'seated':
        assert runs[0][0]['j_right_elbow'] == pytest.approx(np.deg2rad(-90))
    for start, qpos in runs[1:]:
        assert start == pytest.approx(runs[0][0], abs=1e-12)
        np.testing.assert_allclose(qpos, runs[0][1], atol=1e-10)


# ---- card #69 review 2: the realistic arm limit with only part of the arm live ----
SHOULDER_ONLY = ('j_right_shoulder_x',)


@pytest.mark.parametrize('setup', ['standing', 'seated', 'lying'])
@pytest.mark.parametrize('controllable', [True, False])
@pytest.mark.parametrize('joints, side, live', [
    (SHOULDER_ONLY, 'right', [True, False, False, False]),
    (('j_left_shoulder_x',), 'left', [True, False, False, False]),
    (('j_right_shoulder_x', 'j_right_elbow'), 'right', [True, False, False, True]),
])
def test_part_of_the_arm_resets_steps_and_classifies_the_whole_arm(setup, controllable, joints, side, live):
    """A selection with the shoulder x but not the whole arm (``('j_right_shoulder_x',)``, the left shoulder,
    shoulder and elbow) resets and steps in every set-up, as upstream does (a ``KeyError`` at reset before
    the fix). The classifier then reads the live joints from ``qpos`` and the welded ones at their fixed
    angles: the same four angles as when the whole arm is live, from the same seed."""
    impairment = 'none' if controllable else 'tremor'
    env = HumanSceneEnv(setup=setup, controllable_joints=joints, controllable=controllable, gender='male',
                        human_impairment=impairment)
    full = HumanSceneEnv(setup=setup, controllable_joints=group_joints(side + '_arm'), controllable=True,
                         gender='male', human_impairment='none')
    try:
        env.reset(seed=3)
        full.reset(seed=3)
        h = env.human
        assert h.arm_side == side and list(h.arm_live) == live
        assert (h._hook is not None) == controllable      # upstream runs the classifier for a controllable human only
        if controllable:
            # same draws and pose (impairment 'none' draws the same values): the same classifier input
            np.testing.assert_allclose(h.arm_angles(), full.human.arm_angles(), atol=1e-9)
        n = env.action_space.shape[0]
        rng = np.random.RandomState(0)
        for _ in range(10):
            env.step(rng.uniform(-1, 1, n))
        assert np.all(np.isfinite(env.sim.data.qpos))
        assert arm_pose_valid(*h.arm_angles(), right=side == 'right') or not controllable
    finally:
        env.close()
        full.close()


def test_shoulder_only_arm_limit_uses_the_welded_elbow():
    """The seated elbow is welded at -90 degrees, which makes shoulder x beyond about 2.1 rad an invalid arm
    pose (with the elbow at 0 only the very end of the range is). A shoulder pushed up by a constant action
    is therefore set back to its last valid pose, and no step ends in an invalid pose."""
    env = HumanSceneEnv(setup='seated', controllable_joints=SHOULDER_ONLY, controllable=True, gender='male',
                        human_impairment='none')
    try:
        env.reset(seed=0)
        h = env.human
        assert h.arm_angles()[1:] == pytest.approx([0.0, 0.0, np.deg2rad(-90)], abs=1e-12)
        highest = 0.0
        for _ in range(30):
            env.step(np.ones(1))
            assert arm_pose_valid(*h.arm_angles(), right=True)
            highest = max(highest, h.arm_angles()[0])
        assert h.realistic_limit_resets > 0
        assert highest < 2.2      # with the elbow read as 0 the shoulder would reach 3.3 rad
        # the welded joints did not move
        assert h.arm_angles()[1:] == pytest.approx([0.0, 0.0, np.deg2rad(-90)], abs=1e-12)
    finally:
        env.close()


def test_arm_limit_needs_the_welded_angles_only_when_it_runs():
    """A controllable shoulder-only human must be given the welded arm joints' angles at reset (a clear
    ``KeyError`` there); a human without the classifier, or with the whole arm live, needs none."""
    env = HumanSceneEnv(setup='seated', controllable_joints=SHOULDER_ONLY, controllable=True, gender='male',
                        human_impairment='none')
    tremor = HumanSceneEnv(setup='seated', controllable_joints=SHOULDER_ONLY, controllable=False, gender='male',
                           human_impairment='tremor')
    whole = HumanSceneEnv(setup='seated', controllable_joints=group_joints('right_arm'), controllable=True,
                          gender='male', human_impairment='none')
    try:
        for e in (env, tremor, whole):
            e.reset(seed=0)
        h = env.human
        h.detach()
        with pytest.raises(KeyError, match='fixed_angles'):
            h.reset(env.sim, env.draws, h.joint_angles())
        assert h._hook is None
        h.reset(env.sim, env.draws, h.joint_angles(), fixed_angles={'j_right_shoulder_y': 0.0, 'j_right_shoulder_z': 0.0,
                                                                   'j_right_elbow': -1.0})
        assert h.arm_angles()[1:] == pytest.approx([0.0, 0.0, -1.0])
        h.detach()
        tremor.human.reset(tremor.sim, tremor.draws, tremor.human.joint_angles())      # no classifier, no angles needed
        whole.human.detach()
        whole.human.reset(whole.sim, whole.draws, whole.human.joint_angles())          # every arm joint live
        whole.step(np.zeros(10))
    finally:
        for e in (env, tremor, whole):
            e.close()
