"""BedBathing and ArmManipulation (card #71): settings, spaces, seeding, actions, resets and reward
terms against upstream, the wiping bookkeeping, the pressure term, force bound, no NaN.

Reference values: upstream Assistive Gym ``fb799c3`` (``reference/upstream_fb799c3/card71/``, recorded
by the research hub's ``experiments/files/2026-12-11-card71-upstream-ref/make_reference.py``;
``ASSISTIVE_UPSTREAM_REFERENCE_CARD71`` points at another recording). The replay helpers are in
``bed_replay.py``; ``test_bed_tasks_contact.py`` compares ``step()`` with upstream's where there is contact."""
import numpy as np
import pytest
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import mujoco
import assistive_mujoco
from assistive_mujoco.core.transforms import xyzw_to_wxyz
from assistive_mujoco.envs.agents import robot as robot_module
from assistive_mujoco.envs.arm_manipulation_envs import ArmManipulationEnv
from assistive_mujoco.envs.bed_bathing import wiping_points
from assistive_mujoco.envs.human_setups import human_gravcomp

from bed_replay import (read_reference as _read, replay_reset, set_robot, place_tool, upstream_pose, wipe_at)
from conftest import JOINT_LIMIT_TOL, _assert_settings

BED_ROBOTS = ('Jaco', 'PR2', 'Baxter', 'Sawyer', 'Stretch', 'Panda')
ARM_ROBOTS = ('Jaco', 'PR2', 'Baxter', 'Sawyer', 'Panda')
ENVS = [('BedBathing', r) for r in BED_ROBOTS] + [('ArmManipulation', r) for r in ARM_ROBOTS]
FORCE_LIMIT = 1000.0  # N, the card #44 threshold


@pytest.fixture(scope='module')
def resets():
    return {(r['task'], r['robot'], r['seed']): r for r in _read('resets.jsonl.gz')}


@pytest.fixture(scope='module')
def first_base():
    """The base search stops at the first base pose that reaches the goals (upstream draws 50 and takes
    the best; most of a reset's time). For tests that move the robot afterwards or only need a pose."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(robot_module, 'TOC_ATTEMPTS', 1)
        yield


@pytest.fixture(scope='module')
def envs():
    """One env per (task, robot), built on first use and shared by the module's tests."""
    made = {}

    def get(task, robot='Jaco'):
        if (task, robot) not in made:
            made[(task, robot)] = gym.make('assistive_mujoco/%s%s-v0' % (task, robot))
        return made[(task, robot)]
    yield get
    for e in made.values():
        e.close()


# --------------------------------------------------------------------------- envs, settings, spaces
def test_registered_ids_and_stretch_arm_manipulation_excluded():
    assert len(assistive_mujoco.BED_BATHING_IDS) == 6 and len(assistive_mujoco.ARM_MANIPULATION_IDS) == 5
    assert 'assistive_mujoco/ArmManipulationStretch-v0' not in assistive_mujoco.ENV_IDS

    class Stretched(ArmManipulationEnv):
        robot_class = __import__('assistive_mujoco.envs.agents.stretch', fromlist=['Stretch']).Stretch
    with pytest.raises(ValueError, match='Stretch'):
        Stretched()


@pytest.mark.parametrize('task, robot', ENVS)
def test_reset_settings_and_spaces(envs, task, robot):
    env = envs(task, robot)
    u = env.unwrapped
    obs, info = env.reset(seed=0)
    _assert_settings(u)
    mobile = robot == 'Stretch'
    if task == 'BedBathing':
        assert obs.shape == (20 if mobile else 24,) and env.action_space.shape == (5 if mobile else 7,)
    else:
        assert obs.shape == (45,) and env.action_space.shape == (14,)
    assert env.observation_space.contains(obs) and np.isfinite(obs).all()
    assert not obs[-(1 if task == 'BedBathing' else 2):].any()       # the first observation reads no contact
    assert info['human_clearance'] >= u.human_clearance - 1e-9
    m = u.sim.model
    bed = [g for g in u.furniture_geoms]
    friction = 2.5 if task == 'BedBathing' else 0.15          # upstream's bed 5, or 0.3 after the settle, x 0.5
    assert np.allclose(m.geom_friction[bed], friction) and np.all(m.geom_priority[bed] == 1)
    # robot (but the mobile Stretch) and tools are weightless
    assert np.all(m.body_gravcomp[u.robot.base_id] == (0.0 if mobile else 1.0))
    for tool in u.tools():
        assert m.body_gravcomp[tool.body] == 1.0
    force = 20.0 if task == 'ArmManipulation' else None
    if force:
        assert np.all(u.robot_servo_settings()[1] == force)
    chest = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'human/chest')
    assert m.body_gravcomp[chest] == pytest.approx(human_gravcomp('lying'))
    if task == 'ArmManipulation':
        # the live right arm has the world's gravity (upstream sets no per-body gravity there)
        assert len(u.human.joint_ids) == 10 and np.all(m.body_gravcomp[u.live_arm_bodies] == 0.0)
        assert u.impairment != 'tremor'
        assert np.allclose(u.human_servo_settings(0.5), (0.05 / 0.02, 0.005))
    assert (u.nightstand is not None) == (robot in ('Jaco', 'Panda'))
    if robot in ('Jaco', 'Panda'):      # mounted arms: placed by the base search here, self-overlap refused
        assert u.robot.placement == 'toc' and u.robot.self_collision
    # the person lies on the bed
    assert 0.8 < u.sim.body_pose(chest)[0][2] < 0.95


@pytest.mark.parametrize('task', ['BedBathing', 'ArmManipulation'])
def test_check_env(first_base, task):
    env = gym.make('assistive_mujoco/%sJaco-v0' % task)
    check_env(env.unwrapped, skip_render_check=True)
    env.close()


@pytest.mark.parametrize('task, robot', [('BedBathing', 'Jaco'), ('ArmManipulation', 'PR2'), ('ArmManipulation', 'Jaco')])
def test_seeding(envs, first_base, task, robot):
    env = envs(task, robot)
    actions = np.random.RandomState(1).uniform(-1, 1, size=(5,) + env.action_space.shape).astype(np.float32)

    def run(seed):
        out = [env.reset(seed=seed)[0]]
        for a in actions:
            obs, reward, *_ = env.step(a)
            out.append(np.append(obs, reward))
        return np.concatenate(out)
    first = run(3)
    run(4)
    assert np.array_equal(first, run(3))
    assert not np.array_equal(first, run(4))


# --------------------------------------------------------------------------- actions
def test_single_arm_takes_fourteen_actions_of_which_the_last_seven_move_it(envs, first_base):
    env = envs('ArmManipulation')
    u = env.unwrapped

    def run(action):
        env.reset(seed=2)
        obs, reward, *_, info = env.step(action.astype(np.float32))
        return u.sim.data.qpos[u.robot.qadr].copy(), obs, info['reward_terms']
    still, first, second = np.zeros(14), np.zeros(14), np.zeros(14)
    first[:7], second[7:] = 1.0, 1.0
    q0, _, terms0 = run(still)
    q1, obs, terms1 = run(first)
    q2, _, _ = run(second)
    assert np.array_equal(q0, q1)                       # upstream: the second target of a joint wins
    assert (np.abs(q2 - q0) > 0.01).sum() >= 5          # (a joint at a limit may not move)
    assert terms1['action'] == pytest.approx(-0.01 * np.sqrt(7))      # but all fourteen are penalised
    assert terms0['action'] == 0.0
    assert np.array_equal(obs[14:21], obs[21:28])       # upstream lists the joints twice
    assert np.array_equal(obs[:7], obs[7:14])           # one scooper counts as both


@pytest.mark.parametrize('robot', ['PR2', 'Baxter'])
def test_two_arms_right_first(envs, first_base, robot):
    env = envs('ArmManipulation', robot)
    u = env.unwrapped
    assert [j.split('_')[0] for j in u.robot.arm_joints] == [('r', 'right')[robot == 'Baxter']] * 7 \
        + [('l', 'left')[robot == 'Baxter']] * 7
    for arm, start in ((0, 0), (1, 7)):
        action = np.zeros(14, dtype=np.float32)
        action[start:start + 7] = 1.0
        env.reset(seed=1)
        q = u.sim.data.qpos[u.robot.qadr].copy()
        env.step(action)
        moved = np.abs(u.sim.data.qpos[u.robot.qadr] - q)
        # (a joint at a limit may not move)
        assert (moved[start:start + 7] > 0.01).sum() >= 5 and np.all(np.delete(moved, range(start, start + 7)) < 0.01)
    assert u.tool_left is not u.tool and len(u.tools()) == 2


# --------------------------------------------------------------------------- against upstream
@pytest.mark.parametrize('task, robot', ENVS)
def test_reset_matches_upstream(envs, first_base, resets, task, robot):
    """In upstream's reset state (person's pose, robot base and joints) the observation, forces included,
    the wiping points and the nightstand are upstream's. Upstream's first observation reads the contact
    points of the last physics step before the tools were placed: its forces are 0 (the 11 envs, seeds
    0-2); the port reads none either (``no_contact_readings``), where the PR2's scooper overlapping its own
    shoulder link had given 224 N."""
    env = envs(task, robot)
    seeds = [s for s in range(3) if (task, robot, s) in resets]
    assert seeds == [0, 1, 2]
    for seed in seeds:
        r = resets[(task, robot, seed)]
        u = replay_reset(env, r)
        with u.no_contact_readings():
            obs = u._get_obs()
        ref = np.array(r['obs'])
        quats = [(3, 7)] if task == 'BedBathing' else [(3, 7), (10, 14)]
        for a, b in quats:                                # q and -q are one orientation
            if np.dot(obs[a:b], ref[a:b]) < 0:
                ref[a:b] *= -1
        np.testing.assert_allclose(obs, ref, atol=3e-4)
        assert not obs[-(1 if task == 'BedBathing' else 2):].any() and not np.any(ref[-(1 if task == 'BedBathing' else 2):])
        if task == 'BedBathing':
            up = np.array(r['targets']['upperarm'] + r['targets']['forearm'])
            assert len(up) == u.total_target_count == {'male': 129, 'female': 91}[u.gender]
            np.testing.assert_allclose(u.target_positions(), up, atol=1e-5)
        if 'nightstand_pos' in r:
            u.place_nightstand()
            np.testing.assert_allclose(u.sim.model.body_pos[u.nightstand_id], r['nightstand_pos'], atol=1e-6)


def test_first_observation_reads_no_contact_but_the_next_does(envs, first_base, resets):
    """ArmManipulationPR2 seed 1 as upstream starts it has the scooper against the robot's own shoulder (the
    port reads 224 N there once it reads contacts). The first observation reads none; the step's does."""
    env = envs('ArmManipulation', 'PR2')
    u = replay_reset(env, resets[('ArmManipulation', 'PR2', 1)])
    assert u.get_total_force()[0] > 100.0                 # the placed state does have the contact
    with u.no_contact_readings():
        assert u.get_total_force() == (0.0, 0.0, 0.0, 0.0, 0.0)
        assert not u._get_obs()[-2:].any()
    assert not u.contacts_unread
    obs = env.step(np.zeros(14, dtype=np.float32))[0]
    assert obs[-1] > 50.0 and obs[-2] == 0.0              # (the right scooper; the force fields are left, right)


@pytest.mark.parametrize('task, robot', [('ArmManipulation', 'PR2'), ('BedBathing', 'Jaco')])
def test_reset_returns_an_observation_read_without_contacts(envs, first_base, task, robot):
    """What ``env.reset()`` itself returns (the tests above call ``_get_obs`` inside ``no_contact_readings``
    by hand): its first observation is built with the contacts unread, and the next one, after a step, is not."""
    env = envs(task, robot)
    u = env.unwrapped
    seen = []
    original = u._get_obs

    def watched():
        seen.append(u.contacts_unread)
        return original()

    u._get_obs = watched
    try:
        obs, _ = env.reset(seed=1)
        assert seen and seen[-1] is True, seen
        assert not obs[-(1 if task == 'BedBathing' else 2):].any()        # the force fields
        env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        assert seen[-1] is False, seen
    finally:
        del u._get_obs


def test_wiping_points():
    for gender, counts in (('male', (81, 48)), ('female', (56, 35))):
        for part, count in zip(('upperarm', 'forearm'), counts):
            points = wiping_points(gender, part)
            assert len(points) == count
            radius = np.linalg.norm(points[:, :2], axis=1)
            assert np.allclose(radius, radius[0]) and np.all(points[:, 2] < 0)


@pytest.mark.parametrize('task', ['BedBathing', 'ArmManipulation'])
def test_reward_terms_match_upstream_steps(envs, first_base, resets, task):
    """Upstream's reward of recorded random steps from the port's weights and preference formula, and
    the distance terms from the port's geometry in upstream's recorded state."""
    steps = [s for s in _read('steps.jsonl.gz') if s['task'] == task]
    assert len(steps) == 60
    for robot in ('Jaco', 'PR2'):
        env = envs(task, robot)
        u = env.unwrapped
        for s in [x for x in steps if x['robot'] == robot]:
            if s['step'] == 0:
                r = resets[(task, robot, s['seed'])]
                replay_reset(env, r)
            u.human.lie(upstream_pose(s['human']), r['limit_scale'], u.impairment, u.human.tremors)
            set_robot(u, s['robot_state'])
            action = np.array(s['action'])
            u._get_obs()
            terms = u.reward_terms(action)
            if task == 'BedBathing':
                preferences = u.human_preferences(end_effector_velocity=s['left_ee_speed'],
                                                  total_force_on_human=s['total_force_on_human'],
                                                  tool_force_at_target=s['tool_force_on_human'])
                expected = (-s['min_distance'] - 0.01 * np.linalg.norm(action) + 5 * s['new_contact_points']
                            + preferences)
                assert expected == pytest.approx(s['reward'], abs=1e-6)
                assert terms['distance'] == pytest.approx(-s['min_distance'], abs=3e-3)
            else:
                preferences = u.human_preferences(
                    end_effector_velocity=s['right_ee_speed'] + s['left_ee_speed'],
                    arm_manipulation_tool_forces_on_human=s['tool_force_on_human'],
                    arm_manipulation_tool_points=s['closest_counts'],
                    arm_manipulation_total_force_on_human=s['total_force_on_human'])
                geometry = sum(terms[k] for k in ('distance_human', 'distance_left', 'distance_right'))
                expected = geometry - 0.01 * np.linalg.norm(action) + preferences
                # upstream's scooper hangs on a 500 N constraint and trails the gripper by up to 12 mm in
                # motion (median under 1 mm), and its live arm passes the soft joint limits slightly
                assert expected == pytest.approx(s['reward'], abs=5e-3)
            assert terms['action'] == pytest.approx(-0.01 * np.linalg.norm(action))


# --------------------------------------------------------------------------- wiping
def test_scripted_wipe(envs, first_base):
    """Each wiping point counts once; the reward pays 5 per new point; a reset restores them."""
    env = envs('BedBathing')
    u = env.unwrapped
    env.reset(seed=0)
    total = u.total_target_count
    point = u.target_positions()[0].copy()
    wipe_at(u, 'right_shoulder', point)
    _, on_person, force, new = u.get_total_force()
    assert new > 0 and on_person >= 0 and force >= on_person
    assert u.task_success == new == total - u.target_remaining.sum()
    assert not u.target_remaining[0]
    assert np.all(u.sim.model.site_rgba[u.target_site_ids[~u.target_remaining], 3] == 0)
    assert np.all(u.sim.model.site_rgba[u.target_site_ids[u.target_remaining], 3] == 1)
    wiped = np.linalg.norm(u.target_positions()[~u.target_remaining] - point, axis=1)
    assert wiped.max() < 0.075            # near the contact: within the cloth's reach plus 2.5 cm
    assert u.get_total_force()[3] == 0    # touching again wipes nothing new
    u.new_contact_points = new
    assert u.reward_terms(np.zeros(7))['wiping'] == 5.0 * new
    # a stroke along the upper arm wipes more
    for target in u.target_positions()[9:36:9]:
        wipe_at(u, 'right_shoulder', target.copy())
        u.get_total_force()
    assert u.task_success > new
    env.reset(seed=0)
    assert u.task_success == 0 and u.target_remaining.all() and u.total_target_count == total
    assert np.all(u.sim.model.site_rgba[u.target_site_ids, 3] == 1)


def test_scripted_wipe_matches_upstream(envs, first_base, resets):
    """Upstream's scripted wipe (the wiper's face 3 mm into one point after another, 32 placements)
    replayed: upstream wiped 55 points."""
    env = envs('BedBathing')
    records = _read('wipe.jsonl.gz')
    seed, upstream, port = None, [], []
    for w in records:
        if w['seed'] != seed:
            seed = w['seed']
            u = replay_reset(env, resets[('BedBathing', 'Jaco', seed)])
        before = np.array(w['before']['upperarm'] + w['before']['forearm'])
        u.target_remaining = np.array([np.linalg.norm(before - t, axis=1).min() < 1e-4 for t in u.target_positions()])
        assert u.target_remaining.sum() == len(before)
        wipe_at(u, 'right_shoulder' if w['part'] == 'upperarm' else 'right_elbow', np.array(w['point']))
        port.append(u.get_total_force()[3])
        upstream.append(w['new_contact_points'])
    port, upstream = np.array(port), np.array(upstream)
    assert upstream.sum() == 55
    assert abs(int(port.sum()) - 55) <= 5 and np.abs(port - upstream).max() <= 2


def test_wiping_stroke_matches_upstream(envs, first_base, resets):
    """Upstream's wiper moved along the upper arm and forearm in 1 cm moves, replayed: points cleared."""
    env = envs('BedBathing')
    rows = [row for row in _read('stroke.jsonl.gz') if row['seed'] == 0]
    u = replay_reset(env, resets[('BedBathing', 'Jaco', 0)])
    port = upstream = 0
    for row in rows:
        place_tool(u, np.array(row['cloth_pos']), xyzw_to_wxyz(row['cloth_quat']), u.tool.tip_site)
        upstream += row['new']
        port += u.get_total_force()[3]
    assert upstream == 17 and abs(int(port) - upstream) <= 4


# --------------------------------------------------------------------------- pressure
def test_pressure_points_match_upstream(envs, first_base, resets):
    """The pressure term's count (tool parts within 1 cm of parts of the person) at upstream's poses."""
    env = envs('ArmManipulation')
    rows = [row for row in _read('points.jsonl.gz') if (row['robot'], row['seed']) == ('Jaco', 0)]
    u = replay_reset(env, resets[('ArmManipulation', 'Jaco', 0)])
    gaps = []
    for row in rows:
        place_tool(u, np.array(row['tool_pos']), xyzw_to_wxyz(row['tool_quat']), u.tool.tip_site)
        gaps.append(abs(u.tool_points(u.tool) - row['count']))
    assert len(gaps) > 50 and np.mean(np.array(gaps) <= 1) > 0.9


# --------------------------------------------------------------------------- robot motion
@pytest.mark.parametrize('task, robot', [('BedBathing', 'Jaco'), ('ArmManipulation', 'Jaco'), ('ArmManipulation', 'PR2')])
def test_robot_motion_matches_upstream(envs, first_base, resets, task, robot):
    """Upstream's recorded random actions from its reset state: the robot's joints stay near upstream's.
    ArmManipulation's Jaco starts inside the nightstand, which eases it out (with the default contact the
    port's second joint was 0.26 rad off after one step)."""
    env = envs(task, robot)
    records = [x for x in _read('steps.jsonl.gz') if (x['task'], x['robot'], x['seed']) == (task, robot, 0)]
    u = replay_reset(env, resets[(task, robot, 0)])
    u.place_nightstand()
    u.sim.forward()
    assert len(records) == 10
    for record in records:
        env.step(np.array(record['action'], dtype=np.float32))
        q = record['robot_state']['q'][-len(u.robot.joint_ids):]
        assert np.abs(u.sim.data.qpos[u.robot.qadr] - q).max() < 0.1


def test_falling_arm_keeps_its_velocity(envs, first_base):
    """Upstream places the robot while the arm is still moving from its fall; the port does not stop it."""
    env = envs('ArmManipulation')
    u = env.unwrapped
    env.reset(seed=0)
    assert np.abs(u.sim.data.qvel[u.human_dofadr]).max() > 0
    assert np.all(u.sim.data.qvel[u.robot.dofadr] == 0)


@pytest.mark.parametrize('robot', ['Jaco', 'PR2'])
def test_pressure_penalty(envs, first_base, robot):
    """A scooper pushed into the forearm: its force on the person, the number of tool points within
    1 cm and the penalty force / points."""
    env = envs('ArmManipulation', robot)
    u = env.unwrapped
    env.reset(seed=0)
    assert u.tool_points(u.tool) == 0
    elbow, wrist = u.link_position('right_elbow'), u.link_position('right_wrist')
    tool = u.sim.site_pose(u.tool.tip_site)
    place_tool(u, (elbow + wrist) / 2 + [0.0, 0.0, 0.01], tool[1])
    u._get_obs()
    force = u.tool_right_force_on_human
    points = u.tool_points(u.tool)
    assert force > 0 and points > 0 and u.total_force_on_human >= force
    if robot == 'Jaco':        # one scooper counts as both tools, in the total too
        assert u.tool_left_force_on_human == force and u.total_force_on_human >= 2 * force
    terms = u.reward_terms(np.zeros(14))
    right = u.sim.site_linear_velocity(u.robot.ee_sites[0])
    left = u.sim.site_linear_velocity(u.robot.ee_sites[-1])
    forces = (u.tool_right_force_on_human, u.tool_left_force_on_human)
    counts = [u.tool_points(t) for t in (u.tool, u.tool_left)]
    expected = (-0.25 * (np.linalg.norm(right) + np.linalg.norm(left))
                - 0.01 * (u.total_force_on_human - sum(forces))
                - 0.01 * sum(f / n for f, n in zip(forces, counts) if n))
    assert terms['preferences'] == pytest.approx(expected)


def test_arm_success_is_the_best_distance_so_far(envs, first_base):
    env = envs('ArmManipulation')
    u = env.unwrapped
    env.reset(seed=0)
    start = u.arm_distance()
    assert start < -0.7
    _, _, _, _, info = env.step(np.zeros(14, dtype=np.float32))
    assert info['task_success'] == 0 and info['best_arm_distance'] == pytest.approx(u.arm_distance(), abs=1e-6)
    u.task_success = -0.5
    assert env.step(np.zeros(14, dtype=np.float32))[4]['task_success'] == 1


# --------------------------------------------------------------------------- physics
@pytest.mark.parametrize('task, robot', ENVS)
def test_random_actions_force_bound_and_limits(envs, first_base, task, robot):
    env = envs(task, robot)
    u = env.unwrapped
    env.reset(seed=5)
    env.action_space.seed(5)
    for _ in range(25):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.isfinite(obs).all() and np.isfinite(reward) and not terminated and not truncated
        assert info['total_force_on_human'] < FORCE_LIMIT
        q = u.sim.data.qpos[u.robot.qadr]
        assert np.all(q > u.robot.lower - JOINT_LIMIT_TOL) and np.all(q < u.robot.upper + JOINT_LIMIT_TOL)


def test_lying_person_holds_still_and_a_tremor_shakes_the_arm(envs, first_base):
    env = envs('BedBathing')
    u = env.unwrapped
    env.reset(seed=0, options={'human_draws': {'impairment': 'none'}})
    assert len(u.human.joint_ids) == 0 and u.sim.model.nv == len(u.robot.joint_ids)    # welded
    _, info = env.reset(seed=0, options={'human_draws': {'impairment': 'tremor', 'tremors': np.full(10, 0.1)}})
    assert len(u.human.joint_ids) == 10
    angles = []
    for _ in range(50):
        env.step(np.zeros(7, dtype=np.float32))
        angles.append(u.sim.data.qpos[u.human.qadr].copy())
    angles = np.array(angles)
    # each joint swings over a part of its +-0.1 rad target range: upstream 0.15 on the bed (card #71's
    # make_tremor.py); with rolling friction on the bed the port's arm was held to 0.01
    assert 0.05 < np.median(np.ptp(angles[-20:], axis=0) / 0.2) < 0.5 and np.isfinite(angles).all()


def test_arm_stays_on_the_bed_for_5_seconds(envs, first_base):
    """With the robot still, the arm stays where it fell, as upstream's does (at most 7 mm in upstream's
    recorded steps; with sliding friction alone on the bed the port's slid off by up to 23 cm)."""
    env = envs('ArmManipulation')
    u = env.unwrapped
    env.reset(seed=0)
    elbow, wrist = u.link_position('right_elbow'), u.link_position('right_wrist')
    for _ in range(50):
        obs, *_ = env.step(np.zeros(14, dtype=np.float32))
    assert np.linalg.norm(u.link_position('right_elbow') - elbow) < 0.03
    assert np.linalg.norm(u.link_position('right_wrist') - wrist) < 0.03
    assert np.abs(u.sim.data.qvel[u.human_dofadr]).max() < 1.0
