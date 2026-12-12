"""Feeding and Drinking (card #70): settings, spaces, seeding, actions, particle counts, reward terms,
reset parity with upstream, head control, force bound, no NaN.

Reference values: upstream Assistive Gym ``fb799c3`` (``reference/upstream_fb799c3/card70/``, see its
README; ``ASSISTIVE_UPSTREAM_REFERENCE_CARD70`` points at another recording)."""
import configparser
import hashlib
import json
import os
import re

import numpy as np
import pytest
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import mujoco
import assistive_mujoco
from assistive_mujoco.core.sim import PhysicsSettingsError
from assistive_mujoco.core.transforms import euler_from_quat, multiply_transforms, xyzw_to_wxyz

from conftest import JOINT_LIMIT_TOL, REPO

ROBOTS = ('Jaco', 'PR2', 'Baxter', 'Sawyer', 'Stretch', 'Panda')
TASKS = ('Feeding', 'Drinking')
FORCE_LIMIT = 1000.0  # N, the card #44 threshold
BUNDLED = os.path.join(REPO, 'tests', 'mujoco', 'reference', 'upstream_fb799c3', 'card70')
REFERENCE = os.environ.get('ASSISTIVE_UPSTREAM_REFERENCE_CARD70', BUNDLED)

# physics step and substeps per 0.1 s control step. Drinking: upstream's 0.02 s with numSubSteps=4.
# Feeding: finer than upstream's 0.02 s, or food leaves the spoon during reset.
SETTINGS = {'Feeding': (0.01, 10, 8), 'Drinking': (0.005, 20, 64)}


def env_id(task, robot, human=False):
    return 'assistive_mujoco/%s%s%s-v0' % (task, robot, 'Human' if human else '')


def _resets(name='resets.jsonl'):
    with open(os.path.join(REFERENCE, name)) as f:
        return {(r['task'], r['robot'], r['seed']): r for r in (json.loads(line) for line in f)}


def _counts():
    with open(os.path.join(REFERENCE, 'counts.json')) as f:
        return json.load(f)


def replay_reset(env, r):
    """The env in upstream's reset state ``r``: same human draws, robot base, joints and particles."""
    u = env.unwrapped
    draws = {k: r[k] for k in ('gender', 'impairment', 'limit_scale', 'strength', 'tremors')}
    draws['head_angles'] = r['head_joints'][1:]
    env.reset(seed=r['seed'], options={'human_draws': draws})
    u.robot.set_base_pos_orient(np.array(r['base_pos']), xyzw_to_wxyz(r['base_quat']))
    u.sim.data.qpos[u.robot_qadr] = r['robot_joints']
    u.hold_initial_pose()
    u.sim.forward()
    u.update_targets()
    if r['task'] == 'feeding':
        # PyBullet records the bowl's centre of mass, 3 cm above its origin
        u.bowl.place(np.array(r['bowl_pos']) - [0.0, 0.0, 0.03])
    tool_pos, tool_quat = u.sim.site_pose(u.tool_tip_site)
    u.particles.place([multiply_transforms(tool_pos, tool_quat, p, [1, 0, 0, 0])[0] for p in r['particles_tool_frame']])
    u.sim.forward()
    return u


@pytest.fixture(scope='module')
def envs():
    """One env per (task, robot, cooperative), built on first use and shared by the module's tests."""
    made = {}

    def get(task, robot='Jaco', human=False):
        key = (task, robot, human)
        if key not in made:
            made[key] = gym.make(env_id(task, robot, human))
        return made[key]
    yield get
    for e in made.values():
        e.close()


# ---------------------------------------------------------------------- settings, spaces, config
@pytest.mark.parametrize('task', TASKS)
def test_physics_settings_after_reset_and_steps(envs, task):
    env = envs(task)
    u = env.unwrapped
    dt, substeps, count = SETTINGS[task]
    for seed in (0, 1, 2):
        env.reset(seed=seed)
        for k in range(2):
            opt = u.sim.model.opt
            assert opt.timestep == dt and u.sim.n_substeps == substeps and abs(u.control_dt - 0.1) < 1e-12
            np.testing.assert_array_equal(opt.gravity, [0, 0, -9.81])
            assert opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
            assert opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
            t0 = u.sim.data.time
            for _ in range(5):
                env.step(env.action_space.sample())
            assert abs(u.sim.data.time - t0 - 0.5) < 1e-9
    assert u.particles.count == count
    for b in u.particles.bodies:                             # upstream: 1 g, under world gravity
        assert u.sim.model.body_mass[b] == pytest.approx(0.001)
        assert u.sim.model.body_gravcomp[b] == 0
    for g in u.particles.geoms:
        assert u.sim.model.geom_size[g, 0] == pytest.approx(0.005)
        assert u.sim.model.geom_condim[g] == 3 and u.sim.model.geom_friction[g, 0] == pytest.approx(0.25)
        assert u.sim.model.geom_priority[g] == 1 and u.sim.model.geom_solref[g, 0] == pytest.approx(2 * dt)
    # food: free bodies; water: three translation joints per drop (it does not turn, for speed)
    assert [u.sim.model.body_dofnum[b] for b in u.particles.bodies] == [6 if task == 'Feeding' else 3] * count


@pytest.mark.parametrize('task', TASKS)
@pytest.mark.parametrize('robot', ROBOTS)
def test_every_robot_spaces_steps_no_nan_force_bound(envs, task, robot):
    """Passive and cooperative ids: spaces as upstream's, finite under random actions, forces bounded."""
    n_robot = 5 if robot == 'Stretch' else 7
    obs_robot = 21 if robot == 'Stretch' else 25
    for human in (False, True):
        env = envs(task, robot, human)
        u = env.unwrapped
        assert env.spec.max_episode_steps == 200
        n_action = n_robot + (4 if human else 0)
        assert env.action_space.shape == (n_action,) and env.action_space.dtype == np.float32
        np.testing.assert_array_equal(env.action_space.low, -1)
        np.testing.assert_array_equal(env.action_space.high, 1)
        obs, info = env.reset(seed=1)
        assert info['particles'] == SETTINGS[task][2]
        env.action_space.seed(1)
        for _ in range(8):
            assert env.observation_space.contains(obs)
            parts = (obs['robot'], obs['human']) if human else (obs,)
            assert [p.shape for p in parts] == ([(obs_robot,), (23,)] if human else [(obs_robot,)])
            assert all(p.dtype == np.float32 and np.all(np.isfinite(p)) for p in parts)
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            assert isinstance(reward, float) and np.isfinite(reward) and not terminated and not truncated
            assert np.all(np.isfinite(u.sim.data.qpos)) and np.all(np.isfinite(u.sim.data.qvel))
            assert info['total_force_on_human_newtons'] < FORCE_LIMIT
            q = u.robot_joint_angles()
            assert np.all(q >= u.robot_lower - JOINT_LIMIT_TOL) and np.all(q <= u.robot_upper + JOINT_LIMIT_TOL)
        assert (info['action_robot_len'], info['action_human_len']) == (n_robot, 4 if human else 0)


@pytest.mark.parametrize('human', [False, True])
def test_check_env(envs, human):
    check_env(envs('Feeding', 'Jaco', human).unwrapped, skip_render_check=True)


@pytest.mark.parametrize('task', TASKS)
def test_episode_truncates_at_200(envs, task):
    env = envs(task)
    env.reset(seed=3)
    u = env.unwrapped
    zero = np.zeros(7, dtype=np.float32)
    assert not any(env.step(zero)[2:4])
    u.iteration = 197                                          # a full episode costs Drinking 20 s
    for i in range(198, 201):
        _, _, terminated, truncated, _ = env.step(zero)
        assert not terminated and truncated == (i == 200)


def test_config_weights_match_upstream():
    ref, new = configparser.ConfigParser(), configparser.ConfigParser()
    ref.read(os.path.join(REPO, 'legacy', 'assistive_gym', 'config.ini'))
    new.read(os.path.join(REPO, 'assistive_mujoco', 'config.ini'))
    for section in ('feeding', 'drinking'):
        assert set(new[section]) == set(ref[section])
        for key, value in new[section].items():
            assert float(ref[section][key]) == float(value), (section, key)


def test_registered_ids():
    for task in TASKS:
        for robot in ROBOTS:
            for human in (False, True):
                spec = gym.spec(env_id(task, robot, human))
                assert spec.max_episode_steps == 200 and spec.id in assistive_mujoco.ENV_IDS


# ---------------------------------------------------------------------- seeding and actions
def _rollout(env, seed, actions):
    obs, _ = env.reset(seed=seed)
    flat = lambda o: np.concatenate([o['robot'], o['human']]) if isinstance(o, dict) else o
    out, rewards = [flat(obs)], []
    for a in actions:
        obs, r, _, _, _ = env.step(a)
        out.append(flat(obs))
        rewards.append(r)
    return np.array(out), np.array(rewards)


@pytest.mark.parametrize('task,human', [('Feeding', False), ('Feeding', True), ('Drinking', False)])
def test_same_seed_same_trajectory(envs, task, human):
    env = envs(task, 'Jaco', human)
    other = gym.make(env_id(task, 'Jaco', human))
    actions = np.random.default_rng(5).uniform(-1, 1, size=(12, env.action_space.shape[0])).astype(np.float32)
    a, ra = _rollout(env, 7, actions)
    b, rb = _rollout(other, 7, actions)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ra, rb)
    c, _ = _rollout(env, 8, actions)
    assert not np.array_equal(a[0], c[0])
    d, rd = _rollout(env, 7, actions)                         # replays after another episode
    np.testing.assert_array_equal(a, d)
    np.testing.assert_array_equal(ra, rd)
    other.close()


def test_cooperative_action_forms_and_clipping(envs):
    env = envs('Feeding', 'Jaco', True)
    u = env.unwrapped
    robot, human = np.full(7, 3.0), np.full(4, -3.0)
    env.reset(seed=2)
    a = env.step(np.concatenate([robot, human]))[0]
    env.reset(seed=2)
    b = env.step({'robot': robot, 'human': human})[0]
    env.reset(seed=2)
    c = env.step(np.concatenate([np.clip(robot, -1, 1), np.clip(human, -1, 1)]))[0]
    for key in ('robot', 'human'):
        np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(a[key], c[key])
    for bad in (np.zeros(7), {'robot': np.zeros(7), 'human': np.zeros(3)}):
        with pytest.raises(ValueError):
            u.step(bad)
    with pytest.raises(ValueError):
        envs('Feeding').unwrapped.step(np.zeros(11))


# ---------------------------------------------------------------------- the person's head
def _head_angles(u):
    m = u.sim.model
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, u.human.n(j)) for j in u.human.live_joints]
    return u.sim.data.qpos[m.jnt_qposadr[ids]].copy()


@pytest.mark.parametrize('task', TASKS)
def test_head_is_controllable(envs, task):
    env = envs(task, 'Jaco', True)
    u = env.unwrapped
    draws = {'gender': 'male', 'impairment': 'none', 'limit_scale': 1.0, 'strength': 1.0, 'tremors': np.zeros(4),
             'head_angles': np.zeros(3)}
    obs, _ = env.reset(seed=0, options={'human_draws': draws})
    assert u.human.live_joints == ('j_neck', 'j_head_x', 'j_head_y', 'j_head_z')
    start, target = _head_angles(u), u.target_pos.copy()
    action = np.zeros(11, dtype=np.float32)
    action[7 + 1] = 1.0                                       # j_head_x
    for _ in range(5):
        obs = env.step(action)[0]
    moved = _head_angles(u) - start
    # upstream's motors: the target is 5 x 0.05 rad ahead, closed at gain / 0.02 s (times the substeps)
    gain = u.MOTOR_GAIN * u.BULLET_SUBSTEPS
    assert moved[1] == pytest.approx(5 * 0.1 * (gain / 0.02) * 0.25, rel=0.15)
    assert np.all(np.abs(np.delete(moved, 1)) < 0.05)
    np.testing.assert_allclose(obs['human'][10:14], _head_angles(u), atol=1e-6)
    assert np.linalg.norm(u.target_pos - target) > 0.005      # the mouth target follows the head


def test_passive_head_is_welded_and_posed(envs):
    env = envs('Feeding')
    u = env.unwrapped
    base = {'gender': 'female', 'impairment': 'none', 'limit_scale': 1.0, 'strength': 1.0, 'tremors': np.zeros(0)}
    poses = []
    for angle in (-0.4, 0.4):
        env.reset(seed=0, options={'human_draws': dict(base, head_angles=np.array([angle, 0.0, 0.0]))})
        assert u.human.live_joints == () and u.model_variant(dict(base)) is None
        target = u.target_pos.copy()
        for _ in range(3):
            env.step(env.action_space.sample())
        np.testing.assert_allclose(u.target_pos, target, atol=1e-9)
        poses.append(target)
    assert np.linalg.norm(poses[0] - poses[1]) > 0.02


def test_tremor_head_moves(envs):
    env = envs('Feeding')
    u = env.unwrapped
    draws = {'gender': 'male', 'impairment': 'tremor', 'limit_scale': 1.0, 'strength': 1.0,
             'tremors': np.array([0.0, 0.2, -0.2, 0.2]), 'head_angles': np.zeros(3)}
    env.reset(seed=0, options={'human_draws': draws})
    angles = []
    for _ in range(6):
        env.step(np.zeros(7, dtype=np.float32))
        angles.append(_head_angles(u))
    angles = np.array(angles)
    assert np.ptp(angles[:, 1]) > 0.03                        # the targets alternate by +-0.2 rad


# ---------------------------------------------------------------------- particles and reward
@pytest.mark.parametrize('task', TASKS)
def test_particles_stay_in_the_tool(envs, task):
    env = envs(task)
    u = env.unwrapped
    count = SETTINGS[task][2]
    for seed in (0, 1, 2):
        env.reset(seed=seed)
        for _ in range(20):
            *_, info = env.step(np.zeros(7, dtype=np.float32))
        assert info['particles_in_play'] == count, seed
        positions = u.particles.positions()
        if task == 'Feeding':                                  # on the spoon: all 8 within 1 cm of it
            assert not any(u.far_from_tool(k, positions[k], 0.01) for k in range(count)), seed
        else:                                                  # water: inside the cup
            assert u.in_tool(positions).all(), seed


@pytest.mark.parametrize('robot', ROBOTS)
def test_reset_leaves_all_food_on_the_spoon(envs, robot):
    """Upstream holds all 8 pieces after reset with every robot. With the task's 0.01 s step in the
    settle too, the PR2 and the Stretch each lost one on seeds 2 and 4."""
    env = envs('Feeding', robot)
    u = env.unwrapped
    for seed in (2, 4):
        env.reset(seed=seed)
        positions = u.particles.positions()
        assert not any(u.far_from_tool(k, positions[k], 0.01) for k in range(8)), (robot, seed)
        # the finer settle is over: the task's step and contacts again
        assert u.sim.model.opt.timestep == 0.01 and u.sim.n_substeps == 10
        np.testing.assert_allclose(u.sim.model.geom_solref[u.particles.geoms, 0], 0.02)
    with pytest.raises(PhysicsSettingsError):                 # not a whole number of steps
        with u.sim.finer_physics(0.003):
            pass


@pytest.mark.parametrize('task', TASKS)
def test_placed_particles_count_as_upstream(envs, task):
    """Mouth, spills, particles pushed into the face: upstream's own reward code on particles placed by
    hand (counts.json) against the port's on the same placements in the same reset state."""
    env = envs(task)
    resets = _resets()
    cases = [c for c in _counts() if c['task'] == task.lower()]
    assert {c['case'] for c in cases} == {'mouth', 'spill', 'hit', 'mouth_and_face', 'settled'}
    for case in cases:
        u = replay_reset(env, resets[task.lower(), 'Jaco', case['seed']])
        d = u.sim.data
        head = u.sim.body_pose(u.head_id)
        tool = u.sim.site_pose(u.tool_tip_site)
        for p in case['placed']:
            offset = np.array(p['offset'])
            if p['frame'] == 'target':
                pos = u.target_pos + offset
            elif p['frame'] in ('head', 'tool'):
                pos = multiply_transforms(*(head if p['frame'] == 'head' else tool), offset, [1, 0, 0, 0])[0]
            else:
                pos = offset
            u.particles.place([pos], [p['index']])
            adr = u.particles.dofadr[p['index']]
            d.qvel[adr:adr + 3] = p['velocity']
        u.sim.forward()
        reward, speeds, hit = u.particle_events()
        where = (case['case'], case['seed'])
        every = set(range(u.particles.count))
        assert reward == case['reward'], where
        assert hit == case['hit'], where
        assert u.task_success == case['success_added'], where
        assert sorted(every - set(u.particles_in_play)) == case['removed'], where
        assert sorted(every - set(u.particles_active)) == case['inactive'], where
        np.testing.assert_allclose(speeds, case['velocities'], atol=1e-6, err_msg=str(where))


@pytest.mark.parametrize('task,mouth,spill', [('Feeding', 20.0, 5.0), ('Drinking', 10.0, 1.0)])
def test_events_count_once_and_success_threshold(envs, task, mouth, spill):
    env = envs(task)
    u = env.unwrapped
    env.reset(seed=4)
    count = u.particles.count
    # eaten: rewarded once, parked far away, never again. 2 cm in front of the target: at the
    # target itself the sphere touches the face (counts.json, case mouth: upstream counts that too)
    head_pos, head_quat = u.sim.body_pose(u.head_id)
    outward = multiply_transforms(head_pos, head_quat, [0.0, -0.13, 0.03], [1, 0, 0, 0])[0] - u.target_pos
    u.particles.place([u.target_pos + 0.02 * outward / np.linalg.norm(outward)], [0])
    # spilled on the floor: penalised once, stays in the scene
    u.particles.place([[1.2, -1.0, 0.005]], [1])
    u.sim.forward()
    reward, speeds, hit = u.particle_events()
    assert (reward, hit, u.task_success, len(speeds)) == (mouth - spill, 0, 1, 1)
    assert np.linalg.norm(u.particles.positions()[0]) > 900
    assert np.linalg.norm(u.particles.positions()[1] - [1.2, -1.0, 0.005]) < 0.01
    assert u.particle_events()[0] == 0 and u.task_success == 1
    # success: at least 0.75 of all particles
    needed = int(np.ceil(0.75 * count))
    for k, expected in ((needed - 1, 0), (needed, 1)):
        u.task_success = k
        *_, info = env.step(np.zeros(7, dtype=np.float32))
        assert info['task_success'] == expected


def test_particle_touching_the_person_counts_once(envs):
    env = envs('Feeding')
    u = env.unwrapped
    env.reset(seed=4)
    chest = u.sim.data.xpos[u.chest_id]
    u.particles.place([chest + [0.0, -0.4, 0.0]], [0])
    u.sim.forward()
    # walk the particle back into the chest until it touches
    for y in np.arange(-0.4, 0.0, 0.004):
        u.particles.place([chest + [0.0, y, 0.0]], [0])
        u.sim.forward()
        if list(u.sim.contacts({int(u.particles.geoms[0])}, u.human_geoms)):
            break
    else:
        pytest.fail('no contact with the chest found')
    assert u.particle_events()[2] == -1
    assert u.particle_events()[2] == 0


@pytest.mark.parametrize('task', TASKS)
def test_reward_terms(envs, task):
    env = envs(task)
    u = env.unwrapped
    env.reset(seed=0)
    action = np.random.default_rng(0).uniform(-1, 1, 7).astype(np.float32)
    obs, reward, _, _, info = env.step(action)
    terms = info['reward_terms']
    assert reward == pytest.approx(sum(terms.values()))
    assert terms['action'] == pytest.approx(-0.01 * np.linalg.norm(action), rel=1e-6)
    if task == 'Feeding':
        assert set(terms) == {'distance', 'action', 'food', 'preferences'}
        tool = u.sim.data.site_xpos[u.tool_tip_site]
        assert terms['distance'] == pytest.approx(-np.linalg.norm(u.target_pos - tool))
        assert terms['food'] == 0.0
    else:
        assert set(terms) == {'distance', 'action', 'tilt', 'water', 'preferences'}
        _, quat, top, _ = u.cup_frame()
        assert terms['distance'] == pytest.approx(-np.linalg.norm(u.target_pos - top))
        assert terms['tilt'] == pytest.approx(-0.1 * abs(euler_from_quat(quat)[0] - np.pi / 2))


def test_reported_force_is_upstreams_reading(monkeypatch):
    """Upstream's contact forces read 1/4 of true under Drinking's numSubSteps=4: observation, info and
    the preference reward use that reading. The tool is pushed into the person's chest."""
    for task, scale in (('Feeding', 1.0), ('Drinking', 0.25)):
        env = gym.make(env_id(task, 'Jaco'))              # its own: a fixed base moved stays moved
        env.reset(seed=0)
        u = env.unwrapped
        assert u.REPORTED_FORCE_SCALE == scale
        pos, quat = u.robot.base_pose()
        shift = u.sim.data.xpos[u.chest_id] + [0.0, -0.05, 0.0] - u.sim.site_pose(u.tool_tip_site)[0]
        u.robot.set_base_pos_orient(pos + shift, quat)
        u.sim.forward()
        obs = u._get_obs()
        robot, tool = u.get_total_force()
        assert tool > 1.0, 'the tool does not touch the person'
        assert u.force_newtons == pytest.approx(robot + tool)
        assert u.total_force_on_human == pytest.approx(scale * (robot + tool))
        assert obs[-1] == pytest.approx(scale * tool, rel=1e-6)
        seen = {}
        monkeypatch.setattr(u, 'human_preferences', lambda **kw: seen.update(kw) or 0.0)
        u.preferences([], 0.0)
        assert seen['total_force_on_human'] == pytest.approx(scale * (robot + tool))
        assert seen['tool_force_at_target'] == pytest.approx(scale * tool)
        monkeypatch.undo()
        env.close()


@pytest.mark.parametrize('task,weight', [('Feeding', 'food'), ('Drinking', 'water')])
def test_step_passes_particle_events_to_the_reward(envs, monkeypatch, task, weight):
    """A rewarded, moving particle and a hit: the task's food or water term and the preference arguments."""
    env = envs(task)
    u = env.unwrapped
    env.reset(seed=0)
    seen = {}
    monkeypatch.setattr(u, 'particle_events', lambda: (10.0, [0.3], -1.0))
    monkeypatch.setattr(u, 'human_preferences', lambda **kw: seen.update(kw) or -2.5)
    _, reward, _, _, info = env.step(np.zeros(7, dtype=np.float32))
    terms = info['reward_terms']
    assert terms[weight] == pytest.approx(10.0) and terms['preferences'] == -2.5
    assert reward == pytest.approx(sum(terms.values()))
    assert seen['food_hit_human_reward'] == -1.0 and seen['food_mouth_velocities'] == [0.3]
    assert seen['end_effector_velocity'] == pytest.approx(np.linalg.norm(u.sim.site_linear_velocity(u.ee_site)))
    assert seen['total_force_on_human'] == u.total_force_on_human
    assert seen['tool_force_at_target'] == u.tool_force_on_human


def test_cup_against_the_forearm_stays_under_the_force_bound(envs):
    """The Stretch, upstream's drinking reset of seed 4, 20 of its random actions: the cup meets the
    forearm. With MuJoCo's pyramidal cone the cup's parts squeezed it with 4900 N (card #70)."""
    env = envs('Drinking', 'Stretch')
    u = replay_reset(env, _resets()['drinking', 'Stretch', 4])
    peak = [0.0]

    def hook():
        forces = sum(f for _, _, _, f in u.sim.contacts(set(u.robot_geoms) | set(u.tool_geoms), u.human_geoms))
        peak[0] = max(peak[0], forces)
    u.sim.substep_hooks.append(hook)
    rng = np.random.RandomState(4)
    try:
        for _ in range(20):
            env.step(rng.uniform(-1, 1, 5).astype(np.float32))
    finally:
        u.sim.substep_hooks.remove(hook)
    assert 10.0 < peak[0] < FORCE_LIMIT, peak[0]


def test_euler_from_quat_matches_pybullet():
    p = pytest.importorskip('pybullet')
    rng = np.random.default_rng(0)
    quats = rng.normal(size=(200, 4))
    quats /= np.linalg.norm(quats, axis=1)[:, None]
    for q in quats:
        np.testing.assert_allclose(euler_from_quat(xyzw_to_wxyz(q)), p.getEulerFromQuaternion(q), atol=1e-6)


# ---------------------------------------------------------------------- parity with upstream's reset
def _assert_observation(obs, ref, quats, tol):
    obs, ref = np.array(obs, dtype=np.float64), np.array(ref)
    assert obs.shape == ref.shape
    for start in quats:                                       # either sign is the same rotation
        if np.dot(obs[start:start + 4], ref[start:start + 4]) < 0:
            obs[start:start + 4] *= -1
    np.testing.assert_allclose(obs, ref, atol=tol)


@pytest.mark.parametrize('task', TASKS)
@pytest.mark.parametrize('robot', ROBOTS)
def test_observation_matches_upstream_at_its_reset_state(envs, first_base_pose, task, robot):
    """From upstream's draws, robot base and joints: its observation, mouth target and tool pose.
    Upstream's seeds 0 and 1 are a woman and a man; 3 has a tremor and 4 scaled limits (Jaco)."""
    env = envs(task, robot)
    tol = 5e-3 if robot == 'Stretch' else 5e-4                # the Stretch's links differ by up to 2.5 mm
    for seed in (0, 1, 3, 4) if robot == 'Jaco' else (0, 1):
        r = _resets()[task.lower(), robot, seed]
        u = replay_reset(env, r)
        obs = u._get_obs()
        _assert_observation(obs, r['obs'], (3, len(obs) - 5), tol)
        assert np.linalg.norm(u.target_pos - r['target_pos']) < 1e-5, seed
        assert np.linalg.norm(u.sim.site_pose(u.tool_tip_site)[0] - r['tool_pos']) < tol, seed


@pytest.mark.parametrize('task', TASKS)
def test_cooperative_observations_match_upstream(envs, task):
    """The env in which the person acts: upstream's robot and person observations (Jaco, 5 seeds)."""
    env = envs(task, 'Jaco', True)
    for seed in range(5):
        r = _resets('human_resets.jsonl')[task.lower(), 'Jaco', seed]
        u = replay_reset(env, r)
        u.sim.data.qpos[u.controller.qadr] = r['head_joints']  # as upstream has them after its reset
        u.sim.forward()
        u.update_targets()
        obs = u._get_obs()
        _assert_observation(obs['robot'], r['obs'], (3, len(r['obs']) - 5), 2e-3)
        _assert_observation(obs['human'], r['obs_human'], (3, 17), 2e-3)


def test_bundled_card70_reference_checksums():
    with open(os.path.join(BUNDLED, 'README.md')) as f:
        table = dict(re.findall(r'\| `([^`]+)` \| `([0-9a-f]{64})` \|', f.read()))
    assert set(table) == {'resets.jsonl', 'human_resets.jsonl', 'counts.json'}
    for name, digest in table.items():
        with open(os.path.join(BUNDLED, name), 'rb') as f:
            assert hashlib.sha256(f.read()).hexdigest() == digest, name
