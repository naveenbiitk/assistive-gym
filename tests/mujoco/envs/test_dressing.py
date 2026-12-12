"""Dressing (card #72): settings, spaces, seeding, actions, limits, the sleeve, reward terms on
scripted motions, force bound, no NaN, and upstream's values.

Reference values: upstream Assistive Gym ``fb799c3`` (``reference/upstream_fb799c3/card72/``, recorded
by the research hub's ``experiments/files/2026-12-11-card72-dressing/upstream_ref/make_reference.py``;
``ASSISTIVE_UPSTREAM_REFERENCE_CARD72`` points at another recording)."""
import gzip
import json
import os
import sys

import numpy as np
import pytest
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import mujoco
import assistive_mujoco
from assistive_mujoco.envs import dressing_envs
from assistive_mujoco.envs.agents import robot as robot_module
from assistive_mujoco.envs.agents.sleeve import CLOTH_CONTACT_BIT, Sleeve, tube_mesh
from assistive_mujoco.envs.dressing import counted_cloth_forces, dressing_reward
from assistive_mujoco.envs.human_params import human_params
from assistive_mujoco.envs.util import sleeve_on_arm

from conftest import JOINT_LIMIT_TOL, REPO

sys.path.insert(0, os.path.join(REPO, 'tools'))
import dressing_checks  # noqa: E402  (the scripted paths)

ROBOTS = ('Jaco', 'PR2', 'Baxter', 'Sawyer', 'Stretch', 'Panda')
FORCE_LIMIT = 1000.0         # N, the card #44 threshold, on every contact force in newtons
# N of cloth on the person, over the physics substeps of a random episode: a bound that catches the cloth
# blowing up, not a safe force (nothing in the design limits the force). Its value is dressing_checks'
# CLOTH_FORCE_LIMIT, fixed before the independent sweep of seeds 100-119 (card #72, review round 1).
# The largest force seen before that was 212 N at a control step (Stretch, seed 5; see
# test_stretch_seed_5_keeps_dragging_the_sleeve_across_the_thighs)
CLOTH_FORCE_LIMIT = dressing_checks.CLOTH_FORCE_LIMIT
# rollouts of the default run: each robot's episodes with large cloth forces. With a rigid anchor
# (Sleeve.HOLD_MASS None) the Stretch's seed 5 blows up
ROLLOUTS = (('Jaco', 2), ('PR2', 8), ('Baxter', 2), ('Baxter', 8), ('Sawyer', 3), ('Stretch', 5), ('Panda', 2))
# seeds that no choice of this file's constants, bounds or rollouts looked at
INDEPENDENT_SEEDS = dressing_checks.INDEPENDENT_SEEDS
REFERENCE = os.environ.get('ASSISTIVE_UPSTREAM_REFERENCE_CARD72',
                           os.path.join(REPO, 'tests', 'mujoco', 'reference', 'upstream_fb799c3', 'card72'))

# the left arm of upstream's dressing pose (female) and the radius upstream measures it with
SHOULDER, ELBOW, WRIST = np.array([0.159, 0.03, 0.992]), np.array([0.346, 0.03, 0.805]), np.array([0.346, -0.231, 0.805])
RADIUS = 0.0355


def _read(name):
    with gzip.open(os.path.join(REFERENCE, name), 'rt') as f:
        return [json.loads(line) for line in f]


@pytest.fixture(scope='module')
def first_base():
    """The base search stops at the first base pose that reaches the goals (upstream draws 50 and takes
    the best; most of a reset's time on PR2, Baxter and Sawyer)."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(robot_module, 'TOC_ATTEMPTS', 1)
        yield


@pytest.fixture(scope='module')
def envs():
    """One env per robot, built on first use and shared by the module's tests."""
    made = {}

    def get(robot='Jaco'):
        if robot not in made:
            made[robot] = gym.make('assistive_mujoco/Dressing%s-v0' % robot)
        return made[robot]
    yield get
    for e in made.values():
        e.close()


def _unit(v):
    return v / np.linalg.norm(v)


def _ring(center, axis, radius=0.08):
    """Two triangles of points on a circle round ``axis``: a sleeve's opening there."""
    a = _unit(np.cross(axis, [0.3, 0.2, 1.0]))
    b = np.cross(axis, a)
    p = [center + radius * (np.cos(t) * a + np.sin(t) * b) for t in np.arange(6) * np.pi / 3 + 0.2]
    return np.array(p[0::2]), np.array(p[1::2])


def _on_arm(center, axis):
    return sleeve_on_arm(*_ring(center, axis), SHOULDER, ELBOW, WRIST, RADIUS, RADIUS, RADIUS)


# --------------------------------------------------------------------------- ids, settings, spaces
def test_registered_ids():
    assert sorted(assistive_mujoco.DRESSING_IDS) == sorted('assistive_mujoco/Dressing%s-v0' % r for r in ROBOTS)
    assert set(assistive_mujoco.DRESSING_IDS) <= set(assistive_mujoco.ENV_IDS)
    for env_id in assistive_mujoco.DRESSING_IDS:
        assert gym.spec(env_id).max_episode_steps == 200


@pytest.mark.parametrize('robot', ROBOTS)
def test_reset_settings_and_spaces(envs, first_base, robot):
    env = envs(robot)
    u = env.unwrapped
    obs, info = env.reset(seed=0)
    m, d = u.sim.model, u.sim.data
    assert m.opt.timestep == 0.01 and u.sim.n_substeps == 10 and abs(u.control_dt - 0.1) < 1e-12
    np.testing.assert_array_equal(m.opt.gravity, [0.0, 0.0, -9.81])
    assert m.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    mobile = robot == 'Stretch'
    assert obs.shape == (20 if mobile else 24,) and env.action_space.shape == (5 if mobile else 7,)
    assert env.observation_space.contains(obs) and np.isfinite(obs).all()
    assert np.all(env.action_space.low == -1) and np.all(env.action_space.high == 1)
    # (the wheelchair-mounted Jaco's mount and first links are exempt from the 5 cm: clear of the person)
    assert info['human_clearance'] > (0.0 if u.robot.placement == 'wheelchair' else u.human_clearance - 1e-9)
    # robot (but the mobile Stretch) weightless; the person under -1 m/s^2; the left arm live
    assert m.body_gravcomp[u.robot.base_id] == (0.0 if mobile else 1.0)
    human = [b for b in range(m.nbody) if m.body(b).name.startswith('human/')]
    np.testing.assert_allclose(m.body_gravcomp[human], 1.0 - 1.0 / 9.81)
    names = [m.joint(j).name for j in range(m.njnt) if m.joint(j).name.startswith('human/')]
    assert len(names) == 10 and all('left' in n for n in names)


@pytest.mark.parametrize('robot', ROBOTS)
def test_sleeve_after_the_settle(envs, first_base, robot):
    env = envs(robot)
    u = env.unwrapped
    obs, _ = env.reset(seed=1)
    m, d, sleeve = u.sim.model, u.sim.data, u.sleeve
    f = sleeve.flex_id
    assert m.flex_dim[f] == 2 and m.flex_vertnum[f] == Sleeve.N_AROUND * Sleeve.N_ALONG
    assert m.flex_contype[f] == 0 and m.flex_conaffinity[f] == CLOTH_CONTACT_BIT and m.flex_priority[f] == 1
    assert m.flex_friction[f][0] == Sleeve.FRICTION
    assert m.flex_selfcollide[f] == mujoco.mjtFlexSelf.mjFLEXSELF_NONE
    # the fabric's mass, and the grip points' own
    masses = m.body_mass[sleeve.bodies]
    assert masses.sum() == pytest.approx(sleeve.mass * (len(masses) - 3) / len(masses) + 3 * Sleeve.HOLD_MASS)
    # it collides with the person and the wheelchair, not with the robot
    assert np.all(m.geom_contype[u.human_geoms] & CLOTH_CONTACT_BIT)
    assert np.any(m.geom_contype[u.furniture_geoms] & CLOTH_CONTACT_BIT)
    assert not np.any(m.geom_contype[u.robot_geoms] & CLOTH_CONTACT_BIT)
    # settled: full gravity again, the anchor by the end effector, the held vertices at the anchor
    np.testing.assert_array_equal(m.body_gravcomp[sleeve.bodies], 0.0)
    np.testing.assert_allclose(d.mocap_pos[sleeve.anchor_mocap], d.site_xpos[u.ee_site] + Sleeve.HOLD_OFFSET,
                               atol=1e-6)
    held = sleeve.positions()[list(sleeve.held)] - d.mocap_pos[sleeve.anchor_mocap]
    np.testing.assert_allclose(held, sleeve.vertices[list(sleeve.held)] - sleeve.top, atol=5e-3)
    assert dressing_checks.vertex_speed(u) < 1.0     # the largest Euclidean norm of a vertex's velocity
    assert dressing_checks.edge_stretch(u) < 0.2
    assert u.cloth_force_newtons < 1.0 and obs[-1] == pytest.approx(u.cloth_force_sum)


def test_observation_layout(envs, first_base):
    env = envs('Jaco')
    u = env.unwrapped
    env.reset(seed=3)
    obs, *_ = env.step(np.full(7, 0.5, dtype=np.float32))
    base_pos, base_quat = u.robot_base_frame()
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, base_quat)
    to_base = lambda p: rot.reshape(3, 3).T @ (p - base_pos)
    np.testing.assert_allclose(obs[:3], to_base(u.sim.data.site_xpos[u.ee_site]), atol=1e-5)
    assert np.linalg.norm(obs[3:7]) == pytest.approx(1.0, abs=1e-5)
    angles = u.sim.data.qpos[u.robot_obs_qadr]
    np.testing.assert_allclose(obs[7:14], (angles + np.pi) % (2 * np.pi) - np.pi, atol=1e-5)
    for k, body in enumerate((u.shoulder_id, u.elbow_id, u.wrist_id)):
        np.testing.assert_allclose(obs[14 + 3 * k:17 + 3 * k], to_base(u.sim.data.xpos[body]), atol=1e-5)
    assert obs[23] == pytest.approx(u.cloth_force_sum)


def test_check_env(first_base):
    env = gym.make('assistive_mujoco/DressingJaco-v0')
    check_env(env.unwrapped, skip_render_check=True)
    env.close()


@pytest.mark.parametrize('robot', ['Jaco', 'PR2'])
def test_seeding(envs, first_base, robot):
    env = envs(robot)
    actions = np.random.RandomState(1).uniform(-1, 1, size=(10,) + env.action_space.shape).astype(np.float32)

    def run(seed):
        out = [env.reset(seed=seed)[0]]
        for a in actions:
            obs, reward, *_ = env.step(a)
            out.append(np.append(obs, reward))
        out.append(env.unwrapped.sleeve.positions().ravel())
        return np.concatenate(out)
    first = run(3)
    run(4)
    assert np.array_equal(first, run(3))
    assert not np.array_equal(first, run(4))


def test_wrong_action_length_is_refused(envs, first_base):
    env = envs('Jaco')
    env.reset(seed=0)
    with pytest.raises(ValueError, match='Action length'):
        env.unwrapped.step(np.zeros(6))


# --------------------------------------------------------------------------- the sleeve's mesh
def test_tube_mesh_is_a_closed_ring_surface():
    vertices, triangles = tube_mesh(12, 9, 0.22, 0.11, 0.075)
    vertices, triangles = np.asarray(vertices), np.asarray(triangles).reshape(-1, 3)
    assert vertices.shape == (108, 3) and len(triangles) == 2 * 12 * 8
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.sum(counts == 1) == 2 * 12 and np.all(counts <= 2)      # open at both ends only
    radius = np.linalg.norm(vertices[:, [0, 2]], axis=1)
    np.testing.assert_allclose(radius[:12], 0.11)
    np.testing.assert_allclose(radius[-12:], 0.075)
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    # at rest shorter than an arm's diameter (a flex contact can miss a thin object inside a triangle);
    # stretched edges can be longer
    assert lengths.max() < 2 * RADIUS


def test_a_variant_of_the_sleeve_gets_its_own_model():
    """The comparisons in tools/dressing_checks.py change the sleeve by subclassing; compiled models
    are cached by class name, so each variant needs its own."""
    plain = dressing_checks.variant_env()
    heavy = dressing_checks.variant_env(HOLD_MASS=0.02)
    for env in (plain, heavy):
        env.reset(seed=0)
    for env, mass in ((plain, Sleeve.HOLD_MASS), (heavy, 0.02)):
        held = env.sim.model.body_mass[env.sleeve.bodies][list(env.sleeve.held)]
        np.testing.assert_allclose(held, mass)
        env.close()


# --------------------------------------------------------------------------- reward terms
def test_dressing_reward_by_part_of_the_arm():
    base = {'forearm_in_sleeve': False, 'upperarm_in_sleeve': False, 'distance_to_hand': 0.3,
            'distance_along_forearm': 0.1, 'distance_along_upperarm': 0.05, 'forearm_length': 0.34,
            'upperarm_length': 0.26}
    assert dressing_reward(base) == -0.3
    assert dressing_reward(dict(base, forearm_in_sleeve=True)) == 0.1
    # past the forearm's length it is not on the forearm
    assert dressing_reward(dict(base, forearm_in_sleeve=True, distance_along_forearm=0.4)) == -0.3
    assert dressing_reward(dict(base, upperarm_in_sleeve=True)) == pytest.approx(0.39)
    assert dressing_reward(dict(base, upperarm_in_sleeve=True, distance_along_upperarm=0.3)) == 0.34


def test_progress_rises_as_a_sleeve_moves_up_the_arm():
    """A ring the size of the sleeve carried from beyond the hand to the shoulder."""
    forearm, upper = _unit(ELBOW - WRIST), _unit(SHOULDER - ELBOW)
    hand_end = WRIST - forearm * 2 * RADIUS
    before = [_on_arm(hand_end - forearm * k, forearm) for k in (0.20, 0.10, 0.02)]
    fore = [_on_arm(WRIST + (ELBOW - WRIST) * s, forearm) for s in (0.0, 0.25, 0.5, 0.75, 0.95)]
    over = [_on_arm(ELBOW + upper * k, upper) for k in (0.06, 0.10, 0.15, 0.20, 0.24)]
    assert not any(s['forearm_in_sleeve'] or s['upperarm_in_sleeve'] for s in before)
    assert all(s['forearm_in_sleeve'] and not s['upperarm_in_sleeve'] for s in fore)
    assert all(s['upperarm_in_sleeve'] for s in over)
    progress = [dressing_reward(s) for s in before + fore + over]
    assert np.all(np.diff(progress) > 0), progress
    assert progress[0] == pytest.approx(-0.2 + 0.0, abs=1e-6) and progress[-1] > 0.4
    # beside the arm: neither part is in it
    beside = _on_arm((WRIST + ELBOW) / 2 + np.array([0.0, 0.0, 0.2]), forearm)
    assert not beside['forearm_in_sleeve'] and dressing_reward(beside) < 0


def test_counted_cloth_forces():
    contact = lambda z, f: (0, np.array([0.0, 0.0, z]), np.array([f, 0.0, 0.0]), 0.0)
    forces = counted_cloth_forces([contact(0.9, 3.0), contact(0.97, 3.0), contact(0.9, 25.0), contact(0.5, 19.9)], 1.0)
    np.testing.assert_allclose(forces[:, 0], [3.0, 19.9])     # below the gripper less 5 cm, under 20 N
    assert counted_cloth_forces([], 1.0).shape == (0, 3)


def test_reward_terms(envs, first_base):
    env = envs('Jaco')
    u = env.unwrapped
    env.reset(seed=0)
    action = np.linspace(-1, 1, 7).astype(np.float32)
    obs, reward, _, _, info = env.step(action)
    terms = info['reward_terms']
    assert set(terms) == {'dressing', 'action', 'preferences'}
    assert reward == pytest.approx(sum(terms.values()))
    assert terms['action'] == pytest.approx(-0.01 * np.linalg.norm(action))
    assert terms['dressing'] == pytest.approx(dressing_reward(u.sleeve_state))
    speed = np.linalg.norm(u.sim.site_linear_velocity(u.ee_site))
    forces = np.linalg.norm(u.cloth_forces, axis=-1).sum()
    assert terms['preferences'] == pytest.approx(-0.25 * speed - 0.01 * forces)
    # upstream's penalty on the cloth's force, apart from the speed
    still = u.human_preferences(end_effector_velocity=0, dressing_forces=np.array([[3.0, 4.0, 0.0], [0, 0, 5.0]]))
    assert still == pytest.approx(-0.1)


def test_success_is_the_best_progress_so_far(envs, first_base):
    env = envs('Jaco')
    u = env.unwrapped
    env.reset(seed=0)
    info = env.step(np.zeros(7, dtype=np.float32))[4]
    assert info['task_success'] == 0 and info['reward_terms']['dressing'] < 0
    u.task_success = 0.45
    assert env.step(np.zeros(7, dtype=np.float32))[4]['task_success'] == 1


def test_the_sleeve_settles_where_the_grip_is_inside_the_robots_arm(envs, first_base):
    """Panda, seed 35: while the sleeve also collided with the robot (and hung 6.5 cm higher), it was
    squeezed inside the arm's fourth link and shook at over 5 m/s."""
    env = envs('Panda')
    u = env.unwrapped
    env.reset(seed=35)
    assert dressing_checks.vertex_speed(u) < 1.0 and dressing_checks.edge_stretch(u) < 0.2


@pytest.mark.parametrize('seed', range(8))
def test_the_sleeve_starts_off_the_arm(envs, first_base, seed):
    """As upstream's, where none of 40 resets had the forearm in the sleeve."""
    env = envs('Jaco')
    u = env.unwrapped
    env.reset(seed=seed)
    assert not u.sleeve_state['forearm_in_sleeve'] and not u.sleeve_state['upperarm_in_sleeve']
    centre = np.concatenate(u.sleeve.triangle_points()).mean(0) - u.sim.data.site_xpos[u.ee_site]
    # towards the hand's end, as upstream's (mean x, y, z there -0.006, -0.076, -0.175; the port's hangs
    # about 5 cm lower), and well below the 5 cm under which upstream's force rule counts a contact. The sleeve is still swinging when the
    # settle ends, mostly along y; over 40 resets y was -0.12 to 0.00 and z -0.23 to -0.21
    assert abs(centre[0]) < 0.06 and -0.15 < centre[1] < 0.03 and -0.26 < centre[2] < -0.18, centre


# --------------------------------------------------------------------------- scripted motions
def test_pulling_the_sleeve_away_from_the_arm_loses_reward(envs, first_base):
    env = envs('Jaco')
    u = env.unwrapped
    env.reset(seed=1)
    start = u.sim.data.site_xpos[u.ee_site].copy()
    away = _unit(start - u.sim.data.xpos[u.wrist_id])
    u.sim.substep_hooks.pop()             # the anchor moves where this test says
    progress = []
    for k in range(20):
        u.sleeve.move_anchor(start + away * 0.01 * (k + 1))
        info = env.step(np.zeros(7, dtype=np.float32))[4]
        progress.append(info['reward_terms']['dressing'])
        assert not info['forearm_in_sleeve'] and not info['upperarm_in_sleeve']
    assert progress[-1] < progress[4] < 0 and progress[-1] < progress[0] - 0.1


def _cloth_contacts(u):
    """The sleeve's contacts with the person right now, read from MuJoCo's contact list (not through
    ``Sim.flex_contacts``, which the env itself uses), split into those with the dressed arm (the left
    upper arm, forearm and hand) and with the rest of the person: two lists of (geom, point, force, distance)."""
    m, d = u.sim.model, u.sim.data
    arm_bodies = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'human/left_' + part)
                  for part in ('upperarm', 'forearm', 'hand')}
    person = set(u.human_geoms)
    wrench = np.zeros(6)
    arm, rest = [], []
    for i in range(d.ncon):
        c = d.contact[i]
        side = 0 if c.flex[0] == u.sleeve.flex_id else 1 if c.flex[1] == u.sleeve.flex_id else None
        if side is None or c.efc_address < 0 or int(c.geom[1 - side]) not in person:
            continue
        geom = int(c.geom[1 - side])
        mujoco.mj_contactForce(m, d, i, wrench)
        force = c.frame.reshape(3, 3).T @ wrench[:3]
        (arm if m.geom_bodyid[geom] in arm_bodies else rest).append(
            (geom, c.pos.copy(), force if side == 0 else -force, float(c.dist)))
    return arm, rest


def _cloth_force_split(u):
    """The sleeve's force on the dressed arm and on the rest of the person right now, from
    ``_cloth_contacts``, in N: (all of the arm's, all of the rest's, the arm's counted, the rest's
    counted). Counted is what upstream's rule keeps: contacts below the end effector less 5 cm, each under 20 N."""
    height = u.sim.data.site_xpos[u.ee_site][2]
    arm, rest = _cloth_contacts(u)
    raw = lambda contacts: float(sum(np.linalg.norm(c[2]) for c in contacts))
    counted = lambda contacts: float(np.linalg.norm(counted_cloth_forces(contacts, height), axis=-1).sum())
    return raw(arm), raw(rest), counted(arm), counted(rest)


def test_the_robot_can_pull_the_sleeve_onto_the_arm(envs):
    """The scripted controller (IK along the arm, actions to the next waypoint) dresses the arm: the
    task can be done with the robot's reach and servos. Cloth is sensitive to small differences, so
    two of three seeds are asked for. In every step, the cloth's contacts with the dressed arm that
    upstream's rule counts (below the end effector less 5 cm, each under 20 N) are read from MuJoCo and
    compared with the observation and the reward that same ``step()`` returned: they, with the counted
    contacts of the rest of the person, are the observation's force and the penalty's."""
    env = envs('Jaco').unwrapped
    dressed = 0
    for seed in (1, 2, 3):
        felt = []          # per step: counted force on the arm, on the rest of the person, the observation's

        def feel(e, row):
            _, _, arm, rest = _cloth_force_split(e)
            speed = np.linalg.norm(e.sim.site_linear_velocity(e.ee_site))
            felt.append((arm, rest, row['obs'][-1]))
            # this step's observation and reward carry that force, the arm's part and the rest's
            assert row['obs'][-1] == pytest.approx(arm + rest, rel=1e-4, abs=1e-6)
            assert row['reward_terms']['preferences'] == pytest.approx(-0.25 * speed - 0.01 * (arm + rest), abs=1e-6)
        rows = dressing_checks.drive(env, seed, record=feel)
        arm, rest, observed = np.array(felt).T
        # the sleeve on the arm is felt: steps where the arm's counted contacts are all there is, and
        # the observation and the penalty are exactly theirs
        only_arm = (arm > 1.0) & (rest == 0.0)
        assert only_arm.sum() >= 10 and arm.max() > 5.0, (only_arm.sum(), arm.max())
        np.testing.assert_allclose(observed[only_arm], arm[only_arm], rtol=1e-4)
        progress = [r['progress'] for r in rows]
        assert progress[0] < 0.1 and max(r['cloth_force_on_human_newtons'] for r in rows) < CLOTH_FORCE_LIMIT
        if rows[-1]['task_success']:
            dressed += 1
            forearm = next(i for i, r in enumerate(rows) if r['forearm_in_sleeve'])
            upper = next(i for i, r in enumerate(rows) if r['upperarm_in_sleeve'])
            assert forearm < upper and max(progress) >= 0.4
            assert rows[-1]['reward'] > rows[0]['reward'] + 0.35
    assert dressed >= 2


def test_a_contact_with_the_arm_changes_the_reward_by_its_force(envs, first_base):
    """Two states of the same step differ in one counted contact on the dressed arm: the observation's
    force and the preference term differ by that contact's force, 0.01 times it for the reward."""
    env = envs('Jaco')
    u = env.unwrapped
    env.reset(seed=0)
    forearm = [g for g in u.human_geoms if u.sim.model.body(u.sim.model.geom_bodyid[g]).name == 'human/left_forearm']
    height = u.sim.data.site_xpos[u.ee_site][2]
    contact = lambda force, z: (forearm[0], np.array([0.0, 0.0, z]), np.array([force, 0.0, 0.0]), -0.001)
    reward = {}
    for name, contacts in (('none', []), ('one', [contact(6.0, height - 0.10)])):
        u.sleeve.contacts = lambda geoms, contacts=contacts: contacts
        u._sense()
        reward[name] = (u._get_obs()[-1], u.reward_terms(np.zeros(7))['preferences'], u.total_force_on_human)
    del u.sleeve.contacts
    assert reward['none'][0] == 0.0 and reward['one'][0] == pytest.approx(6.0)
    assert reward['one'][1] - reward['none'][1] == pytest.approx(-0.01 * 6.0)
    assert reward['one'][2] - reward['none'][2] == pytest.approx(6.0)
    # above the end effector less 5 cm the same contact does not count
    u.sleeve.contacts = lambda geoms: [contact(6.0, height - 0.04)]
    u._sense()
    del u.sleeve.contacts
    assert u._get_obs()[-1] == 0.0 and u.cloth_force_newtons == pytest.approx(6.0)


# --------------------------------------------------------------------------- stability and force bound
def _rollout(env, seed, steps=200, each_step=None):
    """200 random actions (``action_space.sample`` after ``action_space.seed(seed)``). Returns the
    largest cloth force on the person at the control steps (what ``step`` reports) and over the physics
    substeps (``Simulator.on_substep``), both in N. ``each_step(unwrapped env, obs, info)`` is called
    after every step."""
    u = env.unwrapped
    env.reset(seed=seed)
    env.action_space.seed(seed)
    watch = dressing_checks.SubstepPeak(u)
    u.sim.on_substep = watch
    warnings_before = [w.number for w in u.sim.data.warning]
    at_control_steps = 0.0
    for step in range(steps):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.isfinite(obs).all() and np.isfinite(reward) and not terminated
        assert truncated == (step == 199)
        if each_step is not None:
            each_step(u, obs, info)
        assert info['total_force_on_human_newtons'] < FORCE_LIMIT
        at_control_steps = max(at_control_steps, info['cloth_force_on_human_newtons'])
        assert at_control_steps < CLOTH_FORCE_LIMIT and watch.peak < CLOTH_FORCE_LIMIT, (
            step, at_control_steps, watch.peak)
        q = u.sim.data.qpos[u.robot.qadr]
        assert np.all(q > u.robot.lower - JOINT_LIMIT_TOL) and np.all(q < u.robot.upper + JOINT_LIMIT_TOL)
        assert np.isfinite(u.sim.data.qpos).all() and dressing_checks.vertex_speed(u) < 30.0
        # the edges are soft: a sleeve caught on the person and dragged off stretches (up to 4.2 in
        # these actions' 60 episodes); cloth flying apart read 15 and more
        assert dressing_checks.edge_stretch(u) < 10.0
    u.sim.on_substep = None
    assert [w.number for w in u.sim.data.warning] == warnings_before
    return at_control_steps, watch.peak


@pytest.mark.parametrize('robot, seed', ROLLOUTS)
def test_random_rollout_200_steps(envs, first_base, robot, seed):
    _rollout(envs(robot), seed)


def test_stretch_seed_5_keeps_dragging_the_sleeve_across_the_thighs(envs, first_base):
    """The episode with the largest cloth force of the 60 first measured: Stretch, seed 5, this action
    stream (the base moves the gripper half a metre and the sleeve is pulled across the person's thighs,
    hub ``spike.txt``). On the jetson it reads 212.18 N at the control steps and 219.63 N over the physics
    substeps (hub ``files/2026-12-12-card72-review1/regression_stretch5.txt``). It stays a regression of
    the bound: the forces must stay large enough that the bound is tested (above 100 N), and under it.

    It is also the negative case of the scripted test's arm check: in the 32 steps of this episode with
    more than 100 N of cloth force the dressed arm has no contact with the sleeve; the force is on the
    rest of the person (read from MuJoCo as in ``_cloth_contacts``; the body of the largest substep
    reading is the left thigh, hub ``regression_stretch5.txt``), it reaches the observation (upstream's
    rule counts every part of the person; the penalty is checked in the scripted Jaco episodes and
    ``test_a_contact_with_the_arm_changes_the_reward_by_its_force``, not in this episode), and the
    "only the arm's contacts" steps of ``test_the_robot_can_pull_the_sleeve_onto_the_arm`` are none of
    them. The values above are in the docstring and the hub files; the test asserts that both readings are
    above 100 N and under the bound."""
    seen = []
    at_control_steps, over_substeps = _rollout(
        envs('Stretch'), 5, each_step=lambda u, obs, info: seen.append(
            (info['cloth_force_on_human_newtons'], obs[-1]) + _cloth_force_split(u)))
    assert 100.0 < at_control_steps < CLOTH_FORCE_LIMIT and 100.0 < over_substeps < CLOTH_FORCE_LIMIT, (
        at_control_steps, over_substeps)
    cloth, observed, arm, rest, arm_counted, rest_counted = np.array(seen).T
    large = cloth > 100.0
    assert large.sum() >= 10, large.sum()
    np.testing.assert_allclose(arm[large], 0.0, atol=1e-6)
    np.testing.assert_allclose(rest[large], cloth[large], rtol=1e-4)
    np.testing.assert_allclose(observed, arm_counted + rest_counted, rtol=1e-4, atol=1e-6)
    only_arm = (arm_counted > 1.0) & (rest_counted == 0.0)
    assert not only_arm[large].any() and rest_counted[large].max() > 10.0, rest_counted[large].max()


@pytest.mark.slow
@pytest.mark.parametrize('robot', ROBOTS)
def test_random_rollouts_independent_seeds(envs, robot):
    """Seeds 100-119 were not looked at when the bound was chosen (it was fixed before they were run;
    ``tools/dressing_checks.py rollout --first-seed 100 --seeds 20`` ran all 20, hub
    ``files/2026-12-12-card72-review1/``). The first ten per robot here, the force bound over the
    substeps and at the control steps."""
    for seed in INDEPENDENT_SEEDS[:10]:
        _rollout(envs(robot), seed)


# --------------------------------------------------------------------------- upstream's values
def test_sleeve_on_arm_matches_upstream():
    cases = _read('sleeve.jsonl.gz')
    assert len(cases) == 300
    flags = np.zeros(2, dtype=int)
    for c in cases:
        r = c['radius']
        out = sleeve_on_arm(c['triangle1'], c['triangle2'], c['shoulder'], c['elbow'], c['wrist'], r, r, r)
        for key, value in c['out'].items():
            if key.endswith('in_sleeve'):
                assert out[key] == value, (key, c)
            else:
                assert out[key] == pytest.approx(value, abs=1e-9), key
        flags += [c['out']['forearm_in_sleeve'], c['out']['upperarm_in_sleeve']]
    assert flags.min() > 30 and flags.max() < 270        # both answers are exercised


@pytest.mark.parametrize('recorded', _read('resets.jsonl.gz'), ids=lambda r: 'seed%d' % r['seed'])
def test_reset_matches_upstream(envs, recorded):
    """With upstream's person: the arm where upstream's is (in the robot's base frame), the same base
    pose and gripper orientation, observations of the same length."""
    env = envs('Jaco')
    u = env.unwrapped
    draws = dict(gender=recorded['gender'], impairment=recorded['impairment'], limit_scale=recorded['limit_scale'],
                 strength=1.0, tremors=np.zeros(10), skin_value=0.6)
    obs, info = env.reset(seed=recorded['seed'], options={'human_draws': draws})
    upstream = np.array(recorded['obs'])
    assert obs.shape == upstream.shape
    np.testing.assert_allclose(obs[14:23], upstream[14:23], atol=1e-3)
    sign = np.sign(np.dot(obs[3:7], upstream[3:7]))       # q and -q are one rotation
    np.testing.assert_allclose(sign * obs[3:7], upstream[3:7], atol=0.02)
    np.testing.assert_allclose(info['robot_base_pos'], recorded['base_pos'], atol=1e-3)
    assert abs(np.dot(info['robot_base_quat'], recorded['base_quat_xyzw'])) == pytest.approx(1.0, abs=1e-5)
    # the gripper starts within upstream's box round (0.45, -0.3, 1.0), to the IK's tolerance
    assert np.all(np.abs(u.sim.data.site_xpos[u.ee_site] - [0.45, -0.3, 1.0]) < 0.06)
    # no cloth force in a reset's observation, as upstream's
    assert obs[-1] == upstream[-1] == 0.0
    params = human_params(recorded['gender'])
    assert params.hand_radius == pytest.approx(recorded['hand_radius'])
