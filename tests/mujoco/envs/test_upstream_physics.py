"""Card #85: ScratchItchJaco on upstream Assistive Gym's physics (fb799c3), built the MuJoCo way.

Masses, gravity compensation, actuator gains and limits, the human's impairments and joint
limits, self-collision, the observed tool link, a gravity test and the 100 x 200 force bound.
Upstream values are quoted from its code (``git show fb799c3:assistive_gym/envs/...``).
"""
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import mujoco

from assistive_mujoco.core.sim import SERVO_SOLIMP, SimulationUnstable
from assistive_mujoco.core.transforms import to_frame, wxyz_to_xyzw
from assistive_mujoco.envs import human_creation as human_mod
from assistive_mujoco.envs.human_creation import SeatedPoser, upstream_self_collision
from assistive_mujoco.envs.human_params import RIGHT_ARM_JOINTS, human_params
from assistive_mujoco.envs.scratch_itch_envs import ScratchItchJacoEnv
from assistive_mujoco.envs.agents.tool import Scratcher as scratcher

from conftest import REPO

JACO_URDF = os.path.join(REPO, 'legacy', 'assistive_gym', 'envs', 'assets', 'jaco', 'j2s7s300_gym.urdf')
FORCE_LIMIT = 1000.0  # N, the card #44 threshold


def _body(model, name):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    assert bid >= 0, name
    return bid


def _subtree(model, root):
    out = []
    for b in range(model.nbody):
        x = b
        while x not in (0, root):
            x = model.body_parentid[x]
        if x == root:
            out.append(b)
    return out


def _reset_with(env, impairment, limit_scale=1.0, strength=1.0, tremors=None, gender='male'):
    draws = dict(gender=gender, impairment=impairment, limit_scale=limit_scale, strength=strength,
                 tremors=np.zeros(10) if tremors is None else np.asarray(tremors, dtype=np.float64))
    return env.reset(seed=1, options={'human_draws': draws})


# --------------------------------------------------------------------------- masses
@pytest.mark.parametrize('gender', ['male', 'female'])
def test_real_masses(gender):
    """Robot links have the URDF's masses, human bodies the reference's ``m * fraction`` (78.4 /
    62.5 kg in total), the tool upstream's 3 x 0.1 kg. Nothing is made massless."""
    model = ScratchItchJacoEnv.compiled_model(gender)
    urdf = ET.parse(JACO_URDF).getroot()
    for link in urdf.findall('link'):
        mass = link.find('inertial/mass')
        if mass is None:
            continue
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'robot/' + link.get('name'))
        if bid < 0:
            continue  # links MuJoCo's importer merged (none with mass expected)
        assert model.body_mass[bid] == pytest.approx(float(mass.get('value')), rel=1e-9), link.get('name')
    params = human_params(gender)
    total = 0.0
    for b in params.bodies:
        bid = _body(model, human_mod.PREFIX + b.name)
        assert model.body_mass[bid] == pytest.approx(b.mass_fraction * params.mass, rel=1e-9), b.name
        assert model.body_mass[bid] > 0 or b.mass_fraction == 0
        total += model.body_mass[bid]
    assert total == pytest.approx(78.4 if gender == 'male' else 62.5, rel=1e-9)
    tool = _body(model, scratcher.BODY)
    assert model.body_mass[tool] == pytest.approx(0.3, rel=1e-9)
    # the right arm's four moving bodies (upstream links 2, 5, 7, 9): 0.05, 0.033, 0.019, 0.0065 of m
    for name, frac in (('right_pecs', 0.05), ('right_upperarm', 0.033), ('right_forearm', 0.019), ('right_hand', 0.0065)):
        assert model.body_mass[_body(model, human_mod.PREFIX + name)] == pytest.approx(frac * params.mass, rel=1e-9)


@pytest.mark.parametrize('gender', ['male', 'female'])
def test_gravity_compensation_where_upstream_zeroes_gravity(gender):
    """Upstream ScratchItchEnv.reset: robot.set_gravity(0, 0, 0) (fixed base), human.set_gravity,
    tool.set_gravity. Here gravcomp = 1 on exactly those bodies; nothing else is compensated."""
    model = ScratchItchJacoEnv.compiled_model(gender)
    robot = set(_subtree(model, _body(model, 'robot/root')))
    human = set(_subtree(model, _body(model, human_mod.PREFIX + 'chest')))
    tool = set(_subtree(model, _body(model, scratcher.BODY)))
    assert tool <= robot  # the tool is welded to the end effector
    for b in range(1, model.nbody):
        expected = 1.0 if b in robot | human else 0.0
        assert model.body_gravcomp[b] == expected, model.body(b).name
    np.testing.assert_array_equal(model.opt.gravity, [0, 0, -9.81])


# --------------------------------------------------------------------------- gravity
def _drift(env, steps=20):
    m, d = env.sim.model, env.sim.data
    hand = _body(m, human_mod.PREFIX + 'right_hand')
    ee = env.ee_site
    hand0, ee0 = d.xpos[hand].copy(), d.site_xpos[ee].copy()
    for _ in range(steps):
        env.step(np.zeros(7, dtype=np.float32))
    return float(np.linalg.norm(d.xpos[hand] - hand0)), float(np.linalg.norm(d.site_xpos[ee] - ee0))


def test_gravity_compensated_bodies_hold_uncompensated_fall(env):
    """With zero actions for 2 s, the compensated arm and the person's right arm stay put
    (the servos send the measured angles, as upstream's take_step does). Turn gravcomp off
    and the 1 N m servos cannot hold them: both fall."""
    _reset_with(env, 'none')
    hand_moved, ee_moved = _drift(env)
    assert hand_moved < 1e-4 and ee_moved < 1e-4, (hand_moved, ee_moved)
    _reset_with(env, 'none')
    m = env.sim.model
    m.body_gravcomp[:] = 0.0
    try:
        hand_moved, ee_moved = _drift(env)
    finally:
        env.close()  # the model was changed; never reuse it
    assert hand_moved > 0.05 and ee_moved > 0.05, (hand_moved, ee_moved)


def test_world_gravity_acts_on_a_free_body():
    """The scene's options give an uncompensated free body g = 9.81 m/s^2."""
    from assistive_mujoco.core import scene
    spec = scene.new_world(ScratchItchJacoEnv.TIME_STEP, (0, 0, ScratchItchJacoEnv.GRAVITY))
    body = spec.worldbody.add_body(pos=[0, 0, 1])
    body.add_freejoint()
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.05, 0, 0], mass=1.0)
    model = spec.compile()
    data = mujoco.MjData(model)
    for _ in range(25):  # 0.5 s
        mujoco.mj_step(model, data)
    assert data.qvel[2] == pytest.approx(-9.81 * 0.5, rel=1e-9)


# --------------------------------------------------------------------------- actuators
def _servo(env, a):
    """The coupled servo of actuator a (card #102): rate, force limit (the dof's friction loss,
    which bounds the row) and the actuator's force range. The actuator itself applies no force."""
    m = env.sim.model
    assert m.actuator_gainprm[a, 0] == 0 and np.all(m.actuator_biasprm[a, :3] == 0)
    dof = m.jnt_dofadr[m.actuator_trnid[a, 0]]
    np.testing.assert_array_equal(m.dof_solimp[dof], SERVO_SOLIMP)
    return env.sim.servo_rate[a], m.dof_frictionloss[dof], tuple(m.actuator_forcerange[a])


def test_robot_actuators_are_upstreams(env):
    """Upstream Robot.motor_gains = 0.05 and motor_forces = 1.0 at a 0.02 s step: velocity target
    2.5 (q* - q), at most 1 N m. Coupled servo rows with rate 2.5 /s and bound 1 N m; the
    actuators hold the targets (ctrl) and apply no force."""
    env.reset(seed=0)
    m = env.sim.model
    assert env.servo_rule == 'coupled'
    assert len(env.robot_actuators) == 7
    for a in env.robot_actuators:
        rate, force, fr = _servo(env, a)
        assert rate == pytest.approx(2.5, rel=1e-12) and force == 1.0
        assert fr == (-1.0, 1.0)
        assert m.actuator_ctrllimited[a]
        assert m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
        assert m.dof_armature[m.jnt_dofadr[m.actuator_trnid[a, 0]]] == 0.0  # as the URDF and upstream


@pytest.mark.parametrize('impairment,strength,rate,force', [
    ('none', 1.0, 0.5, 1.0), ('weakness', 0.4, 0.5, 0.4), ('limits', 1.0, 0.5, 1.0), ('tremor', 1.0, 2.5, 1.0)])
def test_human_servos_follow_the_impairment(env, impairment, strength, rate, force):
    """Upstream setup_joints(reactive_force=1, reactive_gain=0.01): gain 0.01 (rate 0.5 /s),
    force 1 * strength, target the seated pose. A tremor human is driven by take_step instead
    with Human.motor_gains 0.05 and motor_forces 1.0."""
    _reset_with(env, impairment, limit_scale=0.8 if impairment == 'limits' else 1.0, strength=strength)
    m, d = env.sim.model, env.sim.data
    for a in env.human_actuators:
        r, f, fr = _servo(env, a)
        assert r == pytest.approx(rate, rel=1e-12) and f == pytest.approx(force, rel=1e-12)
        assert fr == pytest.approx((-force, force))
    np.testing.assert_array_equal(d.ctrl[env.human_actuators], d.qpos[env.human_qadr])


def test_tremor_targets_alternate(env):
    """Upstream take_step: target = seated pose + tremors * (+1 if iteration is even else -1)."""
    tremors = np.deg2rad(np.linspace(-10, 10, 10))
    _reset_with(env, 'tremor', tremors=tremors)
    seated = env.human_target_angles.copy()
    for i in range(1, 5):
        env.step(np.zeros(7, dtype=np.float32))
        sign = 1.0 if i % 2 == 0 else -1.0
        np.testing.assert_allclose(env.sim.data.ctrl[env.human_actuators], seated + sign * tremors, atol=0, rtol=0)


@pytest.mark.parametrize('module,name', [('scratch_itch_envs', 'ScratchItchJacoEnv'),
                                         ('feeding_envs', 'FeedingJacoEnv'),             # head live: another person
                                         ('bed_bathing_envs', 'BedBathingJacoEnv')])     # lying person, right arm live
def test_assigning_the_envs_tremors_and_targets_reaches_the_servos(module, name):
    """Card #118 review round 3. At ``25cab20`` ``ScratchItchEnv`` read ``self.tremors`` and
    ``self.human_target_angles`` to set the person's servo targets, so assigning either after a reset
    changed the next step, and so did ``self.human_actuators``, the servo ids those targets are written to. After
    the move the env kept copies of the arrays ``Human`` holds: editing them in place still worked, an assignment
    reached nothing. They now read and write the current person's. ``env.impairment`` decides whether the
    offsets are written at all (review round 3, found by a reviewer reading the code: the audit perturbed numbers
    only); the last blocks assign it."""
    import importlib
    env = getattr(importlib.import_module('assistive_mujoco.envs.' + module), name)()
    try:
        n, _ = env.human_tremor_spec()
        env.reset(seed=1, options={'human_draws': {'impairment': 'none', 'tremors': np.zeros(n)}})
        first_person = env.human
        assert env.tremors is env.human.tremors and env.human_target_angles is env.human.target_angles
        env.reset(seed=1, options={'human_draws': {'impairment': 'tremor', 'tremors': np.full(n, 0.1)}})
        # the person is another object after this reset in the mouth and bed tasks (a tremor person has live joints
        # the others do not), the same one in the Scratch Itch task: nothing stale either way
        assert env.tremors is env.human.tremors and env.human_target_angles is env.human.target_angles
        if module != 'scratch_itch_envs':
            assert env.human is not first_person
        assert len(env.tremors) == n == len(env.human_target_angles)
        seated = env.human_target_angles.copy()
        action = np.zeros(env.action_space.shape[0], dtype=np.float32)

        def step():
            """The servo targets of the person after one step, and the sign upstream's take_step used."""
            env.step(action)
            return env.sim.data.ctrl[env.human.actuators].copy(), 1.0 if env.iteration % 2 == 0 else -1.0

        env.tremors = np.zeros(n)                       # an assignment: no tremor offset at all
        ctrl, sign = step()
        np.testing.assert_array_equal(ctrl, seated)
        env.tremors = np.full(n, 0.3)
        ctrl, sign = step()
        np.testing.assert_allclose(ctrl, seated + sign * 0.3, atol=1e-12, rtol=0)
        env.human_target_angles = seated + 0.05         # an assignment of the targets
        ctrl, sign = step()
        np.testing.assert_allclose(ctrl, seated + 0.05 + sign * 0.3, atol=1e-12, rtol=0)
        env.tremors[:] = 0.1                            # an edit in place, as before
        ctrl, sign = step()
        np.testing.assert_allclose(ctrl, seated + 0.05 + sign * 0.1, atol=1e-12, rtol=0)
        # ``ctrl``, ``sign``: the targets of the last step. The sign alternates, so a step that wrote the offsets
        # would give ``seated + 0.05 - sign * 0.1``; the env's impairment decides whether it does
        env.impairment = 'none'
        env.step(action)
        np.testing.assert_array_equal(env.sim.data.ctrl[env.human.actuators], ctrl)      # nothing was written
        assert not np.allclose(ctrl, seated + 0.05 - sign * 0.1, atol=1e-12, rtol=0)
        env.impairment = 'tremor'                       # and back: the offsets are driven again
        ctrl, sign = step()
        np.testing.assert_allclose(ctrl, seated + 0.05 + sign * 0.1, atol=1e-12, rtol=0)
        if n > 1:                                       # the servo ids: an assignment moves the writes
            order = env.human.actuators[::-1].copy()
            env.human_actuators = order
            env.step(action)
            sign = 1.0 if env.iteration % 2 == 0 else -1.0
            expected = seated + 0.05 + sign * 0.1
            assert not np.allclose(expected, expected[::-1])     # precondition: the reversed order is distinguishable
            np.testing.assert_allclose(env.sim.data.ctrl[order], expected, atol=1e-12, rtol=0)
    finally:
        env.close()


def test_non_tremor_human_targets_stay(env):
    _reset_with(env, 'weakness', strength=0.3)
    seated = env.sim.data.ctrl[env.human_actuators].copy()
    for _ in range(3):
        env.step(env.action_space.sample())
        np.testing.assert_array_equal(env.sim.data.ctrl[env.human_actuators], seated)


def _servo_row(env, dof):
    d = env.sim.data
    rows = [i for i in range(d.nefc) if d.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF and d.efc_id[i] == dof]
    assert len(rows) == 1
    return rows[0]


def test_servo_reaches_its_velocity_target_in_one_step(env):
    """Bullet's motor row (card #102): one physics step drives the joint velocity to rate (q* - q)
    when that needs less than the force limit, and holds the other joints at their targets."""
    _reset_with(env, 'none')
    sim, d = env.sim, env.sim.data
    q = env.robot_joint_angles()
    d.ctrl[env.robot_actuators] = q
    d.ctrl[env.robot_actuators[6]] = q[6] + 0.01          # wrist: 0.025 rad/s needs little torque
    sim.forward()
    sim.physics_step()
    v = d.qvel[env.robot_dofadr]
    assert abs(d.efc_force[_servo_row(env, env.robot_dofadr[6])]) < 1.0      # not at the limit
    assert v[6] == pytest.approx(2.5 * 0.01, rel=1e-3)   # the row is nearly hard (SERVO_SOLIMP)
    assert np.abs(v[:6]).max() < 1e-5
    assert np.abs(d.qvel[env.human_dofadr]).max() < 1e-5


def test_saturated_servo_pushes_at_its_limit_against_held_joints(env):
    """A target the force limit cannot reach in one step: the row's force is exactly the limit
    (impulse force x dt), and the other servos hold their joints, so joint 1 accelerates against
    about its locked inertia M_11, as upstream's did (card #85: implied 0.763 kg m^2, locked 0.746),
    not its free inertia 1 / (M^-1)_11."""
    _reset_with(env, 'none')
    sim, m, d = env.sim, env.sim.model, env.sim.data
    q = env.robot_joint_angles()
    d.ctrl[env.robot_actuators] = q
    d.ctrl[env.robot_actuators[0]] = q[0] + 0.25
    sim.forward()
    full = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, full)
    dof = env.robot_dofadr[0]
    locked = full[dof, dof]
    free = 1.0 / np.linalg.inv(full)[dof, dof]
    sim.physics_step()
    assert d.efc_force[_servo_row(env, dof)] == pytest.approx(1.0, abs=1e-9)
    implied = 1.0 * env.time_step / d.qvel[dof]
    assert implied == pytest.approx(locked, rel=0.05), (implied, locked, free)
    assert abs(implied - locked) < 0.2 * abs(free - locked)


def test_live_arm_holds_under_a_push(env):
    """Card #81 found the port's arm gave way 28-30 mm under a 2 N push where upstream's moved at
    most 0.29 mm: a blocked Bullet motor pushes up to its force limit without needing an angle
    error. A 2 N push on the forearm for 1 s (zero action, strength 1, contacts not involved)
    moves the coupled servos' live joints by less than 1e-3 rad; card #85's independent rule
    lets them move more than 0.02 rad."""
    moved = {}
    for rule in ('coupled', 'independent'):
        e = env if rule == 'coupled' else ScratchItchJacoEnv(servo_rule=rule)
        try:
            _reset_with(e, 'none')
            m, d = e.sim.model, e.sim.data
            forearm = _body(m, 'human/right_forearm')
            q0 = d.qpos[e.human_qadr].copy()
            d.xfrc_applied[forearm, :3] = (0.0, 0.0, -2.0)
            worst = 0.0
            for _ in range(10):
                e.step(np.zeros(7, dtype=np.float32))
                worst = max(worst, float(np.abs(d.qpos[e.human_qadr] - q0).max()))
            d.xfrc_applied[:] = 0
            moved[rule] = worst
        finally:
            if e is not env:
                e.close()
    print('live arm moved under a 2 N push (rad):', moved)
    assert moved['coupled'] < 1e-3 and moved['independent'] > 0.02, moved


def test_servo_reference_fast_path_equals_general_path(env):
    """Simulator._servo_reference writes the servo rows' reference accelerations by their position
    (efc rows ne .. ne + nf - 1, in dof order) when the servo dofs are exactly the dofs with friction
    loss, and by searching efc_type / efc_id otherwise. Both give the same values, with contacts
    present, and a servo with limit 0 (no row) falls back to the search."""
    for seed in (3, 15):
        env.reset(seed=seed)
        env.action_space.seed(seed)
        sim = env.sim
        m, d = sim.model, sim.data
        assert sim._servo_rows is not None
        for _ in range(30):
            env.step(env.action_space.sample())
        mujoco.mj_step1(m, d)
        sim._servo_reference()
        fast = d.efc_aref[:d.nefc].copy()
        rows, sim._servo_rows = sim._servo_rows, None
        sim._servo_reference()
        np.testing.assert_array_equal(d.efc_aref[:d.nefc], fast)
        sim._servo_rows = rows
        mujoco.mj_step2(m, d)
    sim.set_servos(env.human_actuators[:1], 0.5, 0.0)      # no row for this servo
    assert sim._servo_rows is not None and len(sim._servo_rows[0]) == 16
    sim.forward()
    assert sim.data.nf == 16


def test_independent_rule_damping_follows_the_configuration():
    """Card #85's rule, kept for comparisons: kv = I_j / dt with I_j = 1 / (M^-1)_jj at the current
    state, refreshed every control step."""
    env = ScratchItchJacoEnv(servo_rule='independent')
    try:
        env.reset(seed=4)
        assert not env.sim.has_servos
        for _ in range(5):
            env.step(env.action_space.sample())
            env.refresh_servo_damping()
            m, d = env.sim.model, env.sim.data
            full = np.zeros((m.nv, m.nv))
            mujoco.mj_fullM(m, d, full)
            inertia = 1.0 / np.diag(np.linalg.inv(full))
            for a, dof in zip(env.servo_ids, env.servo_dofs):
                kp = m.actuator_gainprm[a, 0]
                assert m.actuator_biasprm[a, 1] == pytest.approx(-kp)
                assert -m.actuator_biasprm[a, 2] == pytest.approx(inertia[dof] / env.time_step, rel=1e-12)
                assert kp / -m.actuator_biasprm[a, 2] == pytest.approx(env.servo_rate[a], rel=1e-12)
                assert m.dof_frictionloss[dof] == 0
    finally:
        env.close()


def test_servo_rule_is_checked():
    with pytest.raises(ValueError):
        ScratchItchJacoEnv(servo_rule='stiff')


def count_double_reversals(env, seeds, steps):
    """Double velocity reversals (+, -, + over three substeps of one control step, above 0.05
    rad/s) of the robot's and the live human joints, under random actions, read through
    Simulator.on_substep (so with the env's own servo rule and joint clamp)."""
    robot = human = 0
    for seed in seeds:
        env.reset(seed=seed)
        env.action_space.seed(seed)
        sim = env.sim
        d = sim.data
        vs = []
        sim.on_substep = lambda: vs.append(d.qvel.copy())
        try:
            for _ in range(steps):
                env.step(env.action_space.sample())
        finally:
            sim.on_substep = None
        blocks = np.array(vs).reshape(steps, sim.n_substeps, -1)
        sg = np.sign(blocks) * (np.abs(blocks) > 0.05)
        flips = sg[:, 1:] * sg[:, :-1] < 0
        dbl = (flips[:, 1:] & flips[:, :-1]).sum(axis=(0, 1))
        robot += int(dbl[env.robot_dofadr].sum())
        human += int(dbl[env.human_dofadr].sum())
    return robot, human


def test_servos_do_not_chatter(env):
    """Within a control step (constant targets) no joint velocity reverses twice (+, -, + over
    three substeps, above 0.05 rad/s), on 5 seeds x 100 random steps. Card #85 log: with kv from
    the mass-matrix diagonal, or fixed for an episode, thousands of such reversals. The coupled
    rule's reversals over 30 seeds x 200 steps happen where the tool or a finger bounces on the
    wheelchair or the person (hub card #102 record)."""
    robot, human = count_double_reversals(env, range(5), 100)
    assert robot + human <= 5, (robot, human)


# --------------------------------------------------------------------------- human
def test_seated_pose_is_upstreams_clipped_pose():
    """Upstream setup_joints: right shoulder x 30, elbows -90, hips x -90, knees 80 degrees, every
    other joint 0, each clipped to its (limit_scale-scaled) range."""
    model = ScratchItchJacoEnv.compiled_model('male')
    poser = SeatedPoser('male', model, RIGHT_ARM_JOINTS)
    a = poser.seated_angles(1.0)
    deg = {k: np.rad2deg(v) for k, v in a.items()}
    assert deg['j_right_shoulder_x'] == pytest.approx(30) and deg['j_right_elbow'] == pytest.approx(-90)
    assert deg['j_left_elbow'] == pytest.approx(-90) and deg['j_right_knee'] == pytest.approx(80)
    assert deg['j_right_hip_x'] == pytest.approx(-90) and deg['j_left_hip_x'] == pytest.approx(-90)
    assert deg['j_left_shoulder_x'] == pytest.approx(-5)       # range [-198, -5]: 0 is clipped
    b = {k: np.rad2deg(v) for k, v in poser.seated_angles(0.55).items()}
    assert b['j_right_elbow'] == pytest.approx(-128 * 0.55) and b['j_left_elbow'] == pytest.approx(-128 * 0.55)
    assert b['j_left_shoulder_x'] == pytest.approx(-5 * 0.55) and b['j_right_shoulder_x'] == pytest.approx(30)
    assert b['j_right_knee'] == pytest.approx(80)               # leg limits are not scaled
    others = set(a) - {'j_right_shoulder_x', 'j_right_elbow', 'j_left_elbow', 'j_right_hip_x', 'j_right_knee',
                       'j_left_hip_x', 'j_left_knee', 'j_left_shoulder_x'}
    assert all(a[k] == 0.0 for k in others)


@pytest.mark.parametrize('limit_scale', [1.0, 0.6])
def test_right_arm_limits_scale_and_pose(env, limit_scale):
    _reset_with(env, 'limits' if limit_scale < 1 else 'none', limit_scale=limit_scale)
    m, d = env.sim.model, env.sim.data
    defs = {j.name: j for b in human_params('male').bodies for j in b.joints}
    for name, qadr in zip(RIGHT_ARM_JOINTS, env.human_qadr):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, human_mod.PREFIX + name)
        lo, hi = np.deg2rad([defs[name].lower_deg, defs[name].upper_deg]) * limit_scale
        # the generated asset XML stores limits to 6 significant digits
        np.testing.assert_allclose(m.jnt_range[jid], [lo, hi], atol=1e-5)
        assert m.jnt_range[jid, 0] <= d.qpos[qadr] <= m.jnt_range[jid, 1]
    assert len(env.human_qadr) == 10


# Upstream AssistiveEnv.take_step calls enforce_joint_limits() after every stepSimulation for
# each human among env.agents (env.py:225-229): a joint past its limit is reset to the limit with
# velocity 0 (agents/agent.py:240). A non-controllable human is added to env.agents only with a
# tremor (env.py:130), so upstream clamps a tremor human and no other. The port does the same with
# Simulator.clamp_joints (card #85 review 2, finding 1; review 3, finding 1: run 4 clamped every
# impairment). Every other impairment has the soft limits alone (MuJoCo's here, Bullet's upstream).
IMPAIRMENTS = ('none', 'limits', 'weakness', 'tremor')


def test_clamp_only_with_a_tremor_as_upstream(env):
    """The clamp and its limit margin are on for a tremor human only. The simulator is reused
    for the same gender, so a following episode with another impairment must get the model's
    own margins back (Simulator.reset restores them)."""
    margin0 = ScratchItchJacoEnv.compiled_model('male').jnt_margin.copy()
    sims = set()
    for impairment in ('tremor', 'limits', 'tremor', 'none', 'tremor', 'weakness'):
        _reset_with(env, impairment, limit_scale=0.6 if impairment == 'limits' else 1.0)
        sim, m = env.sim, env.sim.model
        sims.add(id(sim))
        jids = np.array(env.human_joint_ids)
        if impairment == 'tremor':
            assert sim._clamp is not None
            np.testing.assert_array_equal(np.sort(sim._clamp[0]), np.sort(env.human_qadr))
            assert np.all(m.jnt_margin[jids] == sim.CLAMP_LIMIT_MARGIN)
        else:
            assert sim._clamp is None, impairment
            d = sim.data
            qadr = env.human_qadr
            d.qpos[qadr[0]] = m.jnt_range[jids[0], 1] + 0.1
            assert sim.clamp_joints() == 0
        np.testing.assert_array_equal(np.delete(m.jnt_margin, jids), np.delete(margin0, jids))
        if impairment != 'tremor':
            np.testing.assert_array_equal(m.jnt_margin, margin0)
    assert len(sims) == 1                       # one cached simulator: the restore path was taken


def test_clamp_sets_joints_past_a_limit_back_with_zero_velocity(env):
    _reset_with(env, 'tremor')
    sim = env.sim
    m, d = sim.model, sim.data
    jids = np.array(env.human_joint_ids)
    qadr, dofadr = env.human_qadr, env.human_dofadr
    lo, hi = m.jnt_range[jids, 0].copy(), m.jnt_range[jids, 1].copy()
    # the clamp holds exactly the 10 live joints at their limit_scale-scaled ranges
    np.testing.assert_array_equal(np.sort(sim._clamp[0]), np.sort(qadr))
    order = np.argsort(sim._clamp[0])
    np.testing.assert_array_equal(sim._clamp[2][order], lo[np.argsort(qadr)])
    np.testing.assert_array_equal(sim._clamp[3][order], hi[np.argsort(qadr)])
    elbow = RIGHT_ARM_JOINTS.index('j_right_elbow')
    wrist = RIGHT_ARM_JOINTS.index('j_right_wrist_x')
    d.qvel[:] = 0.3
    d.qpos[qadr[elbow]] = hi[elbow] + 0.05
    d.qpos[qadr[wrist]] = lo[wrist] - 0.01
    inside = d.qpos[qadr].copy()
    assert sim.clamp_joints() == 2
    assert d.qpos[qadr[elbow]] == hi[elbow] and d.qpos[qadr[wrist]] == lo[wrist]
    assert d.qvel[dofadr[elbow]] == 0.0 and d.qvel[dofadr[wrist]] == 0.0
    others = [i for i in range(10) if i not in (elbow, wrist)]
    np.testing.assert_array_equal(d.qpos[qadr[others]], inside[others])      # inside: untouched
    assert np.all(np.delete(d.qvel, dofadr[[elbow, wrist]]) == 0.3)         # every other dof: untouched
    assert sim.clamp_joints() == 0
    sim.reset()
    d.qpos[qadr[elbow]] = 10.0
    assert sim.clamp_joints() == 0                                         # reset() clears the clamp


# Seeds for the live arm under contact (hub experiments/files/2026-12-09-card85-run5-probes/,
# 1000 seeds x 200 random steps at the run 5 code). Seed 152 (limits, limit_scale 0.52): the robot
# pushes the right elbow past its limit in step 1, 0.048 rad within a substep and 0.031 rad at the
# end of step 1 with the soft limits alone (Codex review 2). Tremor seed 126 has the most contact
# substeps of the tremor seeds (130) and seed 5 the most of those under 100 (60); no tremor seed of
# 0-999 reaches a limit.
SOFT_LIMIT_SEED = 152
TREMOR_CONTACT_SEEDS = (126, 5)
# Soft limits under random actions, all 1000 seeds (only 'limits' seeds pass a limit): at most
# 0.0495 rad past a limit after a substep and 0.0323 rad at a step end (seed 214). Regression
# bounds with some headroom, not a parity claim: upstream's excursions under Bullet's limits
# were not measured.
SOFT_LIMIT_SUBSTEP_BOUND = 0.06   # rad
SOFT_LIMIT_STEP_END_BOUND = 0.04  # rad


def _run_live_arm(env, seed, check_clamp):
    """The force bound's protocol (seeded random actions, 200 steps) from the current reset.
    Returns (largest excursion past a limit after any substep, at any step end, substeps where
    the clamp set a joint back while the robot touched the person, substeps with contact on
    the person). With check_clamp each clamp
    call is checked: it sets back exactly the joints past a limit and zeroes their velocity."""
    env.action_space.seed(seed)
    sim = env.sim
    m, d = sim.model, sim.data
    jids = np.array(env.human_joint_ids)
    lo, hi = m.jnt_range[jids, 0].copy(), m.jnt_range[jids, 1].copy()
    excursion = lambda: float(np.max(np.maximum(lo - d.qpos[env.human_qadr], d.qpos[env.human_qadr] - hi)))
    last, st = [0], dict(sub=0.0, end=0.0, clamped_in_contact=0, contact=0)
    clamp = sim.clamp_joints

    def checked_clamp():
        out = (d.qpos[env.human_qadr] < lo) | (d.qpos[env.human_qadr] > hi)
        n = clamp()
        if check_clamp:
            assert n == out.sum()
            assert np.all(d.qvel[env.human_dofadr[out]] == 0.0)
        last[0] = n
        return n
    sim.clamp_joints = checked_clamp

    def substep():
        st['sub'] = max(st['sub'], excursion())
        touching = env.get_total_force()[0] > 0
        st['contact'] += touching
        if last[0] and touching:
            st['clamped_in_contact'] += 1
    sim.on_substep = substep
    try:
        for _ in range(200):
            env.step(env.action_space.sample())
            st['end'] = max(st['end'], excursion())
    finally:
        sim.on_substep = None
        del sim.clamp_joints
    return st['sub'], st['end'], st['clamped_in_contact'], st['contact']


def test_limits_seed_has_soft_limits_alone_as_upstream(shared_env):
    """Seed 152 ('limits'): no clamp, as upstream (it clamps a tremor human only). The robot
    pushes the elbow past its soft limit, and the excursion stays within the regression bounds."""
    env = shared_env
    env.reset(seed=SOFT_LIMIT_SEED)
    assert env.impairment == 'limits' and env.sim._clamp is None
    sub, end, clamped, _ = _run_live_arm(env, SOFT_LIMIT_SEED, check_clamp=False)
    print('seed %d, soft limits: past a limit by up to %.5f rad after a substep, %.5f rad at a step end'
          % (SOFT_LIMIT_SEED, sub, end))
    assert clamped == 0
    assert 0.03 < sub < SOFT_LIMIT_SUBSTEP_BOUND      # passes the soft limit (coupled: 0.0586; card #85 run 5: 0.0476 rad)
    assert 0.0 < end < SOFT_LIMIT_STEP_END_BOUND       # coupled: 0.0360; card #85 run 5: 0.0314 rad


def test_tremor_arm_stays_within_its_limits_under_contact(shared_env):
    """Tremor seeds with contact, the env's own clamp: each live joint is within its limits
    exactly after every substep and at every step end."""
    env = shared_env
    for seed in TREMOR_CONTACT_SEEDS:
        env.reset(seed=seed)
        assert env.impairment == 'tremor' and env.sim._clamp is not None
        sub, end, _, contact = _run_live_arm(env, seed, check_clamp=True)
        print('tremor seed %d: %d substeps with contact on the person; largest excursion %.6f rad' % (seed, contact, sub))
        assert contact > 0
        assert sub <= 0.0 and end <= 0.0, (seed, sub, end)


def test_clamp_holds_the_arm_under_contact(shared_env):
    """Mechanism test of the clamp under contact. The env switches the clamp on for a tremor
    human only, and no tremor seed of 0-999 reaches a limit under random actions, so here it
    is switched on by hand on seed 152, where the robot pushes the elbow past its limit: after
    every substep and at every step end each live joint is within its limits exactly, every
    clamp sets back exactly the joints past a limit with velocity 0, and clamps happen while
    the robot touches the person (card #85 run 4 ran this with the env's clamp)."""
    env = shared_env
    env.reset(seed=SOFT_LIMIT_SEED)
    env.sim.set_joint_clamp(env.human_joint_ids)
    sub, end, clamped, _ = _run_live_arm(env, SOFT_LIMIT_SEED, check_clamp=True)
    print('seed %d, clamp by hand: substeps with a clamp while the robot touches the person: %d' % (SOFT_LIMIT_SEED, clamped))
    assert sub <= 0.0 and end <= 0.0
    assert clamped > 0


@pytest.mark.parametrize('impairment, limit_scale', [('tremor', 1.0), ('limits', 0.6)])
def test_clamped_arm_under_gravity_sinks_and_never_rises(env, impairment, limit_scale):
    """Energy check of the clamp (card #85 run 4) in one setup: gravcomp off on the live arm
    only, zero action, contacts off, 50 control steps (5 s). The 1 N m servos cannot hold the arm,
    so it must sink onto its limits and never rise more than 1 cm above where it started. MuJoCo
    activates a joint limit only below the joint's margin; with margin 0 a joint the clamp had put
    on its limit fell past it freely in the next substep, its children got no reaction from the
    limit, and the hand rose up to 0.73 m (hub probe arm_gravity_probe.py).
    Simulator.CLAMP_LIMIT_MARGIN keeps the limit active. This shows that the margin stops that
    rise here, not that the clamp adds no energy in every state.

    The env clamps a tremor human only (as upstream, card #85 run 5), at limit_scale 1 (zero
    tremor offsets here). Scaled limits come with the 'limits' impairment, which has no clamp, so
    at limit_scale 0.6 the clamp is switched on by hand to test it on narrower limits too.

    Contacts are switched off so only gravity, the servos, the limits and the clamp act. With
    contacts on, the falling hand at limit_scale 0.6 hits the robot's links 1 and 2 (about 30 N
    in substeps 3-4) and rose 1.15 cm with card #81's contact settings (2.9 mm with friction
    1.0; of those settings only the friction change from 1.0 to 0.25 changes behaviour). Card #81
    run 3 measured that the rise needs both the contact and the clamp: with the clamp off, or
    with the robot colliding with nothing, the hand does not rise (hub
    card81-contact/port-r3/clamp-contact-rise/). That rise was with card #85's servos. Upstream's
    clamp lifts the arm under contact too, and the port's rise stays below upstream's number at
    the same robot pose (card #109): test_clamp_under_contact.py checks that, with contacts on.
    This test checks the clamp without contact only."""
    _reset_with(env, impairment, limit_scale=limit_scale)
    m, d = env.sim.model, env.sim.data
    if impairment != 'tremor':
        assert env.sim._clamp is None
        env.sim.set_joint_clamp(env.human_joint_ids)             # by hand: see the docstring
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT   # env fixture: this env's own model copy
    jids = np.array(env.human_joint_ids)
    np.testing.assert_allclose(m.jnt_range[jids[RIGHT_ARM_JOINTS.index('j_right_elbow')]],
                               np.deg2rad([-128, 0]) * limit_scale, atol=1e-5)
    assert np.all(m.jnt_margin[jids] >= env.sim.CLAMP_LIMIT_MARGIN)
    arm = {int(m.jnt_bodyid[j]) for j in jids}
    for b in range(m.nbody):
        x = b
        while x not in (0,) and x not in arm:
            x = m.body_parentid[x]
        if x in arm:
            m.body_gravcomp[b] = 0.0
    hand = _body(m, human_mod.PREFIX + 'right_hand')
    lo, hi = m.jnt_range[jids, 0].copy(), m.jnt_range[jids, 1].copy()
    z0 = d.xpos[hand][2]
    top = [-np.inf]

    def substep():
        top[0] = max(top[0], d.xpos[hand][2] - z0)
        q = d.qpos[env.human_qadr]
        assert np.all(q >= lo) and np.all(q <= hi)
    env.sim.on_substep = substep
    try:
        for _ in range(50):
            env.step(np.zeros(env.action_robot_len))
    finally:
        env.sim.on_substep = None
    print('%s, limit_scale %.1f: hand %+.4f m at the end, highest %+.4f m' % (impairment, limit_scale, d.xpos[hand][2] - z0, top[0]))
    assert top[0] < 0.01
    assert d.xpos[hand][2] - z0 < -0.1


def test_self_collision_rules_are_upstreams():
    """human_creation.py: only arms and legs collide with other body parts."""
    assert upstream_self_collision(5, -1) and upstream_self_collision(7, 27)        # right arm with chest, hips
    assert not upstream_self_collision(2, -1) and not upstream_self_collision(7, 2)  # right pecs with chest; within the arm
    assert upstream_self_collision(2, 15) and upstream_self_collision(2, 31)        # right pecs with left arm, right leg
    assert not upstream_self_collision(20, 23) and not upstream_self_collision(2, 12)
    model = ScratchItchJacoEnv.compiled_model('female')
    pairs = {(int(model.exclude_signature[i]) >> 16, int(model.exclude_signature[i]) & 0xFFFF) for i in range(model.nexclude)}
    b = lambda n: _body(model, human_mod.PREFIX + n)
    excluded = lambda x, y: (b(x), b(y)) in pairs or (b(y), b(x)) in pairs
    assert excluded('right_forearm', 'right_pecs') and excluded('right_hand', 'right_upperarm')
    assert excluded('right_pecs', 'chest') and excluded('right_pecs', 'head')
    assert not excluded('right_forearm', 'chest') and not excluded('right_hand', 'right_thigh')
    assert not excluded('right_pecs', 'left_forearm')


# --------------------------------------------------------------------------- observation
def test_observation_uses_the_tool_tip_link(env):
    """Upstream _get_obs: tool.get_pos_orient(1), the tool_tip link frame (handle frame moved
    7.5 cm along x, same orientation), in the robot base frame."""
    obs, _ = env.reset(seed=2)
    d = env.sim.data
    base_pos, base_quat = env.sim.body_pose(env.robot_base_id)
    tip_pos, tip_quat = env.sim.site_pose(env.tool_tip_site)
    handle_pos, handle_quat = env.sim.body_pose(env.tool_body)
    p, q = to_frame(base_pos, base_quat, tip_pos, tip_quat)
    np.testing.assert_allclose(obs[0:3], p, atol=1e-6)
    np.testing.assert_allclose(np.abs(np.dot(obs[3:7], wxyz_to_xyzw(q))), 1.0, atol=1e-6)
    np.testing.assert_allclose(np.abs(np.dot(handle_quat, tip_quat)), 1.0, atol=1e-9)
    assert np.linalg.norm(tip_pos - handle_pos) == pytest.approx(0.075, abs=1e-9)


# --------------------------------------------------------------------------- force bound
def _force_bound_200_random_steps(env, n_seeds):
    """Seeds 0 .. n_seeds - 1 x 200 random steps: no NaN, no unstable step, total force on the person under
    1000 N (card #44's threshold) in every sample, read three ways and reported apart (card #85
    review 2, finding 2): the reset state's force (what reset() computes, before any action),
    every physics substep (``Simulator.on_substep``; the first one starts from the reset state
    but its force is recomputed with the first action's servo targets) and every control-step
    end (card #85 review, finding 2). Measured peaks: experiments/2026-12-09-card85-upstream-physics.md
    in the hub."""
    reset_peak, first_peak, sub_peak, end_peak = [], [], [], []
    for seed in range(n_seeds):
        obs, _ = env.reset(seed=seed)
        env.action_space.seed(seed)
        reset_peak.append(env.total_force_on_human)
        sub = []
        env.sim.on_substep = lambda: sub.append(env.get_total_force()[0])
        end = 0.0
        try:
            for _ in range(200):
                try:
                    obs, reward, _, _, info = env.step(env.action_space.sample())
                except SimulationUnstable as e:  # pragma: no cover - reported as a failure
                    pytest.fail('seed %d: %s' % (seed, e))
                assert np.all(np.isfinite(obs)) and np.isfinite(reward)
                end = max(end, info['total_force_on_human'])
        finally:
            env.sim.on_substep = None
        assert len(sub) == 200 * env.n_substeps
        first_peak.append(sub[0])
        sub_peak.append(max(sub))
        end_peak.append(end)
    for name, values in (('reset state', reset_peak), ('first substep', first_peak), ('every substep', sub_peak),
                         ('control-step ends', end_peak)):
        values = np.array(values)
        print('peak total force on the person over %d x 200 steps, %s: %.2f N (seed %d)' % (
            n_seeds, name, values.max(), values.argmax()))
        assert values.max() < FORCE_LIMIT, (name, np.flatnonzero(values >= FORCE_LIMIT))


def test_force_bound_10_seeds_200_random_steps(shared_env):
    """The default run's part of the sweep below (card #140)."""
    _force_bound_200_random_steps(shared_env, 10)


@pytest.mark.slow
def test_force_bound_100_seeds_200_random_steps(shared_env):
    _force_bound_200_random_steps(shared_env, 100)
