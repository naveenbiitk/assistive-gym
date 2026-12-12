"""Parity with reference values recorded from upstream Assistive Gym (fb799c3) on Zackory's bullet3.

Card #84 recorded them; a copy is in ``tests/mujoco/reference/upstream_fb799c3/`` (provenance and
SHA-256 in its README). Another folder can be given with ``$ASSISTIVE_UPSTREAM_REFERENCE``; a test
whose file is missing is skipped with a message. The files are as card #84's recorder wrote them (``physics.json``, ``bodies.csv``, ``joints.csv``, ``resets.jsonl``,
``arm_response.csv``); docs/mujoco-migration.md, section "Reference files for the parity tests",
lists the columns used here. Angles in radians, positions in metres, world frame.

The reference's random draws come from old Gym's RandomState and the port's from Gymnasium's
Generator, so a seed does not give the same draws: each reset is replayed with the reference's
human draws (``reset(options={'human_draws': ...})``). Values that depend on other draws (the
itch target, the robot's IK start pose) are not compared.
"""
import csv
import hashlib
import json
import os
import re

import numpy as np
import pytest
import mujoco

from assistive_mujoco.envs import human_creation as human_mod
from assistive_mujoco.envs.human_params import human_params, RIGHT_ARM_JOINTS
from assistive_mujoco.envs.agents.human import HUMAN_REACTIVE_FORCE, HUMAN_REACTIVE_GAIN
from assistive_mujoco.envs.scratch_itch_envs import ScratchItchJacoEnv
from assistive_mujoco.envs.agents.tool import Scratcher as scratcher

from conftest import REPO

pytestmark = pytest.mark.parity

BUNDLED_DIR = os.path.join(REPO, 'tests', 'mujoco', 'reference', 'upstream_fb799c3')
REF_DIR = os.environ.get('ASSISTIVE_UPSTREAM_REFERENCE', BUNDLED_DIR)
TOL_POS = 1e-6          # m, for values set rather than simulated
TOL_ANGLE = 1e-6        # rad, for values set rather than simulated
TOL_LIMIT = 1e-5        # rad, joint limits: the generated asset XML stores 6 significant digits
# rad, free-space arm response: a parity bound (card #102). With the coupled servo rule (Bullet's
# motors as bounded velocity rows solved together, docs/mujoco-migration.md section 4,
# difference 2) the worst joint-angle difference from card #84's sequences is 0.0028 rad (joint
# steps, 70 steps) and 0.0020 rad (sine, 24 steps); it builds up only while joints 1 and 2
# accelerate at their force limit, where the port gains about 2 % more speed per step than
# upstream (mass properties, Bullet's 0.04 link damping; not fully attributed). 0.005 rad is
# about 1.8 x the largest measured difference and 19 x below card #85's independent servos
# (0.095 and 0.14 rad, which this bound fails).
TOL_RESPONSE = 0.005


def _path(name):
    path = os.path.join(REF_DIR, name)
    if not os.path.exists(path):
        pytest.skip('no upstream reference file %s (card #84 records them; set ASSISTIVE_UPSTREAM_REFERENCE '
                    'to its output folder)' % path)
    return path


def _json(name):
    with open(_path(name)) as f:
        return json.load(f)


def _jsonl(name):
    with open(_path(name)) as f:
        return [json.loads(line) for line in f if line.strip()]


def _csv(name):
    with open(_path(name)) as f:
        return list(csv.DictReader(f))


def _human_joint_by_index(gender):
    """Upstream human joint index -> port joint definition."""
    return {j.pybullet_index: j for b in human_params(gender).bodies for j in b.joints}


def _link_to_body(gender):
    """Upstream human link index -> port body name (the body that carries the link's joint)."""
    out = {-1: 'chest'}
    for b in human_params(gender).bodies:
        for j in b.joints:
            out[j.pybullet_index] = b.name
        out.setdefault(b.pybullet_link, b.name)
    return out


def _draws(rec):
    return {'gender': rec['gender'], 'impairment': rec['impairment'], 'limit_scale': rec['limit_scale'],
            'strength': rec['strength'], 'tremors': rec['tremors_rad']}


def _body(model, name):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    assert bid >= 0, name
    return bid


def test_physics_settings_match_reference():
    ref = _json('physics.json')
    assert ref['time_step_s'] == ScratchItchJacoEnv.TIME_STEP
    assert ref['frame_skip'] == ScratchItchJacoEnv.N_SUBSTEPS
    np.testing.assert_allclose(ref['world_gravity'], [0, 0, ScratchItchJacoEnv.GRAVITY])
    calls = ' '.join(ref['per_body_gravity_calls_in_reset'])
    model = ScratchItchJacoEnv.compiled_model('female')
    for part, body in (('robot', 'robot/root'), ('human', human_mod.PREFIX + 'chest'), ('tool', scratcher.BODY)):
        # zero per-body gravity upstream = gravity compensation here
        assert 'self.%s.set_gravity(0, 0, 0)' % part in calls
        assert model.body_gravcomp[_body(model, body)] == 1.0, part
    robot = ref['robot']
    env = ScratchItchJacoEnv()
    try:
        assert robot['motor_gains (positionGains)'] == env.robot.pybullet_position_gain
        assert robot['motor_forces (max force per joint)'] == env.robot.motor_force_limit
    finally:
        env.close()


@pytest.mark.parametrize('seed', [0, 1])
def test_masses_match_reference(seed):
    rows = [r for r in _csv('bodies.csv') if int(r['seed']) == seed]
    if not rows:
        pytest.skip('bodies.csv has no seed %d' % seed)
    gender = rows[0]['gender']
    model = ScratchItchJacoEnv.compiled_model(gender)
    for r in rows:
        if r['body'] == 'robot' and int(r['link_index']) >= 0:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'robot/' + r['link_name'])
            if bid >= 0:   # the port merges the end-effector frame into link 7 (see the doc)
                assert model.body_mass[bid] == pytest.approx(float(r['mass']), rel=1e-6), r['link_name']
    tool = sum(float(r['mass']) for r in rows if r['body'] == 'tool')
    assert model.body_mass[_body(model, scratcher.BODY)] == pytest.approx(tool, rel=1e-6)
    # Upstream sets the static human links to mass 0 in reset; mass_before_setup_joints has the
    # model's masses. Its chest is the multibody's base, made with mass 0 when the human is static
    # (human_creation.py: baseMass=0 if static else m*0.1); the port's chest, welded to the world,
    # keeps m * 0.1.
    human = {int(r['link_index']): float(r['mass_before_setup_joints']) for r in rows if r['body'] == 'human'}
    params = human_params(gender)
    port = {b.name: model.body_mass[_body(model, human_mod.PREFIX + b.name)] for b in params.bodies}
    assert human[-1] == 0.0
    assert port['chest'] == pytest.approx(0.1 * params.mass, rel=1e-6)
    # the waist's 0.13 m sits on upstream's helper link 26 (see params.py): compare the masses as a
    # multiset, and the moving right-arm bodies link by link
    up = sorted(v for k, v in human.items() if k >= 0 and v > 0)
    assert sorted(v for k, v in port.items() if k != 'chest') == pytest.approx(up, rel=1e-6)
    l2b = _link_to_body(gender)
    for name in ('right_pecs', 'right_upperarm', 'right_forearm', 'right_hand'):
        assert port[name] == pytest.approx(sum(v for k, v in human.items() if l2b[k] == name), rel=1e-6), name


@pytest.mark.parametrize('seed', [0, 1])
def test_joint_limits_match_reference(seed):
    rows = [r for r in _csv('joints.csv') if int(r['seed']) == seed]
    if not rows:
        pytest.skip('joints.csv has no seed %d' % seed)
    gender = rows[0]['gender']
    model = ScratchItchJacoEnv.compiled_model(gender)
    defs = _human_joint_by_index(gender)
    for r in rows:
        lo, hi = float(r['lower']), float(r['upper'])
        if r['body'] == 'robot' and r['controlled'] == 'True':
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'robot/' + r['joint_name'])
            assert model.jnt_limited[jid], r['joint_name']
            np.testing.assert_allclose(model.jnt_range[jid], [lo, hi], atol=TOL_LIMIT, err_msg=r['joint_name'])
        elif r['body'] == 'human':
            j = defs.get(int(r['joint_index']))
            if j is None:
                continue   # upstream's fixed link 24 has no joint in the port
            # card #84 records a limit_scale 1 human for seeds 0 and 1
            np.testing.assert_allclose(np.deg2rad([j.lower_deg, j.upper_deg]), [lo, hi], atol=TOL_ANGLE,
                                       err_msg=j.name)
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, human_mod.PREFIX + j.name)
            if j.name in RIGHT_ARM_JOINTS:
                np.testing.assert_allclose(model.jnt_range[jid], [lo, hi], atol=TOL_LIMIT, err_msg=j.name)


def test_human_servos_match_reference():
    """Reactive gain and force (times strength) on the right-arm joints, nothing on the others."""
    rows = [r for r in _csv('joints.csv') if r['body'] == 'human']
    defs = _human_joint_by_index(rows[0]['gender'])
    live = {r['joint_index'] for r in rows if r['controlled'] == 'True'}
    assert {defs[int(i)].name for i in live} == set(RIGHT_ARM_JOINTS)
    for r in rows:
        if r['controlled'] == 'True':
            assert float(r['controller_gain']) == HUMAN_REACTIVE_GAIN
            assert float(r['controller_force']) == HUMAN_REACTIVE_FORCE   # strength 1 in seeds 0 and 1


def test_seeded_resets_match_reference():
    """Same human draws -> same right-arm joint angles and limits, same wheelchair and robot base."""
    records = _jsonl('resets.jsonl')
    env = ScratchItchJacoEnv()
    try:
        for rec in records:
            env.reset(seed=int(rec['seed']), options={'human_draws': _draws(rec)})
            m, d = env.sim.model, env.sim.data
            defs = _human_joint_by_index(rec['gender'])
            for k, (angle, lo, hi) in enumerate(zip(rec['human_reactive_joint_angles'],
                                                     rec['human_reactive_joint_lower'],
                                                     rec['human_reactive_joint_upper'])):
                name = defs[k].name    # upstream's reactive joints are indices 0-9, the right arm
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, human_mod.PREFIX + name)
                assert d.qpos[m.jnt_qposadr[jid]] == pytest.approx(angle, abs=TOL_ANGLE), (rec['seed'], name)
                np.testing.assert_allclose(m.jnt_range[jid], [lo, hi], atol=TOL_LIMIT,
                                           err_msg='seed %s %s' % (rec['seed'], name))
            np.testing.assert_allclose(d.xpos[_body(m, 'robot/root')], rec['robot_base_pos'], atol=TOL_POS)
            q = d.xquat[_body(m, 'robot/root')]
            xyzw = rec['robot_base_orn']
            assert abs(abs(np.dot(q, [xyzw[3], *xyzw[:3]])) - 1) < 1e-9, rec['seed']
            np.testing.assert_allclose(d.xpos[_body(m, 'furniture/wheelchair')], rec['wheelchair_base_pos'],
                                       atol=TOL_POS)
    finally:
        env.close()


def _arm_sequences():
    seqs = {}
    for r in _csv('arm_response.csv'):
        seqs.setdefault(r['sequence'], []).append(r)
    return seqs


def test_action_targets_match_reference(monkeypatch):
    """Upstream's take_step turns an action into one position command: from the measured joint
    angles, frame_skip (5) additions of clip(action) x 0.05, a joint whose next addition would
    leave its limits stopping at the limit. Card #84 run 2 recorded the commands upstream sent
    (``target_*``). From the same measured angles (the previous row's ``q_*``) the port's
    take_step sends the same targets, within the 6-digit joint limits of the generated asset
    (on the steps where a limit stops a joint). The simulator is not stepped."""
    seqs = _arm_sequences()
    if 'target_0' not in next(iter(seqs.values()))[0]:
        pytest.skip('arm_response.csv has no target columns')
    rec0 = next(r for r in _jsonl('resets.jsonl') if int(r['seed']) == 0)
    env = ScratchItchJacoEnv()
    try:
        env.reset(seed=0, options={'human_draws': _draws(rec0)})
        monkeypatch.setattr(env.sim, 'step', lambda ctrl=None: None)
        col = lambda r, k: np.array([float(r['%s_%d' % (k, i)]) for i in range(7)])
        worst, n = 0.0, 0
        for name, rows in seqs.items():
            for prev, r in zip(rows[:-1], rows[1:]):
                env.sim.data.qpos[env.robot_qadr] = col(prev, 'q')
                target = env.take_step(col(r, 'action').astype(np.float32))
                worst = max(worst, float(np.max(np.abs(target - col(r, 'target')))))
                n += 1
        print('%d commands, largest target difference from upstream %.2e rad' % (n, worst))
        assert n > 0 and worst < TOL_LIMIT
    finally:
        env.close()


def test_bundled_reference_files_match_their_checksums():
    """The fork's copies are card #84's files unchanged: their SHA-256 equal the table in the
    folder's README (refreshed on card #85 run 3 from card #84 run 2's files)."""
    with open(os.path.join(BUNDLED_DIR, 'README.md')) as f:
        table = dict(re.findall(r'\| `([^`]+)` \| `([0-9a-f]{64})` \|', f.read()))
    assert set(table) == {'physics.json', 'bodies.csv', 'joints.csv', 'resets.jsonl', 'arm_response.csv'}
    for name, digest in table.items():
        with open(os.path.join(BUNDLED_DIR, name), 'rb') as f:
            assert hashlib.sha256(f.read()).hexdigest() == digest, name


def test_arm_response_matches_reference():
    """The arm's joint angles after each step of card #84's action sequences, from upstream's seed-0
    start pose with seed 0's human draws, while upstream's tool touches nothing. The tolerance is a
    parity bound (TOL_RESPONSE)."""
    seqs = _arm_sequences()
    rec0 = next(r for r in _jsonl('resets.jsonl') if int(r['seed']) == 0)
    env = ScratchItchJacoEnv()
    worst = {}
    try:
        for name, rows in seqs.items():
            env.reset(seed=0, options={'human_draws': _draws(rec0)})
            d = env.sim.data
            q0 = np.array([float(rows[0]['q_%d' % i]) for i in range(7)])
            d.qpos[env.robot_qadr] = q0
            d.qvel[:] = 0
            d.ctrl[env.robot_actuators] = q0
            env.sim.forward()
            worst[name] = 0.0
            compared = 0
            for r in rows[1:]:
                if float(r['total_force_on_human']) > 0 or float(r['tool_force']) > 0:
                    break      # contact upstream: contact models differ, stop comparing
                a = np.array([float(r['action_%d' % i]) for i in range(7)], dtype=np.float32)
                env.step(a)
                q_ref = np.array([float(r['q_%d' % i]) for i in range(7)])
                worst[name] = max(worst[name], float(np.max(np.abs(env.robot_joint_angles() - q_ref))))
                compared += 1
            assert compared > 0, name
        if 'zero' in worst:
            assert worst['zero'] < 1e-4     # zero action holds the arm, as upstream
        print('largest joint-angle difference from the reference per sequence (rad):', worst)
        assert max(worst.values()) < TOL_RESPONSE, worst
    finally:
        env.close()
