"""Card #69: the standing, seated (wheelchair) and lying (bed) set-ups of the human
(``envs/human_setups.py``): gravity per set-up, the bed asset, upstream's settle on the bed, and 5 s of
simulation under gravity with zero actions."""
import gzip
import json
import os

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from assistive_mujoco.core import contact  # noqa: E402
from assistive_mujoco.core.sim import Simulator  # noqa: E402
from assistive_mujoco.core.transforms import xyzw_to_wxyz  # noqa: E402
from assistive_mujoco.envs import human_setups as setups  # noqa: E402
from assistive_mujoco.envs.agents.human import group_joints, joint_names_by_index  # noqa: E402
from assistive_mujoco.envs.human_testing import HumanSceneEnv  # noqa: E402

REF = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'reference', 'upstream_fb799c3', 'card69')


def test_human_gravity_per_setup():
    """Upstream gives the human gravity 0 seated and standing, -1 lying; the port keeps the world at
    -9.81 and sets gravcomp on the human bodies."""
    assert setups.human_gravcomp('seated') == 1.0 and setups.human_gravcomp('standing') == 1.0
    assert setups.human_gravcomp('lying') == pytest.approx(1 - 1 / 9.81)
    for setup in setups.SETUPS:
        model = setups.build_scene(setup, 'female', group_joints('right_arm'))
        human = [b for b in range(model.nbody) if model.body(b).name.startswith('human/')]
        assert np.array_equal(model.opt.gravity, [0, 0, -9.81]) and model.opt.timestep == 0.02
        assert np.allclose(model.body_gravcomp[human], setups.human_gravcomp(setup))
        others = [b for b in range(1, model.nbody) if b not in human]
        assert np.all(model.body_gravcomp[others] == 0)


def test_bed_asset_and_friction():
    """The bed: upstream's bed.obj split into 58 convex parts (scale 1.1), at (-0.1, 0, 0). Upstream
    sets the bed's sliding, spinning and rolling friction to 5 and Bullet's value for a pair with the
    human is half of it, so the bed geoms get 2.5 and priority 1; the human keeps the port's 0.25.
    Spinning friction always counts (condim 4); rolling friction only in the settle (condim 6)."""
    model = setups.build_scene('lying', 'male', group_joints('right_arm'))
    bed = [g for g in range(model.ngeom) if model.geom(g).name.startswith('furniture/bed_collision')]
    human = [g for g in range(model.ngeom) if model.geom(g).name.startswith('human/') and model.geom_contype[g]]
    assert len(bed) == 58
    assert setups.BED_FRICTION == 2.5 and np.all(model.geom_friction[bed] == 2.5)
    assert np.all(model.geom_condim[bed] == 4) and np.all(model.geom_priority[bed] == 1)
    assert np.all(model.geom_friction[human, 0] == 0.25)
    assert np.allclose(model.body('furniture/bed').pos, setups.BED_POS)
    settle = setups.BedSettler.build_model('male', setups.BodySize(), 0.02)
    bed = [g for g in range(settle.ngeom) if settle.geom(g).name.startswith('furniture/bed_collision')]
    assert np.all(settle.geom_condim[bed] == 6) and np.all(settle.geom_friction[bed] == 2.5)


def _settle_records():
    with open(os.path.join(REF, 'bed_settle.jsonl')) as f:
        return [json.loads(line) for line in f]


def _angle_deg(qa, qb):
    return float(np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(qa, qb)))))))


def _joint_centres(settler, root_pos, root_quat, q_by_name):
    """Right and left elbow and wrist joint centres of the jointed human in the given pose."""
    m = settler.model
    d = mujoco.MjData(m)
    d.qpos[settler.free_qadr:settler.free_qadr + 3] = root_pos
    d.qpos[settler.free_qadr + 3:settler.free_qadr + 7] = root_quat
    for name, j in zip(settler.hinge_names, settler.hinge_ids):
        d.qpos[m.jnt_qposadr[j]] = q_by_name[name]
    mujoco.mj_kinematics(m, d)
    return np.array([d.xanchor[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'human/' + n)]
                     for n in ('j_right_elbow', 'j_right_wrist_x', 'j_left_elbow', 'j_left_wrist_x')])


def _settle_sets():
    """(name, records): card #69's upstream settles (seeds 0-9, which chose the settle's contact
    softness) and card #71's (seeds 100-131, which chose nothing)."""
    chosen = [dict(gender=r['gender'], limit_scale=r['limit_scale'], noise=r['noise_arg'], q=r['settled']['q'],
                   pos=r['settled']['base_pos'], quat=r['settled']['base_orn']) for r in _settle_records()]
    with gzip.open(os.path.join(REF, '..', 'card71', 'settles_100.jsonl.gz'), 'rt') as f:
        held_out = [dict(gender=r['gender'], limit_scale=r['limit_scale'], noise=r['draws'][0]['result'],
                         q=r['human']['q'], pos=r['human']['chest_pos'], quat=r['human']['chest_quat'])
                    for r in (json.loads(line) for line in f)]
    assert len(chosen) == 10 and len(held_out) == 32
    return [('seeds 0-9', chosen), ('seeds 100-131', held_out)]


@pytest.mark.parametrize('name, recs', _settle_sets(), ids=['seeds 0-9', 'seeds 100-131'])
def test_bed_settle_close_to_upstream(name, recs):
    """Upstream's settle (BedBathingEnv.reset lines 118-131) with upstream's own joint noise replayed.
    Measured (tools/check_card71_settle.py), seeds 0-9 / 100-131: right and left elbow and wrist within
    8.7 / 9.8 mm in the median and 48 / 55 mm at most (before card #123: 111 / 110 and 716 / 715 mm),
    chest within 8.1 / 12.9 mm and 12.8 / 12.1 degrees. Bounds are regression bounds around those."""
    settlers, errors = {}, []
    names = joint_names_by_index()
    for r in recs:
        if r['gender'] not in settlers:
            settlers[r['gender']] = setups.BedSettler(r['gender'])
        s = settlers[r['gender']]
        res = s.settle(np.array(r['noise']), r['limit_scale'])
        quat = res.root_quat / np.linalg.norm(res.root_quat)
        up_quat = np.array(xyzw_to_wxyz(r['quat']))
        assert np.linalg.norm(res.root_pos - np.array(r['pos'])) < 0.02
        assert _angle_deg(quat, up_quat) < 18
        port = dict(zip(s.hinge_names, res.q))
        up = {names[i]: r['q'][i] for i in names}
        diff = np.abs([port[n] - up[n] for n in up])
        assert np.median(diff) < 0.12 and np.all(np.isfinite(res.q))
        errors.append(np.linalg.norm(_joint_centres(s, res.root_pos, quat, port)
                                     - _joint_centres(s, r['pos'], up_quat, up), axis=1))
        assert res.max_joint_speed < 3.0 and res.root_speed < 0.01
    errors = np.array(errors)
    assert np.median(errors) < 0.02 and errors.max() < 0.1
    for s in settlers.values():
        s.close()


def test_bed_settle_soft_body_contacts():
    """The settle model alone: the body's own contacts are soft, the bed's contacts are not."""
    s = setups.BedSettler('male')
    m = s.model
    human = [g for g in range(m.ngeom) if m.geom(g).name.startswith('human/') and m.geom_contype[g]]
    assert human and np.allclose(m.geom_solref[human], setups.SETTLE_SELF_SOLREF)
    assert np.all(m.geom_priority[human] == 0) and m.geom('furniture/bed_collision_0').priority[0] == 1
    s.close()
    scene = setups.build_scene('lying', 'male', group_joints('right_arm'))
    assert np.allclose(scene.geom_solref[human[0]], contact.SOLREF)


def test_bed_settle_is_deterministic():
    s = setups.BedSettler('female')
    noise = setups.draw_settle_noise(np.random.default_rng(3))
    a, b = s.settle(noise), s.settle(noise)
    assert np.array_equal(a.q, b.q) and np.array_equal(a.root_pos, b.root_pos)
    s.close()


@pytest.mark.parametrize('setup', setups.SETUPS)
@pytest.mark.parametrize('impairment', ['none', 'tremor'])
def test_setups_stable_for_5_seconds(setup, impairment):
    """50 control steps (5 s) with zero actions, both genders: welded bodies stay put, live joints
    stay near their start pose at every physics substep (not only at the end), contact forces
    bounded, no NaN. Card #69 setups_summary.txt: the largest live drift and the peak forces at any
    physics substep are in the record (a standing tremor arm starts inside the hips); bounds here are
    looser regression bounds."""
    joints = group_joints('right_arm')
    env = HumanSceneEnv(setup=setup, controllable_joints=joints, human_impairment=impairment, reactive_force=1.0)
    try:
        for gender in ('male', 'female'):
            env.gender_arg = gender
            env.reset(seed=1)
            m, d = env.sim.model, env.sim.data
            live_bodies = {m.jnt_bodyid[j] for j in env.human.joint_ids}
            fixed = [b for b in env.human_bodies if not any(_descends(m, b, lb) for lb in live_bodies)]
            x0 = d.xpos[fixed].copy()
            q0 = env.human.joint_angles()
            peaks, substeps, drifts = [env.total_force_on_human], [], []   # reset state; every physics substep

            def on_substep():
                substeps.append(env.force_on_human())
                drifts.append(np.abs(env.human.joint_angles() - q0).max())
            env.sim.on_substep = on_substep
            try:
                for _ in range(50):
                    env.step(np.zeros(env.action_space.shape))
                    peaks.append(env.total_force_on_human)
                    assert np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))
            finally:
                env.sim.on_substep = None
            assert len(substeps) == 50 * env.n_substeps
            peak = max(peaks + substeps)
            assert np.abs(d.xpos[fixed] - x0).max() < 1e-9
            assert len(drifts) == len(substeps) and max(drifts) < 0.5     # the largest, not the final, drift
            assert peak < 200.0
    finally:
        env.close()


def _descends(m, b, ancestor):
    while b != 0:
        if b == ancestor:
            return True
        b = m.body_parentid[b]
    return False


def test_seated_and_lying_poses():
    """Seated: chest at (0, 0.03, 0.89) male / 0.86 female, upright (upstream Human.init); lying: the
    chest on the bed (settled pose), its long axis along the bed."""
    env = HumanSceneEnv(setup='seated')
    try:
        for gender, z in (('male', 0.89), ('female', 0.86)):
            env.gender_arg = gender
            env.reset(seed=0)
            chest = env.sim.model.body('human/chest').id
            assert np.allclose(env.sim.data.xpos[chest], [0, 0.03, z], atol=1e-9)
            assert np.allclose(env.sim.data.xquat[chest], [1, 0, 0, 0], atol=1e-9)
    finally:
        env.close()
    env = HumanSceneEnv(setup='lying')
    try:
        _, info = env.reset(seed=0)
        chest = env.sim.model.body('human/chest').id
        p = env.sim.data.xpos[chest]
        assert -0.3 < p[0] < 0.1 and -0.3 < p[1] < 0.5 and 0.6 < p[2] < 0.9
        up_axis = env.sim.data.xmat[chest].reshape(3, 3)[:, 2]   # chest z (head direction) lies along the bed's y
        assert abs(up_axis[1]) > 0.9
        assert info['settled_max_joint_speed'] < 5.0
    finally:
        env.close()


@pytest.mark.parametrize('setup', ['standing', 'seated', 'lying'])
def test_seeding(setup):
    env = HumanSceneEnv(setup=setup)
    try:
        out = []
        for _ in range(2):
            _, info = env.reset(seed=11)
            for _ in range(3):
                env.step(np.zeros(env.action_space.shape))
            out.append((info['gender'], info['impairment'], env.sim.data.qpos.copy(), env.sim.data.xpos.copy()))
        assert out[0][:2] == out[1][:2]
        assert np.array_equal(out[0][2], out[1][2]) and np.array_equal(out[0][3], out[1][3])
    finally:
        env.close()


def test_passive_lying_human_rests_on_the_bed():
    """Beyond upstream: the settled human with every joint free and real gravity (-9.81, no gravcomp)
    for 5 s: the bed carries its weight and, from this settle draw, it comes to rest (card #69
    setups_summary.txt, noise seed 0: support / weight 0.992, last-second speeds 0.13-0.57 rad/s,
    penetration at most 8.5 mm; with 3 of the 10 draws there an undamped arm keeps swinging)."""
    s = setups.BedSettler('male')
    settled = s.settle(setups.draw_settle_noise(np.random.RandomState(0)))   # as setups_summary.txt
    model = setups.build_passive_scene('lying', 'male')
    sim = Simulator(model, 0.02, (0.0, 0.0, -9.81), 5)
    sim.reset()
    m, d = model, sim.data
    hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    by = dict(zip(s.hinge_names, settled.q))
    d.qpos[m.jnt_qposadr[hinges]] = [by[m.joint(j).name.split('/', 1)[1]] for j in hinges]
    free = m.jnt_qposadr[m.joint('human/base').id]
    d.qpos[free:free + 3] = settled.root_pos
    d.qpos[free + 3:free + 7] = settled.root_quat
    mujoco.mj_forward(m, d)
    human = [b for b in range(m.nbody) if m.body(b).name.startswith('human/')]
    hgeoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in human}
    speeds = []
    for _ in range(50):
        sim.step()
        assert np.all(np.isfinite(d.qpos))
        speeds.append(np.abs(d.qvel).max())
    f = np.zeros(6)
    support, pen = 0.0, 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        if (c.geom1 in hgeoms) != (c.geom2 in hgeoms):
            mujoco.mj_contactForce(m, d, i, f)
            support += abs(f[0] * c.frame[2])
            pen = max(pen, -c.dist)
    weight = m.body_mass[human].sum() * 9.81
    assert 0.9 < support / weight < 1.1
    assert max(speeds[-10:]) < 1.5 and pen < 0.015
    s.close()
    sim.close()


def test_passive_seated_arms_and_head_stay_finite():
    """Beyond upstream: arms, neck and head free and unactuated under real gravity in the wheelchair
    for 5 s (undamped pendulums: they keep swinging, card #69 setups_summary.txt), no NaN."""
    model = setups.build_passive_scene('seated', 'female')
    sim = Simulator(model, 0.02, (0.0, 0.0, -9.81), 5)
    sim.reset()
    d = sim.data
    for _ in range(50):
        sim.step()
        assert np.all(np.isfinite(d.qpos)) and np.abs(d.qvel).max() < 50
    sim.close()
