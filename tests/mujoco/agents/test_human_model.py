"""Card #69: the full capsule human (body sizes, upstream's draws, which joints stay live).

Reference values: upstream's own ``HumanCreation.create_human`` and ``Human.init``
(``fb799c3`` on Zackory's bullet3), recorded by the hub script
``experiments/files/2026-12-10-card69-human/upstream_human_dump.py`` and copied to
``reference/upstream_fb799c3/card69`` (SHA-256 in its README).
"""
import hashlib
import json
import os
import re

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from assistive_mujoco.core.scene import asset_path  # noqa: E402
from assistive_mujoco.envs.human_creation import BodySize, asset_for, human_spec, params_for  # noqa: E402
from assistive_mujoco.envs.agents.human import (ALL_JOINT_INDICES, JOINT_GROUP_INDICES, draw_human,  # noqa: E402
                                                group_joints, joint_names_by_index, live_joints,
                                                static_joint_indices)

REF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'reference', 'upstream_fb799c3', 'card69')


def _cases():
    with open(os.path.join(REF, 'human_links.json')) as f:
        return json.load(f)['cases']


def test_reference_files_match_their_checksums():
    with open(os.path.join(REF, 'README.md')) as f:
        table = dict(re.findall(r'\| `([^`]+)` \| `([0-9a-f]{64})` \|', f.read()))
    assert set(table) == {'human_links.json', 'human_draws_compact.jsonl', 'bed_settle.jsonl', 'tremor_upstream.csv'}
    for name, digest in table.items():
        with open(os.path.join(REF, name), 'rb') as f:
            assert hashlib.sha256(f.read()).hexdigest() == digest, name


@pytest.mark.parametrize('gender', ['male', 'female'])
def test_default_size_built_in_code_is_the_committed_asset(gender):
    """human_spec (any size, built at run time) gives exactly the generated asset at the default size."""
    a = human_spec(gender).compile()
    b = mujoco.MjModel.from_xml_path(asset_path(asset_for(gender)))
    assert (a.nbody, a.njnt, a.ngeom) == (b.nbody, b.njnt, b.ngeom)
    for field in ('body_pos', 'body_quat', 'body_mass', 'body_ipos', 'body_inertia', 'jnt_range', 'jnt_axis', 'jnt_pos',
                  'geom_size', 'geom_pos', 'geom_quat'):
        # the asset stores numbers with 6-7 significant digits
        np.testing.assert_allclose(getattr(a, field), getattr(b, field), atol=2e-6, rtol=1e-5, err_msg=field)


def _port_at_upstream_pose(case):
    size = BodySize(case['mass_arg'], case['radius_scale'], case['height_scale'])
    model = human_spec(case['gender'], size, limit_scale=case['limit_scale']).compile()
    data = mujoco.MjData(model)
    data.qpos[model.jnt_qposadr] = np.clip(0.0, model.jnt_range[:, 0], model.jnt_range[:, 1])
    mujoco.mj_kinematics(model, data)
    return model, data, params_for(case['gender'], size)


@pytest.mark.parametrize('case', _cases(), ids=lambda c: '%s-m%s-rs%.2f-hs%.2f-ls%.2f' % (
    c['gender'], c['mass_arg'], c['radius_scale'], c['height_scale'], c['limit_scale']))
def test_sizes_match_upstream_create_human(case):
    """Six sizes (both genders, mass, radius_scale, height_scale, limit_scale): every link frame, capsule
    and sphere radius and length, shape offset and joint limit as upstream builds them; masses equal
    per body except the 0.13 x body mass upstream keeps on a helper link at the hips joint (the port puts
    it on the waist body), so the totals are equal."""
    model, data, params = _port_at_upstream_pose(case)
    up = {l['link']: l for l in case['links']}
    chest = model.body('chest').id
    for b in params.bodies:
        bid = model.body(b.name).id
        u = up[b.pybullet_link]
        np.testing.assert_allclose(data.xpos[bid] - data.xpos[chest], u['frame_pos_rel_base'], atol=1e-6, err_msg=b.name)
        shapes = [s for s in u['collision_shapes'] if s['type'] in ('capsule', 'sphere')]
        geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == bid and model.geom_contype[g]
                 and int(model.geom_type[g]) in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_SPHERE))]
        assert len(geoms) == len(shapes), b.name
        for g, s in zip(geoms, shapes):
            if s['type'] == 'capsule':
                assert model.geom_size[g, 0] == pytest.approx(s['dimensions'][1], abs=1e-12)
                assert 2 * model.geom_size[g, 1] == pytest.approx(s['dimensions'][0], abs=1e-12)
            else:
                assert model.geom_size[g, 0] == pytest.approx(s['dimensions'][0], abs=1e-12)
            np.testing.assert_allclose(model.geom_pos[g], s['local_pos'], atol=1e-9, err_msg=b.name)
        links = {b.pybullet_link} | {j.pybullet_index for j in b.joints}
        up_mass = sum(up[k]['mass'] for k in links)
        m = case['total_mass']
        if b.name == 'waist':
            assert up_mass == 0.0 and model.body_mass[bid] == pytest.approx(0.13 * m)
        elif b.name == 'hips':
            assert up_mass == pytest.approx(0.27 * m) and model.body_mass[bid] == pytest.approx(0.14 * m)
        else:
            assert model.body_mass[bid] == pytest.approx(up_mass, rel=1e-12), b.name
    assert sum(model.body_mass) == pytest.approx(case['total_mass'], rel=1e-12)
    names = joint_names_by_index()
    for idx, name in names.items():
        jid = model.joint(name).id
        assert model.jnt_range[jid, 0] == pytest.approx(up[idx]['lower'], abs=1e-12), name
        assert model.jnt_range[jid, 1] == pytest.approx(up[idx]['upper'], abs=1e-12), name
    assert params.hand_radius == pytest.approx(case['hand_radius'], abs=1e-15)


def test_body_size_defaults_and_keys():
    assert BodySize().resolved_mass('male') == 78.4 and BodySize().resolved_mass('female') == 62.5
    assert BodySize().is_default('male') and BodySize(78.4).is_default('male')
    assert not BodySize(78.4, 1.1).is_default('male') and not BodySize(60.0).is_default('female')
    assert BodySize(60, 0.9, 1.1).key('male') == (60.0, 0.9, 1.1)
    with pytest.raises(ValueError):
        params_for('other')


# --------------------------------------------------------------------------- draws
def test_draws_match_upstream_human_init():
    """draw_human with np.random.RandomState(seed) reproduces upstream Human.init + create_human's skin draw
    exactly: 600 records (seeds 0-99, right arm / left arm / head, 'random' and 'no_tremor'), including
    the number of draws (the generator's next uniform())."""
    n = 0
    with open(os.path.join(REF, 'human_draws_compact.jsonl')) as f:
        for line in f:
            r = json.loads(line)
            rs = np.random.RandomState(r['seed'])
            d = draw_human(rs, JOINT_GROUP_INDICES[r['set']], 'random', r['impairment_arg'])
            assert (d.gender, d.impairment) == (r['gender'], r['impairment'])
            assert d.limit_scale == r['limit_scale'] and d.strength == r['strength']
            assert np.array_equal(d.tremors, np.array(r['tremors']))
            assert rs.uniform() == r['next_uniform']
            n += 1
    assert n == 600


def test_draw_rules():
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(400):
        d = draw_human(rng, JOINT_GROUP_INDICES['head'], 'female', 'random')
        seen.add(d.impairment)
        assert d.gender == 'female'
        assert (d.limit_scale == 1.0) == (d.impairment != 'limits') and 0.5 <= d.limit_scale <= 1.0
        assert (d.strength == 1.0) == (d.impairment != 'weakness') and 0.25 <= d.strength <= 1.0
        assert np.all(np.abs(d.tremors) <= np.deg2rad(20)) and len(d.tremors) == 4
        assert (np.count_nonzero(d.tremors) > 0) == (d.impairment == 'tremor')
        assert 0.4 <= d.skin_value <= 0.8
    assert seen == {'none', 'limits', 'weakness', 'tremor'}
    arm = [draw_human(rng, JOINT_GROUP_INDICES['right_arm'], impairment='tremor').tremors for _ in range(50)]
    assert np.abs(arm).max() <= np.deg2rad(10) and np.abs(arm).max() > np.deg2rad(9)
    assert {draw_human(rng, JOINT_GROUP_INDICES['right_arm'], impairment='no_tremor').impairment
            for _ in range(200)} == {'none', 'limits', 'weakness'}
    with pytest.raises(ValueError):
        draw_human(rng, (), gender='other')
    with pytest.raises(ValueError):
        draw_human(rng, (), impairment='sleepy')


def test_scratch_itch_draws_are_the_same_rule():
    """ScratchItch keeps its own draws (card #85); after the floor friction they equal draw_human's."""
    from assistive_mujoco.envs.scratch_itch_envs import ScratchItchJacoEnv
    env = ScratchItchJacoEnv.__new__(ScratchItchJacoEnv)
    for seed in range(30):
        env.np_random = np.random.default_rng(seed)
        a = ScratchItchJacoEnv._sample_human(env)
        rng = np.random.default_rng(seed)
        rng.uniform(0.025, 0.5)
        b = draw_human(rng, JOINT_GROUP_INDICES['right_arm'])
        assert (a['gender'], a['impairment'], a['limit_scale'], a['strength'], a['skin_value']) == (
            b.gender, b.impairment, b.limit_scale, b.strength, b.skin_value)
        assert np.array_equal(a['tremors'], b.tremors)


# --------------------------------------------------------------------------- static joints
def test_static_joint_rule_is_setup_joints():
    arm = JOINT_GROUP_INDICES['right_arm']
    everything = list(ALL_JOINT_INDICES)
    others = [j for j in everything if j not in arm]
    # ScratchItch: reactive force 1 keeps the arm live for every impairment
    for imp in ('none', 'limits', 'weakness', 'tremor'):
        assert static_joint_indices(arm, imp, False, 1.0) == others
    # Feeding/Drinking/BedBathing: no reactive force -> live only with a tremor
    assert static_joint_indices(arm, 'none', False, None) == everything
    assert static_joint_indices(arm, 'tremor', False, None) == others
    # a controllable human keeps its joints live; use_static_joints=False keeps everything live
    assert static_joint_indices(arm, 'none', True, None) == others
    assert static_joint_indices(arm, 'none', False, None, use_static_joints=False) == []
    assert live_joints(group_joints('head'), 'tremor', False, None) == group_joints('head')
    assert live_joints(group_joints('head'), 'limits', False, None) == ()
    assert len(everything) == 41 and len(joint_names_by_index()) == 41   # upstream's 42 joints but the fixed 24


def test_joint_tables():
    names = joint_names_by_index()
    assert len(names) == 41 and 24 not in names and set(names) == set(ALL_JOINT_INDICES)
    assert group_joints('right_arm')[0] == 'j_right_pecs_x' and group_joints('head') == (
        'j_neck', 'j_head_x', 'j_head_y', 'j_head_z')
    assert len(group_joints('right_leg')) == 7 and group_joints('left_leg')[3] == 'j_left_knee'
