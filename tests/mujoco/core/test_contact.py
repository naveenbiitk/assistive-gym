"""Card #81: the port's contact settings (assistive_mujoco/core/contact.py).

Pins the chosen solref, solimp and sliding friction, checks they reach the compiled model and the
contacts MuJoCo builds from it, and that MuJoCo's pair rule then gives upstream's pair friction (Bullet
multiplies 0.5 x 0.5; card #84 bodies.csv). Why these values: core/contact.py and the hub's
experiments/2026-12-10-card81-contact-calibration.md.
"""
import numpy as np
import pytest
import mujoco

from assistive_mujoco.core import contact
from assistive_mujoco.envs.scratch_itch_envs import ScratchItchJacoEnv

UPSTREAM_LINK_FRICTION = 0.5          # Bullet's default lateral friction, on every robot, human, tool link
UPSTREAM_PAIR_FRICTION = UPSTREAM_LINK_FRICTION * UPSTREAM_LINK_FRICTION
MOUNT_CONTACT_SEED = 0                # starts with the hand touching Jaco link 1 (test_forces_ik_lifetime.py)


def test_chosen_values():
    assert contact.SOLREF == (0.04, 1.0)
    assert contact.SOLIMP == (0.9, 0.95, 0.001, 0.5, 2.0)
    assert contact.FRICTION[0] == pytest.approx(UPSTREAM_PAIR_FRICTION)
    assert contact.EXCLUDE == ('floor',)


def test_time_constant_is_not_changed_by_refsafe():
    """MuJoCo raises a solref time constant below 2 timesteps to 2 timesteps (refsafe); the chosen value
    is that bound at the port's 0.02 s step, so the model runs with the value written down."""
    assert contact.SOLREF[0] >= 2 * ScratchItchJacoEnv.TIME_STEP - 1e-12
    model = ScratchItchJacoEnv.compiled_model('male')
    assert not model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_REFSAFE


@pytest.mark.parametrize('gender', ['male', 'female'])
def test_settings_on_every_colliding_geom_but_the_floor(gender):
    model = ScratchItchJacoEnv.compiled_model(gender)
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
    geoms = contact.contact_geoms(model)
    assert floor >= 0 and floor not in geoms
    colliding = [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
    assert sorted(geoms + [floor]) == colliding
    for g in geoms:
        np.testing.assert_array_equal(model.geom_solref[g], contact.SOLREF)
        np.testing.assert_array_equal(model.geom_solimp[g], contact.SOLIMP)
        np.testing.assert_array_equal(model.geom_friction[g], contact.FRICTION)
    # the floor keeps MuJoCo's contact defaults; its sliding friction is drawn at every reset
    np.testing.assert_array_equal(model.geom_solref[floor], (0.02, 1.0))


def test_robot_human_contacts_get_upstream_pair_friction():
    env = ScratchItchJacoEnv()
    try:
        env.reset(seed=MOUNT_CONTACT_SEED)
        m, d = env.sim.model, env.sim.data
        groups = [env.robot_geoms, env.tool_geoms, env.human_geoms, env.furniture_geoms]
        for gs in groups:
            assert gs and all(m.geom_friction[g, 0] == pytest.approx(UPSTREAM_PAIR_FRICTION) for g in gs)
        human = set(env.human_geoms)
        robot_tool = set(env.robot_geoms + env.tool_geoms)
        n = 0
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in human and g2 in robot_tool) or (g2 in human and g1 in robot_tool):
                n += 1
                assert c.friction[0] == pytest.approx(UPSTREAM_PAIR_FRICTION)
                np.testing.assert_allclose(c.solref, contact.SOLREF)
        assert n > 0, 'seed %d no longer starts with a robot-human contact' % MOUNT_CONTACT_SEED
    finally:
        env.close()
