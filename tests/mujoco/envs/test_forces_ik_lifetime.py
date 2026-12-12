"""Contact forces at reset, the initial-pose IK, close() and a long random run."""
import gc
import weakref

import numpy as np
import pytest

from assistive_mujoco.core.ik import quat_distance
from assistive_mujoco.core.transforms import quat_from_euler
from assistive_mujoco.envs.agents.robot import InitialPoseError

FORCE_LIMIT = 1000.0  # N, the card #44 threshold


def _no_large_force_10_random_steps(env, n_seeds):
    worst = []
    for seed in range(n_seeds):
        obs, _ = env.reset(seed=seed)
        assert np.all(np.isfinite(obs))
        env.action_space.seed(seed)
        peak = 0.0
        for _ in range(10):
            obs, reward, _, _, info = env.step(env.action_space.sample())
            assert np.all(np.isfinite(obs)) and np.isfinite(reward)
            assert np.all(np.isfinite(env.sim.data.qpos)) and np.all(np.isfinite(env.sim.data.qvel))
            peak = max(peak, info['total_force_on_human'])
        worst.append(peak)
    worst = np.array(worst)
    assert worst.max() < FORCE_LIMIT, 'seeds over %g N: %s' % (FORCE_LIMIT, np.flatnonzero(worst >= FORCE_LIMIT))


def test_10_seeds_10_random_steps_no_nan_no_large_force(shared_env):
    """The default run's part of the sweep below (card #140)."""
    _no_large_force_10_random_steps(shared_env, 10)


@pytest.mark.slow
def test_100_seeds_10_random_steps_no_nan_no_large_force(shared_env):
    _no_large_force_10_random_steps(shared_env, 100)


# Initial-pose IK acceptance (card #67, Codex review finding 3). Seeds 0-39 give 40 IK targets,
# (-0.6, 0, 0.8) +- 5 cm, the same in both simulators for the same seed (the draws before the
# IK are the reference's; targets compared in the card #67 run 4 check). The PyBullet reference
# (up to 1000 restarts per IK call, up to 3 calls in init_robot_pose; one call per reset on these
# seeds) reaches all but seeds 11, 28, 34 and 35; the port (100 restarts) must reach
# every target the reference reaches. It may reach more (it reaches seed 35).
IK_SEEDS = range(40)
REFERENCE_UNREACHED = {11, 28, 34, 35}
REQUIRED_REACHED = set(IK_SEEDS) - REFERENCE_UNREACHED     # 36 targets


# Upstream's seated pose is clipped to the joint limits that limit_scale shrinks (card #85). Below a
# limit_scale of 90/128 (elbow range -128 s degrees) the right elbow cannot bend to 90 degrees and the
# hand rests next to the Jaco's link 1 and link 2. The reset then ranks the IK solutions (no contact,
# target reached, whole-robot clearance; card #85 review, finding 1). On seeds 0-39 the whole robot
# still comes within 5 cm of the hand on MOUNT_CONFLICT_SEEDS, and the hand touches link 1 on
# MOUNT_CONTACT_SEEDS: no restart's solution is contact-free there. (Run 2's rule, without the
# ranking, also left seed 6 at 4.9 cm.)
MOUNT_CONFLICT_SEEDS = {0, 16, 20, 27, 30}
MOUNT_CONTACT_SEEDS = {0, 16, 20, 27, 30}
ELBOW_CLIP_SCALE = 90.0 / 128.0


def test_initial_pose_ik_reaches_target_and_keeps_clearance(shared_env):
    """Every reset, whether the IK reached its target or not, keeps 5 cm between the moving
    part of the robot (links 3-7, gripper, tool) and the person, and does not touch the
    wheelchair. The whole robot keeps the clearance, and nothing touches the person, except
    on the seeds where the seated pose puts the hand next to the robot's shoulder
    (MOUNT_CONFLICT_SEEDS, all 'limits' with limit_scale < 90/128; reported in info), where
    only link 1 or link 2 come closer. The IK reaches (position and orientation within the
    1 cm / 0.01 success threshold) every target in REQUIRED_REACHED."""
    env = shared_env
    target_quat = quat_from_euler(env.robot.toc_ee_orient_rpy['scratch_itch'])
    reached = set()
    conflicts = set()
    contacts = set()
    for seed in IK_SEEDS:
        _, info = env.reset(seed=seed)
        assert np.all(np.abs(env.target_ee_pos - [-0.6, 0, 0.8]) <= 0.05)
        moving = env.robot_moving_geoms + env.tool_geoms
        assert env.sim.min_distance(moving, env.human_geoms, 1.0) >= env.human_clearance == 0.05, seed
        assert env.sim.min_distance(env.robot_geoms + env.tool_geoms, env.furniture_geoms, 1.0) > 0.0, seed
        whole = env.sim.min_distance(env.robot_geoms + env.tool_geoms, env.human_geoms, 1.0)
        assert info['human_clearance'] == pytest.approx(whole)
        if whole < env.human_clearance:
            conflicts.add(seed)
            assert info['impairment'] == 'limits' and info['limit_scale'] < ELBOW_CLIP_SCALE, (seed, info)
            assert env.sim.min_distance(env.robot_mount_geoms, env.human_geoms, 1.0) == pytest.approx(whole)
            if whole <= 0:
                contacts.add(seed)
        else:
            assert env.total_force_on_human == 0.0 and env.tool_force == 0.0, seed
        pos, quat = env.sim.site_pose(env.ee_site)
        on_target = (np.linalg.norm(pos - env.target_ee_pos) < env.ik_success_threshold
                     and quat_distance(target_quat, quat) < env.ik_success_threshold)
        assert on_target == env.ik_success, seed
        if on_target:
            reached.add(seed)
    assert REQUIRED_REACHED <= reached, 'required targets not reached: %s' % sorted(REQUIRED_REACHED - reached)
    assert conflicts == MOUNT_CONFLICT_SEEDS
    assert contacts == MOUNT_CONTACT_SEEDS


def test_initial_pose_prefers_contact_free_then_reached_then_clearance(env, monkeypatch):
    """The ranking of ScratchItchEnv._initial_pose on made-up IK solutions: a contact-free pose
    beats one that reaches the target with contact; among those that touch, the smallest
    penetration wins; the search stops at the first solution that reaches the target with
    the whole robot 5 cm away; a rejected pose (None) is never used."""
    env.reset(seed=1)

    def run(candidates):
        # candidates: (reached, error, clearance or None); q encodes the index
        def solutions(rng, target_pos, target_quat, max_restarts, success_threshold):
            for i, (reached, err, _) in enumerate(candidates):
                yield i + 1, np.full(7, float(i)), reached, err
        monkeypatch.setattr(env.ik, 'solutions', solutions)
        monkeypatch.setattr(env, '_initial_pose_clearance', lambda q: candidates[int(q[0])][2])
        reached, q, used = env._initial_pose(np.zeros(3), np.array([1.0, 0, 0, 0]))
        return reached, (None if q is None else int(q[0])), used

    assert run([(True, 0.001, -0.01), (False, 0.2, 0.001)]) == (False, 1, 2)       # contact-free first
    assert run([(True, 0.001, 0.01), (False, 0.001, 0.06)]) == (True, 0, 2)        # then reached
    assert run([(True, 0.002, -0.03), (True, 0.001, -0.04)]) == (True, 0, 2)       # least penetration
    assert run([(True, 0.002, 0.02), (True, 0.009, 0.05), (True, 0.0, 0.05)]) == (True, 1, 2)   # stop at 5 cm
    assert run([(True, 0.0, None), (False, 0.3, 0.05)]) == (False, 1, 2)          # None is never used
    assert run([(True, 0.0, None)]) == (False, None, 1)


def test_reset_avoids_contact_when_an_ik_solution_allows_it(shared_env):
    """Seed 874 (limits, limit_scale 0.60): card #85 run 2's rule took the first reaching
    solution that kept the moving arm 5 cm away, with link 2 0.4 mm inside the hand (Codex
    review, finding 1). A contact-free solution that reaches the target exists and is used."""
    env = shared_env
    _, info = env.reset(seed=874)
    assert info['impairment'] == 'limits' and info['ik_success']
    assert info['human_clearance'] > 0.0
    assert env.total_force_on_human == 0.0


def test_ik_fallback_is_the_closest_accepted_pose(shared_env):
    """An unreachable target: the solver returns the closest restart solution that passes
    accept(), not a closer one that fails it. The restarts are replayed from the same random
    generator. (The case the old code got wrong, no solution accepted, is the next test.)"""
    env = shared_env
    env.reset(seed=0)
    ik = env.ik
    far = np.array([-0.6, 0.0, 2.5])                       # out of the arm's reach
    quat = quat_from_euler(env.robot.toc_ee_orient_rpy['scratch_itch'])
    accept = lambda q: q[0] > 0                            # rejects about half of the solutions
    n = 12
    replay = np.random.default_rng(3)
    candidates = []
    for _ in range(n):
        q0 = ik.sample_lower + (ik.sample_upper - ik.sample_lower) * replay.random(len(ik.qadr))
        q, pos_err, rot_err = ik.solve(far, quat, q0)
        candidates.append((pos_err + rot_err, accept(q), q))
    assert any(ok for _, ok, _ in candidates) and not all(ok for _, ok, _ in candidates)
    closest = min(candidates, key=lambda c: c[0])
    expected = min((c for c in candidates if c[1]), key=lambda c: c[0])[2]
    ok, q, used = ik.random_restarts(np.random.default_rng(3), far, quat, max_restarts=n, accept=accept)
    assert not ok and used == n and accept(q)
    np.testing.assert_array_equal(q, expected)
    np.testing.assert_array_equal(env.sim.data.qpos[env.robot_qadr], q)
    assert not closest[1]          # a closer solution existed and was rejected


def test_ik_without_an_accepted_pose_returns_none(shared_env):
    env = shared_env
    env.reset(seed=0)
    q_before = env.sim.data.qpos[env.robot_qadr].copy()
    quat = quat_from_euler(env.robot.toc_ee_orient_rpy['scratch_itch'])
    ok, q, n = env.ik.random_restarts(np.random.default_rng(0), env.target_ee_pos, quat, max_restarts=5,
                                      accept=lambda q: False)
    assert (ok, q, n) == (False, None, 5)
    np.testing.assert_array_equal(env.sim.data.qpos[env.robot_qadr], q_before)   # joints put back


def test_reset_refuses_to_start_without_clearance(env, monkeypatch):
    """If no IK solution keeps the clearance, reset() raises instead of starting near the person."""
    monkeypatch.setattr(env, '_initial_pose_clearance', lambda q: None)
    with pytest.raises(InitialPoseError):
        env.reset(seed=0)


def test_close_releases_the_model(env):
    """close() drops every reference the env holds to its models and data: the simulators
    and the IK solver (Codex review of card #67, finding 1). Weak references show that the
    MjModel and MjData objects are freed, so a reference kept anywhere in the env fails."""
    env.reset(seed=0)              # female
    env.action_space.seed(0)
    for _ in range(3):
        env.step(env.action_space.sample())
    first_ik = env.ik
    env.reset(seed=2)              # male: a second simulator
    assert set(env._sims) == {'female', 'male'}
    assert first_ik is not env.ik and first_ik.model is None and first_ik.data is None   # replaced solver closed
    refs = [weakref.ref(o) for sim in env._sims.values() for o in (sim.model, sim.data)]
    ik = env.ik
    assert ik.model is env.sim.model and ik.data is env.sim.data
    sims = [weakref.ref(sim) for sim in env._sims.values()]
    env.close()
    gc.collect()
    assert env.sim is None and env._sims == {} and env.ik is None
    assert ik.model is None and ik.data is None
    assert all(r() is None for r in sims)
    alive = [r() for r in refs if r() is not None]
    assert not alive, 'still referenced after close(): %s' % [type(o).__name__ for o in alive]
    with pytest.raises(RuntimeError):
        env.reset(seed=0)
    env.close()  # idempotent


def test_1000_random_steps(env):
    env.reset(seed=11)
    env.action_space.seed(11)
    episodes = 0
    for _ in range(1000):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.all(np.isfinite(obs)) and np.isfinite(reward)
        if terminated or truncated:
            env.reset()
            episodes += 1
    assert episodes == 5


def test_substep_hook_sees_the_forces_of_every_substep(shared_env):
    """Simulator.on_substep runs once per physics substep (5 per control step). Seed 0 starts
    with the hand touching link 1 (MOUNT_CONTACT_SEEDS). With a zero action the first substep
    starts from the reset state and its force equals the reset state's (with another action
    MuJoCo recomputes it with that action's servo targets; card #85 review 2, finding 2), and
    the force falls within the first control step, so the end-of-step sample alone would miss
    it (card #85 review, finding 2)."""
    env = shared_env
    env.reset(seed=0)
    reset_force = env.total_force_on_human
    assert reset_force > 0
    seen = []
    env.sim.on_substep = lambda: seen.append(env.get_total_force()[0])
    try:
        env.step(np.zeros(env.action_robot_len))
    finally:
        env.sim.on_substep = None
    assert len(seen) == env.n_substeps == 5
    assert seen[0] == pytest.approx(reset_force, rel=1e-6)
    assert max(seen) > env.total_force_on_human
