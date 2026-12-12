"""BedBathing and ArmManipulation, stepped against upstream where there is contact (card #71, review
round 1): what ``env.step()`` returns, not the reward formula on recorded values.

Reference values: upstream Assistive Gym ``fb799c3``, recorded by the research hub's
``experiments/files/2026-12-11-card71-upstream-ref/make_contact_steps.py`` (``reference/upstream_fb799c3/
card71/``; ``ASSISTIVE_UPSTREAM_REFERENCE_CARD71`` points at another recording). Upstream's own
``env.step()`` ran from each state; the port replays the same state (the person's draws and pose, the
robot's joints) and steps with its own wiping mask.

Four recordings:

* ``arm_poses``: ArmManipulation, the person's arm set through 17 poses from far to near the target and
  back, one ``step`` each. Reward, distance and the success flag either side of the -0.7 threshold.
* ``scooper``: ArmManipulation, the scooper placed by inverse kinematics 7, 5 and 3 cm above the forearm,
  three steps each. Reward with a force on the person.
* ``sequence``: BedBathing, seeds 21-26, the wiper placed by inverse kinematics 3, 6 and 12 mm into
  one wiping point after another (the points on the forearm's upper side, then the upper arm's), one
  ``step`` each, the mask kept from step to step. The substep rule of ``BedBathingEnv`` was chosen on these.
* ``sequence_heldout``: the same protocol on seeds 40-43 (Jaco) and 40-41 (PR2), recorded after the rule was
  fixed (``make_contact_steps.py --first-seed 40``): people with joint limits or weakness, a female body (91
  points) as well as male (129). Nothing was tuned on it.

What agrees and what does not is in ``docs/mujoco-migration.md`` section 11; the xfail marks here pin
the differences so that fixing one turns its test red (strict) until the mark is removed. The sequential
wipe was first compared with the contacts read at the end of the step: the port wiped 0.11-0.58 of upstream's
points and never reached the success count. It reads the wiper's contacts after every physics substep now
(``BedBathingEnv.collect_substep_wiping``): in upstream's recorded step the wiper's contact is still listed
after the fifth substep, in the port's the wiper has already left by then (hub ``probes/``)."""
import numpy as np
import pytest

from bed_replay import grouped, read_reference, replay_reset, set_arm, set_robot

ZEROS = {'BedBathing': np.zeros(7, dtype=np.float32), 'ArmManipulation': np.zeros(14, dtype=np.float32)}
THRESHOLD = -0.7        # ArmManipulation's success: the best arm distance so far reaches this


@pytest.fixture(scope='module')
def envs():
    import gymnasium as gym
    made = {}

    def get(task, robot):
        if (task, robot) not in made:
            made[(task, robot)] = gym.make('assistive_mujoco/%s%s-v0' % (task, robot))
        return made[(task, robot)]
    yield get
    for e in made.values():
        e.close()


@pytest.fixture(scope='module', autouse=True)
def first_base():
    """Resets stop at the first base pose that reaches the goals: every state here is replayed from
    the recording anyway."""
    from assistive_mujoco.envs.agents import robot as robot_module
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(robot_module, 'TOC_ATTEMPTS', 1)
        yield


# --------------------------------------------------------------------------- arm poses
ARM_GAP = 'the same arm poses as Jaco and PR2 take this robot\'s port arm away from upstream\'s (not understood, card #71 round 1)'
ARM_CASES = [('Jaco', 20), ('Jaco', 21), ('PR2', 20), ('PR2', 21), ('Baxter', 21), ('Sawyer', 21),
             pytest.param('Baxter', 20, marks=pytest.mark.xfail(strict=True, reason=ARM_GAP)),
             pytest.param('Sawyer', 20, marks=pytest.mark.xfail(strict=True, reason=ARM_GAP))]


@pytest.fixture(scope='module')
def arm_poses():
    return grouped(read_reference('arm_poses.jsonl.gz'), ('robot', 'seed'))


@pytest.mark.parametrize('robot, seed', ARM_CASES)
def test_arm_poses_step_reward_distance_and_success_match_upstream(envs, arm_poses, robot, seed):
    """Seventeen arm poses through ``step()``: the distance to the target is within 3 cm of upstream's
    (measured 2.6 cm at most), the reward within 0.06 once the arm has stopped (steps 3 on; 0.055),
    and ``task_success`` is upstream's wherever the best distance is not within 2.5 cm of -0.7 (the
    two models' arms differ by about 1.2 cm there). The poses cross the threshold: both outcomes occur."""
    reset, poses = arm_poses[(robot, seed)]
    env = envs('ArmManipulation', robot)
    u = replay_reset(env, reset)
    flags = set()
    for pose in poses:
        set_arm(u, pose['joints'], pose['angles'])
        _, reward, _, _, info = env.step(ZEROS['ArmManipulation'])
        assert abs(u.arm_distance() - pose['distance_after']) < 0.03, pose['k']
        assert abs(info['best_arm_distance'] - pose['task_success_value']) < 0.025, pose['k']
        if pose['k'] >= 3:
            assert abs(reward - pose['reward']) < 0.06, pose['k']
        if abs(pose['task_success_value'] - THRESHOLD) > 0.025:
            assert info['task_success'] == pose['success'], (pose['k'], info['best_arm_distance'])
        flags.add(int(info['task_success']))
        assert np.isfinite(reward) and u.total_force_on_human < 1000.0
    assert flags == {0, 1} and {p['success'] for p in poses} == {0, 1}


# --------------------------------------------------------------------------- scooper contact
SCOOPER_GAP = ('with the scooper in contact the port reads a force on the person of 33-146 N where upstream reads 0-28 N '
               '(Jaco seed 21), and 0-555 N where upstream reads 57-137 N (Sawyer seed 21): rewards off by up to 1.2 and 2.4 '
               '(card #71 round 1)')
SCOOPER_CASES = [('Jaco', 20, 0.25), ('PR2', 20, 0.55), ('PR2', 21, 0.55), ('Sawyer', 20, 0.65),
                 pytest.param('Jaco', 21, 0.55, marks=pytest.mark.xfail(strict=True, reason=SCOOPER_GAP)),
                 pytest.param('Sawyer', 21, 0.65, marks=pytest.mark.xfail(strict=True, reason=SCOOPER_GAP))]


@pytest.fixture(scope='module')
def scooper():
    return grouped(read_reference('scooper.jsonl.gz'), ('robot', 'seed'))


@pytest.mark.parametrize('robot, seed, tolerance', SCOOPER_CASES)
def test_scooper_in_contact_step_reward_matches_upstream(envs, scooper, robot, seed, tolerance):
    """The scooper placed on the forearm at three heights and stepped three times each: the port's reward
    is within ``tolerance`` of upstream's (the largest difference measured on this seed, rounded up) on
    every step, and the force on the person stays below the 1000 N bound. A contact is also read:
    the port's total force on the person is not zero at every one of the nine steps."""
    reset, rows = scooper[(robot, seed)]
    env = envs('ArmManipulation', robot)
    u = replay_reset(env, reset)
    forces = []
    for row in rows:
        if row['kind'] != 'place':
            continue
        if row['k'] == 0:
            replay_reset(env, reset)
            set_robot(u, row['placed'])
        _, reward, _, _, info = env.step(ZEROS['ArmManipulation'])
        forces.append(u.total_force_on_human)
        assert abs(reward - row['reward']) < tolerance, (row['height'], row['k'], reward, row['reward'])
        assert u.total_force_on_human < 1000.0
    assert len(forces) == 9 and max(forces) > 0.0


# --------------------------------------------------------------------------- a sequential wipe
DESIGN = [('Jaco', 21), ('Jaco', 22), ('Jaco', 23), ('Jaco', 26), ('PR2', 21), ('PR2', 22)]    # sequence.jsonl.gz: the rule was chosen on these
HELD_OUT = [('Jaco', 40), ('Jaco', 41), ('Jaco', 42), ('Jaco', 43), ('PR2', 40), ('PR2', 41)]  # sequence_heldout.jsonl.gz: recorded after
SEQUENCES = DESIGN + HELD_OUT
DEPTHS = (0.003, 0.006, 0.012)
EPISODES = [pytest.param(r, s, d, id='%s-s%d-%gmm' % (r, s, d * 1000)) for r, s in SEQUENCES for d in DEPTHS]

@pytest.fixture(scope='module')
def sequences():
    return grouped(read_reference('sequence.jsonl.gz') + read_reference('sequence_heldout.jsonl.gz'),
                   ('robot', 'seed', 'depth'))


@pytest.fixture(scope='module')
def replay(envs, sequences):
    """``replay(robot, seed, depth)``: upstream's held-out sequential wipe through the port's ``step()``,
    the port's own mask kept from one placement to the next. Replayed once per episode."""
    done = {}

    def run(robot, seed, depth):
        if (robot, seed, depth) in done:
            return done[(robot, seed, depth)]
        reset, rows = sequences[(robot, seed, depth)]
        env = envs('BedBathing', robot)
        u = replay_reset(env, reset)
        total, steps = u.total_target_count, []
        for row in (r for r in rows if r['kind'] == 'place'):
            set_robot(u, row['placed'])
            before = u.target_remaining.copy()
            _, reward, _, _, info = env.step(ZEROS['BedBathing'])
            ended_on_arm = sum(1 for c in u.sim.contact_points(u.tool_geoms, u.human_geoms) if c[0] in u.cloth_geoms)
            steps.append(dict(reward=reward, wiping=info['reward_terms']['wiping'], success=info['task_success'],
                              ended_on_arm=ended_on_arm,
                              new=int(u.new_contact_points), count=int(u.task_success), force=u.total_force_on_human,
                              tool_force=u.tool_force_on_human, before=before, after=u.target_remaining.copy(),
                              up=row))
        done[(robot, seed, depth)] = (total, u, steps)
        return done[(robot, seed, depth)]
    return run


@pytest.mark.parametrize('robot, seed, depth', EPISODES)
def test_stepped_wipe_counts_each_point_once_and_pays_five(replay, robot, seed, depth):
    """Upstream's held-out placements, stepped with the port's own mask: a wiped point stays wiped, the
    count is the mask's, the wiping reward is 5 per new point, and ``task_success`` is the count passing
    30 % of the points (``info`` and the count agree on every step)."""
    total, u, steps = replay(robot, seed, depth)
    assert len(steps) >= 10 and total in (91, 129)
    count = 0
    for s in steps:
        assert not (s['after'] & ~s['before']).any()                   # nothing comes back
        assert s['new'] == int(s['before'].sum() - s['after'].sum())
        count += s['new']
        assert s['count'] == count == int(total - s['after'].sum())
        assert s['wiping'] == 5.0 * s['new'] and np.isfinite(s['reward'])
        assert s['success'] == int(count >= 0.3 * total)


@pytest.mark.parametrize('robot, seed, depth', EPISODES)
def test_stepped_wipe_reward_off_the_wipe_matches_upstream(replay, robot, seed, depth):
    """With no force but the tool's on the person in either run, the reward without the wiping term is
    upstream's: the median difference over the episode is under 0.12 (the largest episode median is 0.101;
    over the 323 such steps of all 18 episodes the median is 0.028 and 94 % are within 0.25). The other
    steps differ in the force on the person, which the port reads where upstream does not and the reverse."""
    _, _, steps = replay(robot, seed, depth)
    clean = [s for s in steps if s['force'] - s['tool_force'] < 1 and s['up']['total_force_on_human'] - s['up']['tool_force_on_human'] < 1]
    assert len(clean) >= 5
    diff = [abs((s['reward'] - 5.0 * s['new']) - (s['up']['reward'] - 5.0 * s['up']['new_contact_points'])) for s in clean]
    assert np.median(diff) < 0.12, (len(clean), np.round(diff, 2).tolist())


@pytest.mark.parametrize('robot, seed, depth', EPISODES)
def test_stepped_wipe_counts_like_upstream(replay, robot, seed, depth):
    """What the card asks of the port: from the same placements, one ``step()`` each, the port wipes about what
    upstream does: between 0.9 and 1.5 times its count (measured per episode 0.96-1.32 on both sets; 911 points in
    the port against 786 in upstream over the 18 design episodes, 659 against 590 over the 18 held-out ones). Why
    it wipes 1.12-1.16 of upstream's and not 1.00 was not traced."""
    _, _, steps = replay(robot, seed, depth)
    port, upstream = steps[-1]['count'], steps[-1]['up']['task_success_count']
    assert 0.9 * upstream <= port <= 1.5 * upstream, (port, upstream)


@pytest.mark.parametrize('robot, seed, depth', EPISODES)
def test_stepped_wipe_reaches_success_like_upstream(replay, robot, seed, depth):
    """Upstream's success (30 % of the points) is reached in 32 of the 36 episodes (17 of 18 on the design seeds,
    15 of 18 held out), the port's in 33 (the same 15 held out, all 18 on the design seeds): where
    upstream reaches it the port does so up to 17 placements earlier (it wipes 12-16 % more points) and, in one of
    the 33, one placement later (Jaco seed 41, 12 mm)."""
    _, _, steps = replay(robot, seed, depth)
    if not steps[-1]['up']['success']:
        pytest.skip('upstream itself does not reach the success count here (%s seed %d, %g mm)' % (robot, seed, 1000 * depth))
    assert steps[-1]['success'] == 1
    first_up = next(i for i, s in enumerate(steps) if s['up']['success'])
    first_port = next(i for i, s in enumerate(steps) if s['success'])
    assert first_up - 20 <= first_port <= first_up + 2, (first_port, first_up)       # measured -17 to +1


def test_a_wiper_that_leaves_the_arm_within_the_step_still_wipes(replay):
    """The rule behind the two tests above, pinned on its own: a wiper that a placement puts into the arm
    leaves it within the step (traced at 12 mm: the port's cloth moves 10.3 mm in the step, upstream's 5.2 mm),
    so the contact list at the step's end is empty, and the points are wiped from the contacts of the substeps.
    Read at the end only, the port wiped nothing in those steps."""
    wiped, left = 0, 0
    for robot, seed in SEQUENCES:
        for depth in DEPTHS:
            _, _, steps = replay(robot, seed, depth)
            for s in steps:
                if s['ended_on_arm'] == 0:
                    left += 1
                    wiped += s['new'] >= 1
    assert left >= 700 and wiped >= 0.6 * left, (wiped, left)       # measured: 610 of 852 (361 of 516 on the design seeds, 249 of 336 held out)


OVER = ('replaying upstream\'s joints puts the port\'s wiper 3.8-43 mm and fingers up to 35 mm into the person (hub '
        'probes/force_spike_*.txt), where upstream reads 275-384 N the port reads 23-90 kN; Jaco 40 at 12 mm: the '
        'robot\'s own links up to 80 mm into the bed, 1005 N (upstream 42 N)')
OVER_EPISODES = {('Jaco', 21, 0.003), ('Jaco', 40, 0.012), ('Jaco', 43, 0.003), ('Jaco', 43, 0.006), ('Jaco', 43, 0.012)}


@pytest.mark.parametrize('robot, seed, depth', [
    pytest.param(*e.values, id=e.id, marks=[pytest.mark.xfail(strict=True, reason=OVER)] if e.values in OVER_EPISODES else [])
    for e in EPISODES])
def test_stepped_wipe_force_on_the_person_is_bounded(replay, robot, seed, depth):
    """No step of upstream's placements reads 1000 N or more on the person (upstream's largest is 568 N; the
    port's other 31 episodes 851 N at most, Jaco seed 40 at 6 mm), but for five episodes whose placement puts the
    wiper and the gripper deep into the person, or the robot's links into the bed (states upstream's IK reached
    and its contact eased out: 275-384 N, and 42 N for the bed one). Teleported states, not ones random actions
    reach (see the sweep in ``docs/mujoco-migration.md`` section 11)."""
    _, _, steps = replay(robot, seed, depth)
    assert max(s['force'] for s in steps) < 1000.0


def test_a_wipe_that_crosses_the_success_count_sets_task_success_through_step(envs, sequences):
    """The success threshold through ``step()`` and the port's own mask: 38 points (30 % of 129 is 38.7)
    are already wiped at the far end of the upper arm, upstream's placements are stepped, and
    ``task_success`` turns 1 on the step whose wiping takes the count to 39 or more, not before."""
    reset, rows = sequences[('PR2', 21, 0.006)]
    env = envs('BedBathing', 'PR2')
    u = replay_reset(env, reset)
    total = u.total_target_count
    far = np.flatnonzero(u.target_parts == 'upperarm')[-38:]
    u.target_remaining[far] = False
    u.task_success = 38
    flags, counts = [], []
    for row in (r for r in rows if r['kind'] == 'place'):
        set_robot(u, row['placed'])
        _, _, _, _, info = env.step(ZEROS['BedBathing'])
        flags.append(info['task_success'])
        counts.append(int(u.task_success))
        if flags[-1]:
            break
    assert total == 129 and flags[-1] == 1 and sum(flags) == 1
    assert counts[-1] >= 39 and max(counts[:-1], default=38) == 38 and counts[-1] == int(total - u.target_remaining.sum())
