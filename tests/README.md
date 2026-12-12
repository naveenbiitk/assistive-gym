# Tests

Run from the repository root. `tests/mujoco` is the MuJoCo port's; the PyBullet package's tests are in
`legacy/tests` (`python -m pytest -q legacy/tests`, needs `pip install -e ".[pybullet,train,test]"`).

```
python -m pytest -q tests/               # the default run: everything but the long seed sweeps
python -m pytest -q -m slow tests/       # the long seed sweeps only
python -m pytest -q -m "" tests/         # everything
```

`slow` marks the long seed sweeps (card #140). `pyproject.toml` leaves them out
by default, also when a test is named on the command line, so add `-m ""` to run
one of them by its node id. Any `-m` on the command line replaces that default
filter, so `-m "not parity"` also runs the slow tests; use
`-m "not parity and not slow"` to leave both out.

| Test (`slow`) | Full sweep | In the default run |
| --- | --- | --- |
| `test_force_bound_100_seeds_200_random_steps` (`mujoco/envs/test_upstream_physics.py`) | 100 seeds x 200 steps | `test_force_bound_10_seeds_200_random_steps`, seeds 0-9 |
| `test_100_seeds_10_random_steps_no_nan_no_large_force` (`mujoco/envs/test_forces_ik_lifetime.py`) | 100 seeds x 10 steps | `test_10_seeds_10_random_steps_no_nan_no_large_force`, seeds 0-9 |
| `test_tremor_human_trembles_with_bounded_forces`, the `100 seeds` and `25 seeds` cases (`mujoco/agents/test_human_tremor.py`) | 100 or 25 seeds x 200 steps per case | the `10 seeds` cases, seeds 0-9 |
| `test_arm_falling_onto_the_robot_50_poses` (`mujoco/envs/test_clamp_under_contact.py`), 3 cases | 50 start poses x 50 steps per case, 130 s | `test_arm_falling_onto_the_robot_rises_no_higher_than_upstream`, seeds 1 and 8 |
| `test_random_rollouts_independent_seeds` (`mujoco/envs/test_dressing.py`), 6 cases | seeds 100-109 x 200 steps per robot; cloth force over substeps under `CLOTH_FORCE_LIMIT` | `test_random_rollout_200_steps` (7 episodes with large forces, seeds 2-8) and `test_stretch_seed_5_keeps_dragging_the_sleeve_across_the_thighs` |

Run the slow set after a change to physics, contacts, servos, the human model or
a robot's reset. A new test that sweeps many seeds should be marked `slow` and
keep a short version in the default run.
