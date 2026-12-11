# Upstream reference values for card #69 (the human model)

Recorded by card #69 from upstream Assistive Gym (`Healthcare-Robotics/assistive-gym` `fb799c3`,
unmodified) on pybullet 2.4.8 built from `Zackory/bullet3` `0e932fd`, on the jetson. Copied unchanged from the research hub,
`projects/hri-assistive-sim/experiments/files/2026-12-10-card69-human/upstream/`; the scripts that
made them are in that folder's parent (`upstream_human_dump.py`, `compact_draws.py`,
`upstream_tremor.py`) and its `README.md` says how they were run.

* `human_links.json`: upstream's human (`HumanCreation.create_human`) for six size cases (gender,
  mass, radius scale, height scale, limit scale): male and female at their defaults; male 60 kg,
  0.9, 1.1; female 50 kg, 1.2, 0.9; male 100 kg, 1.2, 1.05, limit scale 0.6; female 80 kg, 0.85,
  1.15, limit scale 0.75. Every link's shapes, radius, length, offset, mass, frame and joint
  limits (`getCollisionShapeData`, `getDynamicsInfo`, `getLinkState`, `getJointInfo`).
* `human_draws_compact.jsonl`: `Human.init`'s random draws (gender, impairment, `limit_scale`,
  strength, tremors, then the next `uniform()` of the generator), seeds 0-99 × right arm, left arm,
  head × `random`, `no_tremor`: 600 records. The hub's `human_draws.jsonl` has the same records with
  joint limits and skin colour; Bullet returned one cached RGBA for every body, so the colour was
  dropped (`compact_draws.py`).
* `bed_settle.jsonl`: `BedBathingEnv.reset`'s settle on the bed (lines 118-131), seeds 0-9: the
  joint noise drawn, the start pose, and the settled chest pose, joint angles and speeds.
* `tremor_upstream.csv`: a tremor human in the wheelchair, 100 seeds × 200 steps per case (seated
  right arm, seated head, seated controllable right arm with `RandomState(seed).uniform(-1, 1)`
  actions): peak force on the human, joint speed, non-finite steps, how far each joint trembles.

| File | SHA-256 |
| --- | --- |
| `human_links.json` | `9e435ebb0593e4fb3368c65dbab52e7f6f33db8a957c43947a51daf3dabd15ab` |
| `human_draws_compact.jsonl` | `0600e327411bdbc8b7f90fd8034f703875743cdeecee68de7df683f424b01a46` |
| `bed_settle.jsonl` | `b35f807db41984a362657230ccd7c6f3975c1e71d00eb12e0835668677ae4e0e` |
| `tremor_upstream.csv` | `e14d9963a5b89bece546d621c4837c52e036b28dde116e56827ce9c2775515bd` |

Do not edit (`test_reference_files_match_their_checksums` in `tests/mujoco/agents/test_human_model.py`
checks the table).
