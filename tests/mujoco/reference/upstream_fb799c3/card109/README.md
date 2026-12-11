# Upstream reference values for the clamp-under-contact test (card #109)

Recorded by card #109 from upstream Assistive Gym (`Healthcare-Robotics/assistive-gym` `fb799c3`,
unmodified) on pybullet 2.4.8 built from `Zackory/bullet3` `0e932fd`, ScratchItchJaco-v1. Made
from the research hub's `projects/hri-assistive-sim/experiments/files/2026-12-11-card109-clamp-contact/`
(`upstream_arm_fall.py` ran upstream at the port's start poses, `make_reference.py` wrote the
file; `run_sweeps.sh` has the commands). `arm_fall.json` holds, for seeds 1-50, the port's start
pose of the Jaco's 7 joints (fork `aa20634`'s reset, per seed and case) and the hand's highest
point above its start in upstream from that pose, with the person's arm under gravity, zero
robot action and 50 control steps. Its `what` field says the rest. Read by
`tests/mujoco/envs/test_clamp_under_contact.py`.

| File | SHA-256 |
| --- | --- |
| `arm_fall.json` | `4dc4468c9e6a456fe5be95107bd0ae457dd0d3a5b23f0b1272098723971ded3f` |

Do not edit (`test_bundled_card109_reference_matches_its_checksum` checks the table). To test against another
recording, point `ASSISTIVE_UPSTREAM_REFERENCE_CARD109` at its folder.
