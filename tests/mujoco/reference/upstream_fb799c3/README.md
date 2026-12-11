# Upstream reference values for `tests/mujoco/envs/test_upstream_reference.py`

Recorded by card #84 from upstream Assistive Gym (`Healthcare-Robotics/assistive-gym` `fb799c3`,
unmodified) on pybullet 2.4.8 built from `Zackory/bullet3` `0e932fd`, ScratchItchJaco-v1.
Copied unchanged from the research hub, `projects/hri-assistive-sim/experiments/files/2026-12-09-card84-upstream-ref/`;
that folder's `README.md` and `make_reference.py` say how they were made, and its other files
(touch and force runs, paper table, provenance) are not needed here. `bodies.csv` and `joints.csv`
are from card #84 run 1 (hub `075ed77`); `physics.json`, `resets.jsonl` and `arm_response.csv`
from its run 2 (hub `d00d8b7`, merged as `85cd189`), which records the joint targets upstream
actually sends (`target_*`: the measured angles + 5 × 0.05 × action, with the limit check before
each addition; run 1 had added the increment once) and states that rule in `physics.json`.
Run 2's `resets.jsonl` differs from run 1's only in wall times, and its `arm_response.csv` only
in the `target_*` columns (card #84 `determinism_check_r2.txt`).

| File | SHA-256 |
| --- | --- |
| `physics.json` | `aebb7e9773a0ae4e6d288668f981b02eaec351d4f7fe902b3c0dfd25e270b6bd` |
| `bodies.csv` | `b160c0d7785dacf0f4cc3a9d7845ae6435ca1eb7e9c1c4ef3da64386b1ed0447` |
| `joints.csv` | `f3f3b37538fd13469f75e4100d57161fa9e430e772bcf5705c1800babb9674a9` |
| `resets.jsonl` | `59a3f1f3e252608aec9cd5a383972a5a67ac71b26c9d57d8790874df45544b78` |
| `arm_response.csv` | `60422d63034de7a796d58613477624591df2462a7dd1f1ba4c882fa62481a102` |

Do not edit (`test_bundled_reference_files_match_their_checksums` checks the table). To test against another recording, point `ASSISTIVE_UPSTREAM_REFERENCE` at its folder.
