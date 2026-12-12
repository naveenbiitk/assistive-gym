# Upstream reference values for `tests/mujoco/envs/test_mouth_tasks.py`

Recorded by card #70 from upstream Assistive Gym (`Healthcare-Robotics/assistive-gym` `fb799c3`,
unmodified) on pybullet 2.4.8 built from `Zackory/bullet3` `0e932fd`: Feeding and Drinking v1.
Copied unchanged from the research hub, `projects/hri-assistive-sim/experiments/files/2026-12-10-card70-upstream-ref/`,
whose `make_reference.py` made them (parts `resets`: seeded resets of the six robots; `human_resets`: the cooperative envs, Jaco, with
both observations; `counts`:
what upstream's own reward code returns for particles placed by hand).

`reset_state.jsonl.gz` is from card #70's review round 1 (`projects/hri-assistive-sim/experiments/files/2026-12-12-card70-review1/upstream-state/make_reset_state.py`,
same upstream commit and pybullet): what upstream's reset leaves moving, which `resets.jsonl` does not hold. Per task, robot and seed
(the seeds of `resets.jsonl`): the floor's lateral friction (drawn per reset), each particle's world position, orientation, linear and
angular velocity, the robot's joint velocities and a free base's velocity, the tool's velocity, the person's joint velocities. A second run of the
script gave the same value for every key, and `tool_pos`, `target_pos` and `base_pos` equal those of `resets.jsonl` to the last digit. The checksum is that of the uncompressed file (the archive is `gzip -n -9`).

| File | SHA-256 |
| --- | --- |
| `resets.jsonl` | `06dbbfbafb37224ca2c003f78a25c523b2b178d850bf724f39e8ad01aa6f0406` |
| `human_resets.jsonl` | `799f4b569d5fe25766cd982481dbf06c55ca9b6f9fba2faa7bdc39a329301903` |
| `counts.json` | `d801f921f6cbcd98f92e56a597a58426c109be9565718ead5e4c7ce8d2399f0d` |
| `reset_state.jsonl` | `bda4013a9c93ff73bd335c264a473c00d5f865c515b65aae2dc00e7f73a837cb` |

Do not edit. To test against another recording, point `ASSISTIVE_UPSTREAM_REFERENCE_CARD70` at its folder.
