# Upstream reference values for BedBathing and ArmManipulation (card #71)

Recorded by card #71 from upstream Assistive Gym (`Healthcare-Robotics/assistive-gym` `fb799c3`,
unmodified) on pybullet 2.4.8 built from `Zackory/bullet3`. Copied unchanged from the research hub,
`projects/hri-assistive-sim/experiments/files/2026-12-11-card71-upstream-ref/`, whose
`make_reference.py` (resets, steps, wipe, counts), `make_settles.py` (settles on seeds 100-131),
`make_tremor.py` (a trembling arm on the bed), `make_contacts.py` (`hover`, `stroke`, `points`:
wiping and the pressure term's contact count) and, from review round 1, `make_contact_steps.py`
(`arm_poses`, `scooper`, `sequence`: upstream's own `env.step()` with contact, a wipe kept in one episode,
arm poses either side of the success distance; `sequence_heldout` is the same script with `--first-seed 40`, recorded
after the substep wiping rule was fixed on `sequence`) made them. Read by
`tests/mujoco/envs/test_bed_tasks.py`, `test_bed_tasks_contact.py`, `test_human_setups.py` and
`tools/check_card71_*.py`.

| File | SHA-256 |
| --- | --- |
| `resets.jsonl.gz` | `a685f789def241d4401b2e662d1ffb7035ba70df9c7af2320de5860c332e0506` |
| `steps.jsonl.gz` | `59255e3b623b1331abbff8bc356f88bd02fbefff4baedf761d9d45e4fbb3b9bf` |
| `wipe.jsonl.gz` | `f50a4cc1c5a61ec24c2ef5632e850a86ba611a9d90cd66e042b4cb59b4fe5535` |
| `counts.json` | `f1edde3589e08b0d887cc934da9d54bc104cb4a8f08e5ae3f357696dfd4f96f1` |
| `settles_100.jsonl.gz` | `d1fbbe07a08a6fd9a0520a5237b764afe44d421df28620b7de44b1a7b3f1677e` |
| `tremor.jsonl.gz` | `dc69b5f08ffbed076a3a9706f6f2e1356d9202a8dc9b3790914839d39343f944` |
| `hover.jsonl.gz` | `ed5a0210bb06e6eb3b9dfdb5595b66a5cb50c7f0774f5b205441e0667dc1bb3b` |
| `stroke.jsonl.gz` | `429880448484c2f0ade2fa59451e3fb31cb986ef5d88148fe4fcc55c6d8d4cd9` |
| `points.jsonl.gz` | `dd87e73d237a8959603781c9c504c59827496e6bd3bd18bf10b248713a00bfe1` |
| `arm_poses.jsonl.gz` | `7e30f300475fa3f7e7f6b484c053f0c4f941c6ab5150c255e1ea97fac1437133` |
| `scooper.jsonl.gz` | `3c8b2d988db875feede7c45f8a92f69c0bc55b79e142ac0f7c8ae6e3db493038` |
| `sequence.jsonl.gz` | `34f693b52bbe92dfd62c140645535e27413cf0cbfc173ea412f78b850e8d5f61` |
| `sequence_heldout.jsonl.gz` | `73eb795f1e3fcf9763b92e7232da419cb605d8b0a9ec1983f6afa3683e635ffb` |

Do not edit. To test against another recording, point `ASSISTIVE_UPSTREAM_REFERENCE_CARD71` at its folder.
