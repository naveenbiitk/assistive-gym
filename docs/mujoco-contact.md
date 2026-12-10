# Contact forces on the human: MuJoCo port vs upstream Assistive Gym (card #81)

The reference is upstream Assistive Gym `fb799c3` on pybullet built from Zackory's bullet3
`0e932fd` (card #84; owner decision of 2026-12-09 in the hub's `DECISIONS.md`), not the fork's
PyBullet. Everything below is ScratchItchJaco on the jetson (CPU), MuJoCo 3.17.0.

Files are in the research hub under
`projects/hri-assistive-sim/experiments/files/2026-12-10-card81-contact/` (called `contact/`
here): `upstream/` holds upstream's outputs, `port/` the port's, and `README.md` the commands
and commits. The record is `experiments/2026-12-10-card81-contact-calibration.md`.

## 1. Settings chosen

`assistive_mujoco/core/contact.py`, applied by `ScratchItchEnv.build_model` to every colliding
geom except the floor (robot, tool, human, wheelchair; 87 geoms). The floor's friction is drawn
at every reset. These are simulator choices, not asset data, so `assets/build.py` does not
write them.

| Setting | Value | Before card #81 | Why |
| --- | --- | --- | --- |
| `solref` | (0.04 s, 1) | (0.02, 1), which `refsafe` raises to 0.04 at the 0.02 s step | Stiffest stable value at dt 0.02. Its impulses match upstream's within 1.4 % (tool) and 7.1 % (link 6); stiffer contacts throw the tool back (section 3). Same physics as before; the value is now written down and tested. |
| `solimp` | (0.9, 0.95, 0.001, 0.5, 2), MuJoCo's default | same | 0.99 matches upstream's resting penetration better (0.0–0.2 mm against 0.5–0.8 mm under a 2 N push), but it changed no env-level number beyond the run-to-run spread, and harder contacts at dt 0.02 are a risk for the tasks with many contacts (bed, dressing). |
| sliding friction | 0.25 (torsional 0.005, rolling 0.0001, `condim` 3) | 1.0 | Upstream's links all have Bullet's default 0.5, and Bullet multiplies a pair's two values, so its robot–human, tool–human, robot–tool and wheelchair pairs have 0.25 (card #84 `bodies.csv`; `btManifoldResult::calculateCombinedFriction`). MuJoCo takes the larger of a pair's two values, so 0.25 on every geom gives the same pairs 0.25. |

Only the friction changes the port's behaviour: the env with `solref` and `solimp` put back to
MuJoCo's defaults and friction 1.0 (variant `stock`) reproduces the pre-card env cell for cell
over 100 random-action episodes (`port/forces_stock.csv`).

## 2. How it was measured

`tools/card81_contact_checks.py` (port) and the hub's `contact/upstream_contact.py` (upstream,
unmodified; `pybullet.stepSimulation` is wrapped pass-through to read every substep). The
wrapped upstream run reproduces card #84's `forces.csv` and `touch.csv` exactly.

* **probe**: prescribed motion on the upper arm of upstream's seed-0 person, at its itch
  target, the same geometry in both (target and surface normal agree to 1e-8 m). A free copy of
  the tool (0.3 kg, tip first along the normal) or of Jaco link 6 (0.463 kg, URDF inertia in
  both, lying along the arm) is driven into the arm. The right arm is either live (the env's
  servos) or locked.
  * **prescribed** mode sets the probe's pose and velocity before every 0.02 s step: in at
    0.05, 0.2 or 0.5 m/s to 2, 5 or 10 mm, held 25 steps, then out.
  * **free** mode launches the probe at that speed from 1 cm and then leaves it to the
    simulator for 50 steps, with a constant 2 N push. The push speeds it up over that 1 cm,
    so the tool hits at roughly 0.4, 0.4 and 0.6 m/s; the launch speed names the case.
* **forces**: card #84's random-action protocol, 100 seeds × 200 steps with
  `np.random.RandomState(s).uniform(-1, 1, (200, 7))` actions. Card #85's check used
  `action_space.sample()`, a different stream, so its per-seed numbers differ from these. Each
  simulator makes its own resets.
* **replay**: the same random actions from upstream's own reset states (card #84
  `resets.jsonl`, seeds 0–19), so both start alike.
* **touch**: card #84's scripted touch (tool driven by upstream's IK into the arm and held). Its
  actions are recorded upstream and replayed open-loop in the port from the same reset states.

Every run reads the force on the human after each physics substep, and again in the state
after the control step (the env's `total_force_on_human`). It also reads where the force comes
from, the contacts per pair, and the force holding the tool.

## 3. Results

**The contact law is close.** Tool on the locked arm, free mode (`port/probe_summary_default.txt`):

| Launch speed | Impact peak, port / upstream | Impulse over 0.2 s | At rest under 2 N: force, depth past first touch |
| --- | --- | --- | --- |
| 0.05 m/s | 10.86 / 6.74 N | 0.4206 / 0.4150 N s | 2.016 / 2.000 N; 0.7 / 0.0 mm |
| 0.2 m/s | 10.53 / 9.36 N | 0.4627 / 0.4640 N s | 2.007 / 1.999 N; 0.8 / 0.2 mm |
| 0.5 m/s | 12.50 / 11.66 N | 0.5507 / 0.5516 N s | 1.971 / 2.000 N; 0.5 / 0.1 mm |

* Link 6 on the locked arm hits harder in the port: impact peaks 10.31–13.24 N against
  5.49–7.75 N (1.7–2.1 times), with impulses within 7.1 %.
* The tool's deepest point at impact: 9.0 / 0.0 mm, 6.0 / 6.0 mm and 2.7 / 2.7 mm at the three
  speeds. MuJoCo sees a contact only once the bodies overlap. In the 0.05 m/s case Bullet
  stopped the tool at the surface before it overlapped; at the other two speeds both went in
  equally far. The port then pushes the overlap out faster: under 2 mm within 0.12 s of the
  impact (the step with the deepest point) at every speed, where upstream still has 1.9 mm
  0.28 s after the 0.2 m/s impact
  (`port/probe_default.csv.gz`, `upstream/up_probe.csv.gz`, column `com_past_touch_m`).
* In prescribed mode a held penetration gives 3.3 times upstream's force (tool, locked arm: at
  5 mm, 0.98 against 0.30 N). Bullet's reported force there is its position correction, not a
  spring, so this mode compares the solvers' responses to an imposed state, not a physical
  stiffness.

**Stiffer or less damped contacts are worse** (`port/probe_summary_<variant>.txt`). Variants of
the tool's free-mode impact peak (port / upstream 6.74–11.66 N):

| Variant | Impact peak | Outcome |
| --- | --- | --- |
| `solref` 0.02 s (`refsafe` off) | 21.4–24.1 N | the tool is thrown 9–25 cm back instead of resting |
| `solref` 0.03 s | 13.9–16.2 N | |
| damping ratio 0.7 | 11.8–13.1 N | |

In the random-action runs, 0.02 s made the reset transient 123.3 N (default 31.2 N), and the
contact steps fell from 376 to 73, because contacts bounced off.

**At env level the port's forces are about half of upstream's.** Random actions, 100 seeds × 200
steps (`contact/forces_comparison.txt`):

| | Upstream | Port, chosen | Port, before (`stock`) |
| --- | --- | --- | --- |
| Peak force on the person at step ends: max over seeds; 90th percentile of the per-seed peak | 19.27; 8.17 N | 8.55; 3.37 N | 9.93; 3.66 N |
| Peak in any substep of steps 2–200: max; 90th percentile | 19.27; 13.81 N | 13.29; 7.39 N | 11.98; 7.36 N |
| First substep of step 1 (the reset state), max | 73.41 N | 31.16 N | 35.75 N |
| Seeds with contact; contact steps | 26; 973 | 27; 376 | 26; 584 |
| Peak tool force (all tool contacts) | 21.27 N | 25.49 N | 11.02 N |
| Force holding the tool: upstream's 500 N constraint, port's weld | 21.24 N | 18.67 N | 19.39 N |

The sources are the same in both: Jaco link 1 at the mount, then link 2, then the tool. Each
simulator makes its own reset states here, so the two columns do not start alike. With the
same start and the same actions (replay, `port/replay_summary_default.txt`), upstream touches
the person on 6 of 20 seeds and the port on 3. On those 3 the port's substep peak is 0.58 of
upstream's (median; only 3 seeds, so a weak number). In the touch replay (10 seeds) the port's
per-seed peak is 0.81 of upstream's (median), and while the tool is held against the arm the
port pushes with 0–1.84 N where upstream pushes with 1.81–5.05 N
(`port/touch_summary_default.txt`). Both replays are open-loop: the joint angles part by up
to 2.4 rad in the touch, so later steps compare different motions.

## 4. Candidate causes, each tested

| Candidate | Test | Result |
| --- | --- | --- |
| Rigid weld vs upstream's 500 N tool constraint | force holding the tool in every substep | upstream at most 21.24 N (random actions) and 14.57 N (touch); port 18.67 N. The 500 N limit never acts, so it is not a cause. |
| Contact points per pair | count per substep; variant `nomulticcd` (one contact per convex pair) | upstream at most 3 per link pair and 4 on the person; port 2 and 5. `nomulticcd` left the replay ratio at 0.58 and moved the touch ratio from 0.81 to 0.73. Not a cause. |
| Force read timing | port: last substep vs the state after the step; upstream reads the last substep (equal on all 20,000 steps) | port 10.73 against 8.55 N at the peak. This explains at most a fifth of the gap, not half. The env keeps its read (card #85's choice). |
| `solref` / `solimp` | probe and env variants above; `solimp` 0.99 (variant `imp0.99`) | impulses and resting load already agree. `imp0.99`: replay 0.56, touch 0.80, random-action peak 9.15 N. Not a cause. |
| Friction (1.0 vs 0.25) | `stock` vs chosen | random-action peak 9.93 → 8.55 N, contact steps 584 → 376, replay 0.54 → 0.58, touch 0.65 → 0.81. Changes how long contacts last, not the gap. Chosen for parity anyway. |
| Hard joint limits on the person (upstream's `enforce_joint_limits`; card #85 run 4) | probe, forces, replay and touch with card #85 run 4's clamp (commits `3df79af`, `a2b4ad9`, unmerged) cherry-picked (`port/check-card85-clamp/`) | probe unchanged. Random actions: 6 of 100 seeds change, all with scaled limits; step-end peak 15.14 N (8.55 without), 90th percentile unchanged at 3.37 N, contact steps 402 (376). Replay and touch unchanged. Raises the largest peaks on a few seeds, not the distribution. |
| **Servo emulation** (difference 2 of the migration doc) | probe with the live arm; diagnostic variants with the robot's (`rkv20`), the person's (`hkv20`) or both servos' `kv` and `kp` × 20 (same velocity target) | live arm under the tool's 2 N push: the touched point of the port's arm moves 31–32 mm in 1 s, upstream's at most 0.3 mm. Stiffer servos raise the env forces towards upstream's, more than anything else tried: replay ratio 0.69 / 0.62 / 0.94; touch 1.03 / 1.18 / 1.01; random actions, 90th percentile 2.96 / 4.43 / 4.96 N and contact steps 197 / 705 / 672 (chosen 3.37 N and 376; upstream 8.17 N and 973). **The largest cause found, but not the whole gap** (below). |

How the servo emulation lowers the forces:

* A Bullet position motor is a velocity constraint. When the joint is blocked, for example by
  the person, it pushes up to its force limit for any position error.
* The port's servo is `τ = clip(kp (q* − q) − kv q̇, ±limit)` with `kv = I_j / 0.02 s` and
  `kp = 2.5 s⁻¹ × kv`. A blocked joint pushes with only `kp × error`, which for the light
  joints is far below the limit.
* The person's live arm does the same in reverse. Under the probe's 2 N tool push, the touched
  point of upstream's arm moves at most 0.29 mm (0.0013 rad). The port's moves 31–32 mm
  (0.10–0.11 rad of arm joint angle) in 1 s, and after 0.36–0.44 s the tool starts to slip off
  it, so the mean force over the last 10 steps is 0.75–1.00 N against upstream's 2.00 N
  (`port/probe_default.csv.gz`, columns `limb_point_moved_m`, `arm_q_moved_rad`). Card #85 run 4's
  clamp of the person's joints at their limits (commits `3df79af` and `a2b4ad9`, not merged
  when this was written) leaves these numbers unchanged: the arm does not reach a limit.
* With the same actions the two arms also take different paths (card #85: up to 0.14 rad in
  free space; up to 2.4 rad in the touch replay once in contact), and different paths make
  different contacts.

What the ×20 variants do not settle. The replay ratio rests on 2–3 seeds. With both servos
× 20 (`rkv20+hkv20`) the touch peaks match (ratio 1.01), but the port has force on the person
on only 0–27 of the steps where upstream has 42–83 (`port/touch_summary_rkv20+hkv20.txt`). With
random actions the 90th percentile reaches at best 61 % of upstream's (4.96 against 8.17 N,
same variant). So the servos explain
most of what the contact settings cannot, but part of the gap has no tested cause yet: the
remaining servo difference, the different paths, and in the random-action runs the different
reset states. Exact emulation of Bullet's motors is card #102; the person's servos need the same
treatment as the robot's. The ×20 variants are diagnostics, not settings: they were not checked
for chatter or free-space response.

## 5. What the settings cannot match

* **Speculative contact.** Bullet can stop a body at the surface before it touches (it did
  in one of the three tool impacts). MuJoCo acts only once the bodies overlap, so at 0.02 s a
  body moving at v can go up to v × 0.02 s in before the contact acts (9 mm in that impact).
* **A stiffer contact.** One below 2 × dt is not usable at upstream's step (section 3).
* **A calibration test from the 1000 N bound.** With the chosen settings the largest force on
  the person in any substep of the 100 random-action episodes is 31.2 N (upstream 73.4 N; both
  at a reset state), and card #85 saw at most 300.3 N on the 53 touching resets of seeds
  0–999. The bound in `tests/mujoco/test_upstream_physics.py` catches blow-ups, not
  calibration errors; this card's probe and comparisons are the calibration check. They need
  upstream's pybullet build and its output files, and take about a minute per variant (the
  upstream side 11 minutes), so they are a tool (`tools/card81_contact_checks.py`), not tests;
  the tests pin the settings instead (`tests/mujoco/test_contact.py`).

## 6. Reproduce

```
cd <fork checkout at this card's merge>
source ~/venvs/assistive-mj/bin/activate
export ASSISTIVE_UPSTREAM_REFERENCE=<hub>/projects/hri-assistive-sim/experiments/files/2026-12-09-card84-upstream-ref
python tools/card81_contact_checks.py --out runs/<new> --only forces,replay,touch,probe \
    --upstream <upstream output folder> --variant default,stock,imp0.99,nomulticcd,rkv20,hkv20,rkv20+hkv20
```

The upstream side, with the exact commands, is in the hub folder's `README.md`.
