# Contact forces on the human: MuJoCo port vs upstream Assistive Gym (card #81)

The reference is upstream Assistive Gym `fb799c3` on pybullet built from Zackory's bullet3
`0e932fd` (card #84; owner decision of 2026-12-09 in the hub's `DECISIONS.md`), not the fork's
PyBullet. Everything below is ScratchItchJaco on the jetson (CPU), MuJoCo 3.17.0.

Files are in the research hub under
`projects/hri-assistive-sim/experiments/files/2026-12-10-card81-contact/` (called `contact/`
here): `upstream/` holds upstream's outputs, `port/` the port's, and `README.md` the commands
and commits. The record is `experiments/2026-12-10-card81-contact-calibration.md`.

Run 3 (after the first Codex review) aligned the probe with upstream's and reran everything with
card #85 run 4's joint clamp merged. Its files are in `port-r3/` and `upstream-r3/`, and the
numbers below are run 3's unless a line says otherwise. Run 2's files stay in `port/` and
`upstream/`.

Run 4 (after the second Codex review) ran no new simulation. It recounts contacts with one rule
in both simulators: runs 2–3 had counted a different moment in each (section 2, "Counting
contacts"). It also rewords what the evidence supports. The recounts are in
`forces_comparison_r4*.txt` and `port-r4/`. All port numbers are from fork `e0a6199`
(forces) and `0ed3eb5` (replay). That is fork `main` `56f43c5` with card #85 run 4's joint
clamp, which clamps every impairment. Card #85's later tremor-only clamp is not in them.

Card #113 (after the third Codex review of card #81) ran no simulation either. It narrows four
claims to what the archived files show: 808 against 1019 steps with force is a ratio of totals,
not mostly the same steps; substeps with force measure total time with force, not how long one
contact lasts; the tool contributes force on 112 and 111 steps (it is not counted as the main
source); and the probe agrees with upstream on some metrics, not all. Its two scripts and
outputs are `contact/step_overlap_card113.*` and `contact/probe_metrics_card113.*`.

## 1. Settings chosen

`assistive_mujoco/core/contact.py`, applied by `ScratchItchEnv.build_model` to every colliding
geom except the floor (robot, tool, human, wheelchair; 87 geoms). The floor's friction is drawn
at every reset. These are simulator choices, not asset data, so `envs/assets/build.py` does not
write them.

| Setting | Value | Before card #81 | Why |
| --- | --- | --- | --- |
| `solref` | (0.04 s, 1) | (0.02, 1), which `refsafe` raises to 0.04 at the 0.02 s step | The stiffest value at dt 0.02 whose free tool settles on the arm. Its impulses match upstream's within 1.4 % (tool) and 7.1 % (link 6), and the tool rests at upstream's force. 0.03 s raises the impact peaks to 1.4–2.2 times upstream's and the tool never settles; 0.02 s gives 2.1–3.5 times and throws the tool 9–28 cm back (section 3). Same physics as before; the value is now written down and tested. |
| `solimp` | (0.9, 0.95, 0.001, 0.5, 2), MuJoCo's default | same | 0.99 matches upstream's resting penetration better (0.0–0.2 mm against 0.5–0.8 mm under a 2 N push), but it changed no env-level number beyond the run-to-run spread, and harder contacts at dt 0.02 are a risk for the tasks with many contacts (bed, dressing). |
| sliding friction | 0.25 (torsional 0.005, rolling 0.0001, `condim` 3) | 1.0 | Upstream's links all have Bullet's default 0.5, and Bullet multiplies a pair's two values, so its robot–human, tool–human, robot–tool and wheelchair pairs have 0.25 (card #84 `bodies.csv`; `btManifoldResult::calculateCombinedFriction`). MuJoCo takes the larger of a pair's two values, so 0.25 on every geom gives the same pairs 0.25. |

Only the friction changes the port's behaviour: the env with `solref` and `solimp` put back to
MuJoCo's defaults and friction 1.0 (variant `stock`) reproduces the pre-card env cell for cell
over 100 random-action episodes (run 2, before card #85's clamp: `port/forces_stock.csv` against
`port/before-card81/`).

## 2. How it was measured

`tools/contact_checks.py` (port) and the hub's `contact/upstream_contact.py` (upstream,
unmodified; `pybullet.stepSimulation` is wrapped pass-through to read every substep). The
wrapped upstream run reproduces card #84's `forces.csv` and `touch.csv` exactly.

* **probe**: prescribed motion on the upper arm of upstream's seed-0 person, at its itch
  target, the same geometry in both (target and surface normal agree to 1e-8 m). A free copy of
  the tool (tip first along the normal) or of Jaco link 6 (0.463 kg, URDF inertia in both, lying
  along the arm) is driven into the arm.
  * The probe tool has upstream's mass properties: 0.3 kg, centre of mass 2.5 cm from the
    handle centre, Bullet's inertia from the shapes. The env's own tool puts the shaft's mass at
    the shaft's centre, so its centre of mass is 4.2 cm from the handle centre.
  * The right arm is either live (the env's servos) or locked. The probe steps the simulator
    directly in both, so neither clamps the person's joints.
  * **prescribed** mode sets the probe's pose and velocity before every 0.02 s step: in at
    0.05, 0.2 or 0.5 m/s to 2, 5 or 10 mm, held 25 steps, then out.
  * **free** mode launches the probe at that speed from 1 cm and then leaves it to the
    simulator for 50 steps, with a constant 2 N push. The push speeds it up over that 1 cm,
    so the tool hits at roughly 0.4, 0.4 and 0.6 m/s; the launch speed names the case.
  * **Load point.** Both push at the point upstream does, the probe's base inertial frame: the
    tool's handle centre and link 6's centre of mass. The port adds the matching torque about
    the centre of mass.
  * **Sampling.** Both read the contacts of the step just taken and the positions after it.
  * Run 2 pushed the port's tool at its own centre of mass and read positions before the step
    (review finding 1). On the locked arm that changed no impact peak, impulse or resting
    force. It mattered once the tool tilts (live arm, `solref` 0.03 s).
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

**Counting contacts (run 4).** Contact counts come from the force each physics substep
applied. Both simulators record it at the same moment, after the substep's solve, and both
save it to 4 decimals, so "> 0" means at least 0.00005 N in both.

There are three counts:
* steps with force in any of the 5 substeps;
* steps with force in the last substep;
* substeps with force: the total simulated time with force over the run (each substep is
  0.02 s). It grows with the number of contacts as well as with their length, so on its own it
  does not say how long one contact lasts (card #113).

Each count is also given above 0.1 N.

The env's own read is not used for counting. In the port it is `mj_forward` after the step,
at the new positions; upstream it is the last substep. Runs 2–3 counted that read ("contact
steps 402 against 973"), so the two numbers were different measures (review round 2,
finding 1). The fork tool's summaries count the same way since run 4 (`matched_counts`).

## 3. Results

**The contact law agrees on some metrics, not all.** Tool on the locked arm, free mode
(`port-r3/probe_summary_default.txt`; per metric in `contact/probe_metrics_card113.txt`):
impulses are within 1.4 % of upstream's and the resting force within 1.5 %, but the impact
peaks are 1.07–1.61 times upstream's. In prescribed mode the held force is 3.3 times
upstream's (below).

| Launch speed | Impact peak, port / upstream | Impulse over 0.2 s | At rest under 2 N: force, depth past first touch |
| --- | --- | --- | --- |
| 0.05 m/s | 10.86 / 6.74 N | 0.4206 / 0.4150 N s | 2.016 / 2.000 N; 0.7 / 0.0 mm |
| 0.2 m/s | 10.53 / 9.36 N | 0.4627 / 0.4640 N s | 2.007 / 1.999 N; 0.9 / 0.2 mm |
| 0.5 m/s | 12.50 / 11.66 N | 0.5507 / 0.5516 N s | 1.971 / 2.000 N; 0.4 / 0.1 mm |

* Link 6 on the locked arm hits harder in the port: impact peaks 10.31–13.24 N against
  5.49–7.75 N (1.7–2.1 times), with impulses within 7.1 %.
* The tool's deepest point at impact: 9.0 / 0.0 mm, 6.0 / 6.0 mm and 2.7 / 2.7 mm at the three
  speeds. MuJoCo sees a contact only once the bodies overlap. In the 0.05 m/s case Bullet
  stopped the tool at the surface before it overlapped; at the other two speeds both went in
  equally far. The port then pushes the overlap out faster: under 2 mm within 0.12 s of the
  impact (the step with the deepest point) at every speed, where upstream still has 1.9 mm
  0.28 s after the 0.2 m/s impact
  (`port-r3/probe_default.csv.gz`, `upstream/up_probe.csv.gz`, column `com_past_touch_m`: the
  handle centre for the tool).
* In prescribed mode a held penetration gives 3.3 times upstream's force (tool, locked arm: at
  5 mm, 0.98 against 0.30 N). Bullet's reported force there is its position correction, not a
  spring, so this mode compares the solvers' responses to an imposed state, not a physical
  stiffness.

**Stiffer or less damped contacts are worse** (`port-r3/probe_summary_<variant>.txt`). Tool on the
locked arm, free mode, at the three speeds (upstream: impact peak 6.74 / 9.36 / 11.66 N, then at
rest at 2.00 N within 0.2 mm of first touch):

| Variant | Impact peak | Ratio to upstream | After the impact |
| --- | --- | --- | --- |
| chosen, `solref` 0.04 s | 10.86 / 10.53 / 12.50 N | 1.07–1.61 | at rest, 1.97–2.02 N, 0.4–0.9 mm past first touch |
| `solref` 0.03 s (`refsafe` off) | 14.60 / 13.90 / 16.24 N | 1.39–2.17 | not thrown back, but it never settles: from about 0.6 s it bounces on the arm (spikes up to 20.3 N) and slides 3–5 cm along it |
| `solref` 0.02 s (`refsafe` off) | 23.27 / 21.43 / 24.06 N | 2.06–3.45 | thrown 20.5 / 9.1 / 28.2 cm back |
| damping ratio 0.7 | 12.71 / 11.76 / 13.05 N | 1.12–1.89 | at rest, 2.00–2.01 N |

With run 2's protocol (the port tool's own mass properties, pushed at its centre of mass) the
0.03 s tool came to rest near the surface. With upstream's mass properties and push point, so
that the push has a torque about the centre of mass, it tips off.

In the random-action runs, 0.02 s made the force in the first physics substep 165.1 N (chosen
41.3 N, upstream 73.4 N). It had force on far fewer substeps: 389, against 1793 (chosen) and
4766 (upstream). The variant also turns `refsafe` off for the whole model. The
model's 17 joint limits (Jaco joints 1–7 and the person's 10 right-arm joints) keep MuJoCo's
default 0.02 s, so they also act at 0.02 s instead of 0.04 s (`port-r4/refsafe_scope.txt`).
Its random-action numbers are therefore those of a combined change, not of the contact setting
alone (review round 2, finding 2).

**At env level the port's forces on the person are lower than upstream's, and it has force on
the person for less of the time.** Random actions, 100 seeds × 200 steps, fork `e0a6199` with card
#85 run 4's joint clamp (`contact/forces_comparison_r4.txt`: run 3's runs, contacts counted
as in section 2):

| | Upstream | Port, chosen | Port, before (`stock`) |
| --- | --- | --- | --- |
| Peak force on the person at step ends: max over seeds; 90th percentile of the per-seed peak | 19.27; 8.17 N | 15.14; 3.37 N | 7.23; 3.66 N |
| Same, read in the last physics substep (the same moment in both) | 19.27; 8.17 N | 11.11; 3.54 N | 11.84; 3.48 N |
| Peak in any substep of steps 2–200: max; 90th percentile | 19.27; 13.81 N | 12.18; 7.39 N | 11.98; 7.36 N |
| First physics substep of step 1 (after the first action), max | 73.41 N | 41.26 N | 40.48 N |
| Steps with force on the person: in any substep; in the last substep | 1019; 971 | 808; 371 | 844; 540 |
| Physics substeps with force on the person: > 0; > 0.1 N | 4766; 4717 | 1793; 901 | 2623; 1218 |
| Seeds with force in any substep | 27 | 29 | 27 |
| Peak tool force (all tool contacts) | 21.27 N | 25.49 N | 11.02 N |
| Force holding the tool: upstream's 500 N constraint, port's weld | 21.24 N | 18.67 N | 19.39 N |

* **Steps with force.** The port has force on the person in 808 control steps, upstream in
  1019 (any substep): 79 % as many. That is a ratio of totals, not of the same steps. Joined
  by seed and step, only 39 steps have force in both, in 6 seeds; each simulator starts from
  its own reset states (`contact/step_overlap_card113.txt`, card #113).
* **Time with force.** Over the run the port has force on 38 % as many substeps, and 19 % as
  many above 0.1 N. Per step with force, upstream has force in 4.7 of the 5 substeps on
  average, the port in 2.2. These are totals and averages over the run. They do not say how
  long single contacts last, nor whether the port has fewer contacts or shorter ones.
* **Last substep only.** The port has force there on 371 steps against 971 (38 %).
* **What runs 2–3 said.** They reported "contact steps 402 against 973" (41 %), but that
  compared the port's after-step read with upstream's last substep.

Without the clamp (run 2, `contact/forces_comparison_r4_on_run2.txt`) the chosen port's step-end
peak was 8.55 N, with the same 90th percentile. It had force in any substep on 810 steps and
on 1671 substeps, and 31.16 N in the first physics substep. The clamp raises the peaks of a
few seeds with scaled joint limits (section 4). Steps with force in any substep stay the same
(810 → 808); substeps with force rise 7 % (1671 → 1793).

The same sources contribute force on the most steps in both: Jaco link 1 at the mount, then
link 2, then the tool. Each
simulator makes its own reset states here, so the two columns do not start alike. With the
same start and the same actions (replay, `port-r3/replay_summary_default.txt`), upstream touches
the person on 6 of 20 seeds and the port on 3. On those 3 the port's substep peak is 0.58 of
upstream's (median; only 3 seeds, so a weak number). Counted as above, the port has force in
179 steps and 415 substeps against upstream's 269 and 1275 (`port-r4/replay_summary_default.txt`).
In the touch replay (10 seeds) the port's
per-seed peak is 0.81 of upstream's (median), and while the tool is held against the arm the
port pushes with 0–1.84 N where upstream pushes with 1.81–5.05 N
(`port-r3/touch_summary_default.txt`). Both replays are open-loop: the joint angles part by up
to 2.4 rad in the touch, so later steps compare different motions.

## 4. Candidate causes

Each row says how far its candidate was tested. Two parts were not tested as causes: the tool
attachment's compliance (its drift was measured; its effect is open) and upstream's third
contact per pair (card #113, review finding 3).

| Candidate | Test | Result |
| --- | --- | --- |
| The 500 N limit of upstream's tool constraint | each of the constraint's six rows in every substep (Bullet clamps each row at ±500 N or N m) | Never reached. The largest linear row was 19.60 N and the largest angular row 0.72 N m in 100 random-action episodes (the norm of the linear rows: 21.24 N); 14.18 N and 0.30 N m in the touch (`upstream-r3/constraint_check.txt`). Not a cause. |
| Rigid weld vs upstream's solved constraint (its compliance) | the tool's drift from the pose a rigid attachment would hold, in every substep | The attachment is not rigid upstream. The tool tip sits up to 2.91 mm from the rigid pose (pivot up to 2.80 mm, frame up to 0.092 rad). On the 111 control steps where the tool pushes on the person (counted in the step's substep with the largest force), the largest drift anywhere in each step has a median of 0.21 mm and a maximum of 1.07 mm. The drift was not matched to the substep of the contact, so 1.07 mm is a maximum over those steps, not the drift during contact. In the touch's press and hold the drift reaches 2.18 mm. That is the scale of the contact penetrations here (0.4–9 mm), so it could change the tool's forces. The tool contributes force on a similar number of steps in both: it has force in the step's largest-force substep on 112 port and 111 upstream steps (it is the largest source there on 108 and 109). Jaco links 1 and 2 contribute on the most steps in both (`forces_comparison_r4.txt`, `step_overlap_card113.txt`). These counts say where the force comes from, not what a compliant attachment would change, so they do not rule the attachment out as a cause of any gap. **Not tested, so its effect is open.** Bullet's multibody fixed constraint ignores `erp` (`btMultiBodyConstraint::setErp` is empty), so upstream's attachment cannot be stiffened on its own, and the port's tool is a child body. |
| Contact points per pair | count per substep, by geom type (`port-r3/pairs_*.txt`); variant `nomulticcd` (MuJoCo 3.17's multi-contact CCD off) | Upstream makes at most 3 contacts per link pair and 4 on the person; the port 2 and 5. The port's pairs with 2 are mesh–capsule (Jaco finger links on the upper arm), cylinder–capsule (the tool's shaft) and box–capsule (its handle). `nomulticcd` makes the mesh and cylinder pairs single-contact, but box–capsule has its own collider and still gives 2. It is not "one contact per pair". With it: steps with force in any substep 808 → 805, substeps with force 1793 → 1779 (the after-step read runs 2–3 counted: 402 → 390), step-end 90th percentile 3.37 → 3.37 N, peak 15.14 → 8.55 N (one seed's path), replay 0.58 → 0.58, touch 0.81 → 0.73. Removing most of the port's second contacts changes little. Whether upstream's third contact per pair raises its forces is not tested: MuJoCo has no setting that adds contacts. |
| Force read timing | port: last substep vs the state after the step; upstream reads the last substep (equal on all 20,000 steps) | port's last-substep read: 90th percentile 3.54 N against 3.37 N at step ends (upstream 8.17 N), max 11.11 against 15.14 N. A few percent of the gap. The env keeps its read (card #85's choice). |
| `solref` / `solimp` | probe and env variants above; `solimp` 0.99 (variant `imp0.99`) | Impulses and resting load already agree. `imp0.99`: replay 0.56, touch 0.80, random-action peak 15.05 N, 90th percentile 3.31 N. `tc0.02` raises the step-end 90th percentile to 5.45 N. But the first physics substep's force becomes 165.1 N, and the time with force drops: 389 substeps with force against 1793. It also turns `refsafe` off for the whole model, so the 17 joint limits stiffen with the contacts. That makes it a combined change, not the contact setting alone (section 3, `port-r4/refsafe_scope.txt`). Not a usable fix. |
| Friction (1.0 vs 0.25) | `stock` vs chosen | **Friction changes the total time with force.** With 1.0 the port has force on 2623 substeps against 1793 at 0.25 (upstream 4766). In the last substep: 540 against 371 steps (971). In any substep: 844 against 808 steps (1019). **It does not move the force percentiles toward upstream's.** Step-end 90th percentile 3.66 → 3.37 N; last substep 3.48 → 3.54 N (upstream 8.17 N); replay 0.54 → 0.58; touch 0.71 → 0.81; peak 7.23 → 15.14 N (one seed). So friction is one of the things that lower the port's time with force at these settings. 0.25 stays because it is upstream's pair value. Why the port has force for less of the time than upstream at equal friction is not settled. |
| Hard joint limits on the person (upstream's `enforce_joint_limits`; card #85 run 4, merged in fork `main` `56f43c5`) | run 2 at `2e7f18d` (no clamp) vs run 3 at fork `e0a6199` (with it), chosen settings | Probe: no change (the probe does not clamp, like upstream's; run 2's check with the clamp added left it unchanged). Random actions: step-end peak 8.55 → 15.14 N (seed 20), 90th percentile 3.37 → 3.37 N. Steps with force in any substep 810 → 808; substeps with force 1671 → 1793 (after-step read 376 → 402). First physics substep 31.16 → 41.26 N. Replay median 0.58 and touch 0.81 unchanged. Raises the largest peaks on a few seeds with limited arms, not the distribution. |
| **Servo emulation** (difference 2 of the migration doc) | probe with the live arm; diagnostic variants with the robot's (`rkv20`), the person's (`hkv20`) or both servos' `kv` and `kp` × 20 (same velocity target) | Live arm under the tool's 2 N push: the touched point of the port's arm moves 28–30 mm in 1 s, upstream's at most 0.29 mm. Stiffer servos, `rkv20` / `hkv20` / `rkv20+hkv20` (chosen; upstream): substeps with force on the person 1127 / 3513 / 3536 (1793; 4766), above 0.1 N 695 / 3507 / 3534 (901; 4717); steps with force in the last substep 218 / 692 / 699 (371; 971), in any substep 577 / 873 / 917 (808; 1019); last-substep 90th percentile 3.38 / 4.12 / 7.68 N (3.54; 8.17 N); step-end 90th percentile 2.96 / 5.67 / 6.24 N (3.37; 8.17 N); replay 0.96 / 0.62 / 0.98 (2–3 seeds); touch 1.03 / 1.29 / 1.39. **What each metric supports:** see below the table. |

**What the servo variants support, metric by metric:**
* **Total time with force** (substeps with force; also steps with force in the last
  substep). Stiffer person servos move it most of the way: substeps with force go from 1793
  to 3513, 38 % to 74 % of upstream's 4766 (19 % to 74 % above 0.1 N). The robot's alone
  lower it (1127, 24 %). Both together are about the same as the person's alone (3536). These
  are totals over the run: they do not say whether the servos make contacts longer or more
  frequent.
* **Last-substep 90th percentile.** The person's servos alone move it only from 3.54 to
  4.12 N. Both servo sets together reach 7.68 N, against 8.17 N upstream.
* **Step-end 90th percentile.** `tc0.02` (a combined change, above) moves it about as far
  (5.45 N) as the person's servos (5.67 N).
* **Peaks.** Both servos × 20 overshoot upstream in the touch (1.39) and in the random-action
  peak (34.61 against 19.27 N).

No variant reproduces upstream's distribution.

How the servo emulation lowers the forces:

* A Bullet position motor is a velocity constraint. When the joint is blocked, for example by
  the person, it pushes up to its force limit for any position error.
* The port's servo is `τ = clip(kp (q* − q) − kv q̇, ±limit)` with `kv = I_j / 0.02 s` and
  `kp = 2.5 s⁻¹ × kv`. A blocked joint pushes with only `kp × error`, which for the light
  joints is far below the limit.
* The person's live arm does the same in reverse. Under the probe's 2 N tool push, the touched
  point of upstream's arm moves at most 0.29 mm (0.0013 rad). The port's moves 28–30 mm
  (0.089–0.096 rad of arm joint angle) in 1 s (`port-r3/probe_summary_default.txt`, "arm moved").
  After 0.34–0.40 s the tool is more than 1 cm past first touch: it is sliding off the arm. The
  mean force over the last 10 steps is then 1.12, 1.18 and 3.38 N, from intermittent contact,
  against upstream's steady 2.00 N (`port-r3/probe_default.csv.gz`, columns `limb_point_moved_m`,
  `arm_q_moved_rad`, `com_past_touch_m`). Run 2's 31–32 mm came from the unaligned probe.
  Card #85 run 4's joint clamp does not act in the probe (upstream's probe does not clamp
  either), and run 2 checked that it would leave these numbers unchanged.
* With the same actions the two arms also take different paths (card #85: up to 0.14 rad in
  free space; up to 2.4 rad in the touch replay once in contact), and different paths make
  different contacts.

What the ×20 variants do not settle:
* The replay ratio rests on 2–3 seeds.
* With both servos × 20 (`rkv20+hkv20`) the touch peaks overshoot (ratio 1.39). Yet the port
  has force in any substep on only 0–30 steps per seed, where upstream has 42–83: 86 against
  507 steps over the 10 seeds, totals per simulator (`port-r4/touch_summary_rkv20+hkv20.txt`;
  run 3's 0–27 counted the env reads). With the chosen settings it is 356 against 507.
* With random actions the step-end 90th percentile reaches at best 76 % of upstream's (6.24
  against 8.17 N, same variant).

So the person's servos are the largest cause found of the port's lower total time with force.
Alone they
raise the step-end 90th percentile (3.37 → 5.67 N) but barely the last-substep one (3.54 →
4.12 N), which comes close to upstream's only with both servo sets (7.68 against 8.17 N). The
friction also changes the time with force (above). Part of the gap has no tested cause yet: the remaining servo difference, the
different paths, in the random-action runs the different reset states, and the tool
attachment's compliance (above). Exact emulation of Bullet's motors is card #102; the person's
servos need the same treatment as the robot's. The ×20 variants are diagnostics, not settings:
they were not checked for chatter or free-space response.

**Card #102 (coupled servos, `docs/mujoco-migration.md` difference 2).** Since card #102 the env
emulates Bullet's motors as bounded velocity rows of MuJoCo's solver, for the robot and the
person. Card #102 reran this card's probe, forces, replay and touch with the default contact
settings, for both servo rules on the same code (fork `d092df2`; hub
`experiments/files/2026-12-10-card102-coupled-servos/card81-coupled/` and
`card81-independent/`). The contact settings are unchanged. Results:

* The live arm under the tool probe now moves 0.02–0.41 mm (upstream 0.05–0.29 mm; card
  #85's servos 28–30 mm).
* Substeps with force on the person: 4632, against upstream's 4766 (card #85's servos: 1671).
* Last-substep 90th percentile: 9.16 against 8.17 N (3.54 N).
* Step-end peaks are now above upstream's: max 33.10 against 19.27 N, and the touch peaks are
  2.01 × upstream's.

The robot's servos at their limit also make the tool and fingers bounce on the wheelchair and
the person at the 0.02 s step (migration doc difference 2, "Chatter"). In the probe the free
tool rests at about 2 N on the live arm, then leaves it after 0.7, 0.6 and 0.5 s at 0.05, 0.2
and 0.5 m/s (onto the chest at the two faster speeds), which upstream's and the locked arm do not
(`card102/card81-coupled/probe_live_free_timeline.txt`, from `probe_timeline.py`). Both are hub card #120. Sections 3–4 above keep card #81's numbers, which
came from card #85's servos.

## 5. What the settings cannot match

* **Speculative contact.** Bullet can stop a body at the surface before it touches (it did
  in one of the three tool impacts). MuJoCo acts only once the bodies overlap, so at 0.02 s a
  body moving at v can go up to v × 0.02 s in before the contact acts (9 mm in that impact).
* **A stiffer contact.** One below 2 × dt is not usable at upstream's step (section 3).
* **A calibration test from the 1000 N bound.** With the chosen settings the largest force on
  the person in any substep of the 100 random-action episodes is 41.3 N (31.2 N before card #85's
  joint clamp; upstream 73.4 N; all in the first physics substep of step 1, which starts from
  the reset state with the first action applied), and card #85 saw at most 300.3 N on the 53 touching resets of seeds
  0–999. The bound in `tests/mujoco/envs/test_upstream_physics.py` catches blow-ups, not
  calibration errors; this card's probe and comparisons are the calibration check. They need
  upstream's pybullet build and its output files, and take about a minute per variant (the
  upstream side 11 minutes), so they are a tool (`tools/contact_checks.py`), not tests;
  the tests pin the settings instead (`tests/mujoco/core/test_contact.py`).

## 6. Reproduce

```
cd <fork checkout at this card's merge>
source ~/venvs/assistive-mj/bin/activate
export ASSISTIVE_UPSTREAM_REFERENCE=<hub>/projects/hri-assistive-sim/experiments/files/2026-12-09-card84-upstream-ref
C=<hub>/projects/hri-assistive-sim/experiments/files/2026-12-10-card81-contact
python tools/contact_checks.py --out runs/<new> --only forces,replay,touch,probe,pairs \
    --upstream $C/upstream-r3,$C/upstream --variant default,stock,imp0.99,nomulticcd,rkv20,hkv20,rkv20+hkv20
```

`--upstream` takes the hub's folders directly (the tool reads their gzipped CSVs) and uses the
first folder that has each file: run 3's upstream forces and touch, run 2's upstream probe. The
upstream side, with the exact commands, is in the hub folder's `README.md`.

## 7. The joint clamp under contact

On fork `main` `56f43c5` (card #81 run 2 and card #85 run 4 merged) one test failed:
`tests/mujoco/envs/test_upstream_physics.py::test_clamped_arm_under_gravity_sinks_and_never_rises[0.6]`.
* The hand rose 11.5 mm above its start against the test's 10 mm bound; with friction 1.0 it rises 2.9 mm.
* Card #85 fixed the test on `main` (`fd7b02d`): it now switches contacts off and checks the clamp
  alone, and it passes.

Card #81 run 3 looked at the same rise from the other side. The script and its output are in the
hub's `port-r3/clamp-contact-rise/`.
* The arm, with gravity on, falls onto Jaco links 1 and 2 at the mount (14–31 N). It springs up
  while the clamp holds a joint at its limit.
* With the clamp off and contacts on there is no rise, at either friction. With contacts off
  there is none either (card #85's finding).

So the rise needs both: a contact pushing a clamped joint. The lower friction makes it larger.
Upstream's `enforce_joint_limits` resets the joint the same way, with zero velocity. The friction
stays at upstream's 0.25.

### Card #109: upstream's arm rises too

Card #109 ran the same setup in upstream `fb799c3` (male, `limits` 0.6, the arm with gravity,
zero robot action, 50 steps; the hand's highest point over the 250 substeps). Record: hub
`experiments/2026-12-11-card109-clamp-contact.md`; probes, five runs of 50 seeds × 3 cases and tables:
`experiments/files/2026-12-11-card109-clamp-contact/`.
* **Upstream's clamp lifts the arm under contact as the port's does.** With
  `enforce_joint_limits()` called after every substep by hand, upstream's hand rises 6–28 mm on
  50 of 50 of its own robot start poses (seed 1: +7.6 mm) and 19–29 mm on 50 of 50 of the
  port's (seed 1: +26.8 mm). Without the clamp it never rises (at most −0.5 mm). Upstream has no
  clamp in the env for a `limits` human (only a tremor or controllable human is in `env.agents`),
  so the clamp is switched on by hand there as it is in the port's test.
* **The 11.5 mm of run 3 was with card #85's per-joint servos.** With card #102's coupled
  servos, the default, the port's seed-1 hand does not rise (−3.6 mm); `servo_rule='independent'`
  gives +11.5 mm again.
* **The port, clamp by hand, from its own 50 start poses:** at most +6.6 mm (5 poses above 1 mm),
  never above upstream's number at the same pose (13–31 mm lower).
* **From upstream's 50 poses:** the port reaches +36.2 mm (median +1.9 mm; upstream's median
  +21.6 mm, maximum +27.7 mm) and is above upstream's number at the same pose on 19 poses, by up
  to 22 mm. At those 19 poses the largest robot contact force on the arm is 53–61 N in the port
  (median 57.5) and 21–38 N in upstream (median 24.2), lasting 3–4 substeps against 6–24, and the
  clamp's single largest energy change is 1.28 J against 0.29 J (upstream's largest over its 50
  poses; the force ratio to upstream at the same pose is a median 2.39 at those 19 poses and 1.31 at the
  other 31). This goes with card #81's contact settings, out of scope here; nothing in card #109
  varied the contact, so the cause is not shown. The port does not match upstream's number pose
  by pose, and its upper tail is higher.
* **The clamp as upstream runs it (a tremor human, zero offsets): neither rises.** Upstream
  −2.8 mm, port −3.6 mm, on all 50 poses each. This is the only human the env clamps.
* **Decision:** the clamp is unchanged. Upstream's has the same effect, and in the env it acts
  only on a tremor human, whose arm reached no limit under random actions (card #85 run 5; not
  rechecked with the coupled servos). A clamp that removed the gain would differ from upstream's.
* **Test:** `tests/mujoco/envs/test_clamp_under_contact.py`, contacts on, from the port's own
  start poses (kept in `reference/upstream_fb799c3/card109/arm_fall.json`): the hand's highest
  point is no more than upstream's at the same pose plus 1 mm, for a `limits` human with and
  without the clamp and for a tremor human. Seeds 1 and 8 in the default run, all 50 under
  `-m slow`. With the limit margin at 0 the same setup rises 536 mm and the test fails. The bound
  is loose where the port rises less, so it catches a clamp that adds clearly more than
  upstream's, not small differences. It would not have caught the rise that opened the card: with
  card #85's per-joint servos (`servo_rule='independent'`) the port peaks at +14.1 mm from its own
  poses, below upstream's 19–29 mm there.
