"""Contact settings of the MuJoCo port (card #81).

Chosen against upstream Assistive Gym (``fb799c3`` on Zackory's bullet3, card #84) with card #81's
probes and force comparisons. The evidence is in ``docs/mujoco-contact.md`` and the research hub's
``experiments/2026-12-10-card81-contact-calibration.md``.

* ``SOLREF`` (0.04 s, damping ratio 1). MuJoCo's default 0.02 s is raised to 2 x the 0.02 s step by
  ``refsafe`` anyway, so this changes no number; it writes down the value the port runs with. At this
  step a stiffer contact is worse (card #81 run 3, a free tool with upstream's mass properties pushed
  onto the locked arm): with 0.03 s (``refsafe`` off) it hit with 14-16 N, against upstream's 7-12 N,
  and never settled, bouncing and sliding off the arm; with 0.02 s it hit with 21-24 N and was thrown
  9-28 cm back, and in 100 random-action episodes the reset transient reached 165 N (41 N with 0.04 s,
  upstream 73 N). With 0.04 s the tool's impact peaks are 1.07-1.61 x upstream's, the impulses agree
  within 1.4 % and the resting force under a 2 N push within 1.5 %.
* ``SOLIMP``: MuJoCo's default (0.9, 0.95, 0.001, 0.5, 2). dmin and dmax 0.99 bring the resting
  penetration under a 2 N push from 0.5-0.8 mm to 0.0-0.2 mm (upstream 0.0-0.2 mm), but changed no
  env-level force beyond the run-to-run spread; harder contacts at a 0.02 s step are a risk for the
  tasks with many contacts, so the default stays.
* ``FRICTION`` sliding 0.25 (torsional and rolling as MuJoCo's default; ``condim`` 3 uses sliding
  only). Upstream leaves every link at Bullet's default 0.5 and Bullet multiplies the two values of a
  pair, so robot-human, tool-human, robot-tool and wheelchair pairs have 0.25. MuJoCo takes the larger
  of a pair's two values, so 0.25 on every geom gives the same pairs 0.25 (it was 1.0). This is the
  only one of the three that changes the port's behaviour.

The settings go on every colliding geom of a compiled task model except the floor, whose friction each
reset draws (``ScratchItchEnv.reset``). They are not in the generated assets: ``envs/assets/build.py`` writes
geometry, masses and joints only, and these are simulator choices.

What the settings cannot match: Bullet can catch a contact before the bodies touch (speculative
contact) and stop them at the surface; MuJoCo sees a contact once the bodies overlap, so at 0.02 s a
body moving at v can go up to v x 0.02 s into the person before the contact acts (9 mm at about
0.45 m/s in the probe). With card #85's servos the port's env-level forces on the person stayed
below upstream's (per-seed peak's 90th percentile 3.37 against 8.17 N), and these settings did not
explain it. Card #113 found that stiffer person servos are what most raises the port's total time
with force (physics substeps with force 1793 -> 3513, upstream 4766); the count does not show whether
contacts get longer or more frequent. With card #102's coupled servos (``Simulator.set_servos``) the
same 100 random-action episodes have 4632 substeps with force and a 90th percentile of 9.16 N on the
last-substep read (upstream 4766 and 8.17 N); see ``docs/mujoco-migration.md``, difference 1.
"""
from typing import Iterable, List, Optional

import mujoco

SOLREF = (0.04, 1.0)
SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)
FRICTION = (0.25, 0.005, 0.0001)
EXCLUDE = ('floor',)


def contact_geoms(model: mujoco.MjModel, exclude: Iterable[str] = EXCLUDE) -> List[int]:
    """Geoms that can collide (``contype`` or ``conaffinity`` set), without the named ones."""
    skip = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in exclude}
    return [g for g in range(model.ngeom)
            if (model.geom_contype[g] or model.geom_conaffinity[g]) and g not in skip]


def apply(model: mujoco.MjModel, geoms: Optional[Iterable[int]] = None) -> List[int]:
    """Set solref, solimp and friction on ``geoms`` (default: :func:`contact_geoms`). Returns the geoms."""
    geoms = contact_geoms(model) if geoms is None else [int(g) for g in geoms]
    for g in geoms:
        model.geom_solref[g] = SOLREF
        model.geom_solimp[g] = SOLIMP
        model.geom_friction[g] = FRICTION
    return geoms
