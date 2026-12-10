"""Contact settings of the MuJoCo port (card #81).

Chosen against upstream Assistive Gym (``fb799c3`` on Zackory's bullet3, card #84) with card #81's
probes and force comparisons (research hub ``experiments/2026-12-10-card81-contact-calibration.md``;
``docs/mujoco-migration.md`` section 4, difference 1):

* ``SOLREF`` (0.04 s, damping ratio 1). MuJoCo's default 0.02 s is raised to 2 x the 0.02 s step by
  ``refsafe`` anyway, so this changes no number; it writes down the value the port runs with. At this
  step a stiffer contact is not usable: with 0.02 or 0.03 s (``refsafe`` off) a free tool dropped on the
  arm bounced off with 40-490 N peaks, against upstream's 7-12 N, and in 100 random-action episodes
  the reset transient reached 143 N. With 0.04 s the port's impact peaks are 1.0-1.5 x upstream's and
  the impulses agree within 2 %.
* ``SOLIMP``: MuJoCo's default (0.9, 0.95, 0.001, 0.5, 2). Raising dmin and dmax to 0.99 changed the
  probe's resting penetration and the env forces by less than the run-to-run spread.
* ``FRICTION`` sliding 0.25 (torsional and rolling as MuJoCo's default; ``condim`` 3 uses sliding
  only). Upstream leaves every link at Bullet's default 0.5 and Bullet multiplies the two values of a
  pair, so robot-human, tool-human, robot-tool and wheelchair pairs have 0.25. MuJoCo takes the larger
  of a pair's two values, so 0.25 on every geom gives the same pairs 0.25 (it was 1.0).

The settings go on every colliding geom of a compiled task model except the floor, whose friction each
reset draws (``ScratchItchEnv.reset``). They are not in the generated assets: ``assets/build.py`` writes
geometry, masses and joints only, and these are simulator choices.

What the settings cannot match: Bullet catches a contact before the bodies touch (speculative contact)
and stops them at the surface; MuJoCo sees a contact once the bodies overlap, so at 0.02 s a body
moving at v can go up to v x 0.02 s into the person before the contact acts (9 mm at 0.45 m/s), and is
pushed back out within about 0.2 s.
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
