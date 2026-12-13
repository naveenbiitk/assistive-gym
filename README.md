# Assistive Gym on MuJoCo

A MuJoCo port of [Assistive Gym](https://github.com/Healthcare-Robotics/assistive-gym), the
simulation of robots helping people (Erickson et al., ICRA 2020): scratching an itch, bed bathing,
feeding, drinking, dressing and moving a person's arm, with six robots. The tasks stay Assistive
Gym's; the physics engine, the code in `assistive_mujoco/` and the trainer (Stable-Baselines3) are
new. The PyBullet package it started from is kept in [`legacy/`](legacy/README.md).

This is research code. No trained policies are shipped, and it has not been shown that PPO learns
these tasks on this port.

![The six tasks, each with a different robot, as the port renders them after a reset](docs/images/tasks.jpg)

The six tasks, each shown with a different robot, in the state `reset(seed=1)` returns.

![The six robots in the ScratchItch task](docs/images/robots.jpg)

The six robots in ScratchItch. The Baxter, Sawyer, Panda and Stretch are drawn with visual meshes
from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and
[robosuite](https://github.com/ARISE-Initiative/robosuite), simplified; each robot's asset folder
has the source and its licence (`VISUALS_SOURCE.md`, `VISUALS_LICENSE`). Only the pictures use them:
joints, masses and collision shapes are still the original's, and a test requires the same episode
with and without them. The PR2 is drawn by its collision shapes, the Jaco by the original's
meshes. The branch `original-robot-models` keeps the port as it was before these meshes.

![Feeding, Drinking and Dressing for ten seconds under random actions](docs/images/random_actions.gif)

Ten seconds of Feeding, Drinking and Dressing under random actions, in real time. No trained
policy is involved.

All three pictures come from `MUJOCO_GL=egl python tools/render_readme_images.py`. Its camera is
closer than the one `env.render()` uses, which is the original's GUI camera
([docs/mujoco-rendering.md](docs/mujoco-rendering.md)).

## Install

Python 3.10 or newer, Linux.

```bash
git clone https://github.com/naveenbiitk/assistive-gym.git
cd assistive-gym
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[mujoco,train]"
```

On a Jetson (JetPack 6), `pip` takes a torch from PyPI that cannot use the GPU. Training here runs
on the CPU, so that works. For the GPU, install NVIDIA's wheel first, and keep NumPy below 2 for it:

```bash
pip install --index-url https://pypi.jetson-ai-lab.io/jp6/cu126 torch==2.8.0
pip install -e ".[mujoco,train]" "numpy<2"
```

Updating a clone from before the PyBullet package moved to `legacy/`: see
[legacy/README.md](legacy/README.md).

## Use

```python
import gymnasium as gym
import assistive_mujoco  # noqa: F401  (registers the envs)

env = gym.make('assistive_mujoco/ScratchItchJaco-v0')
obs, info = env.reset(seed=0)
for _ in range(200):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

```bash
python -m assistive_mujoco.env_viewer --env assistive_mujoco/ScratchItchJaco-v0   # needs a monitor
MUJOCO_GL=egl python tools/record_mujoco_video.py --out episode.gif               # offscreen, to a GIF
python -m assistive_mujoco.learn --seed 0 --out runs/<name>                       # PPO on ScratchItchJaco
python -m assistive_mujoco.learn --evaluate --model runs/<name>/model.zip
```

`--config <yaml>` trains another env; `configs/ppo_scratchitch_jaco_mujoco.yaml` is the example.

## Environments

The ids are `assistive_mujoco/<Task><Robot>-v0`. "+ Human" means there is also
`assistive_mujoco/<Task><Robot>Human-v0`, in which the person moves their head. In every env an
episode is 200 steps.

| Task | Jaco | PR2 | Baxter | Sawyer | Stretch | Panda | Status beside the original |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ScratchItch | yes | yes | yes | yes | yes | yes | Original physics. Jaco: arm response within 0.0028 rad; its peak forces on the person run higher. Other robots: kinematics compared, dynamics not |
| BedBathing | yes | yes | yes | yes | yes | yes | Ported; differences listed in section 11 of the migration notes |
| Feeding | yes, + Human | yes, + Human | yes, + Human | yes, + Human | yes, + Human | yes, + Human | Ported; reset observations match. Under random actions the Stretch and the Panda keep less food than the original's |
| Drinking | yes, + Human | yes, + Human | yes, + Human | yes, + Human | yes, + Human | yes, + Human | Ported; reset observations match. Under random actions the Stretch loses water faster than the original's |
| Dressing | yes | yes | yes | yes | yes | yes | A rebuild, not a physics port: the gown's left sleeve alone, as a MuJoCo flex. Forces are not comparable |
| ArmManipulation | yes | yes | yes | yes | no | yes | Ported. The original's Stretch env fails at its first step, so it is left out |

`assistive_mujoco/HumanTesting-v0` is a controllable person alone, without a robot. Under random
actions a controllable arm with a tremor can produce very large forces, here and in the original.

Not ported: the `*Mesh` envs (SMPL-X people), the cooperative `*Human` envs of ScratchItch,
BedBathing, ArmManipulation and Dressing, and camera observations. The cooperative envs that do
exist have not been trained (the trainer is single-agent). There is no GPU physics backend.

## Tests

```bash
pip install -e ".[mujoco,train,test]"
python -m pytest -q tests/mujoco            # without the long seed sweeps; see tests/README.md
python tools/env_sweep.py --out runs/sweep  # load, reset and step every env: API, space, seed counts
```

The tests that compare with PyBullet need `pip install -e ".[pybullet]"` and are skipped without it.
GitHub Actions runs `tests/mujoco` on Python 3.10 (with PyBullet, and `legacy/tests` too) and 3.12
(without).

## Layout

| Path | What |
| --- | --- |
| `assistive_mujoco/` | the package, laid out like the original: [docs/mujoco-structure.md](docs/mujoco-structure.md) |
| `tests/mujoco/`, `tools/`, `configs/` | tests, check and report scripts, training configs |
| `docs/` | [what differs and why](docs/mujoco-migration.md), [contact](docs/mujoco-contact.md), [human model](docs/mujoco-human.md), [rendering](docs/mujoco-rendering.md) |
| `legacy/` | the PyBullet package, its tests and examples, and upstream's README |

The port still reads a few files from `legacy/assistive_gym` (the arm-limit model; the URDFs and
meshes its assets are built from), so use it from a checkout or an editable install.

## Credits

Assistive Gym is by Zackory Erickson and colleagues, MIT license ([LICENSE](LICENSE)). The tasks,
robot settings, human model and assets here are theirs or derived from theirs.

Z. Erickson, V. Gangaram, A. Kapusta, C. K. Liu, and C. C. Kemp, "Assistive Gym: A Physics
Simulation Framework for Assistive Robotics", ICRA 2020. <https://arxiv.org/abs/1910.04700>

```
@article{erickson2020assistivegym,
  title={Assistive Gym: A Physics Simulation Framework for Assistive Robotics},
  author={Erickson, Zackory and Gangaram, Vamsee and Kapusta, Ariel and Liu, C. Karen and Kemp, Charles C.},
  journal={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2020}
}
```
