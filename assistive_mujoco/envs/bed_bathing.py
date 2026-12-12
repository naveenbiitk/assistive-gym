"""BedBathing on MuJoCo (card #71): the robot wipes the right arm of a person lying on the bed.

Port of upstream Assistive Gym's ``envs/bed_bathing.py`` (``fb799c3``); the set-up it shares with
ArmManipulation is in ``envs/bed_task.py``. Kept from the reference:

* tool: the wiper in the left arm's gripper; observation (17 + controlled joints), in the robot
  base frame: position and orientation x, y, z, w of the wiper's cloth (3 + 4), arm joint angles
  wrapped to [-pi, pi], the person's right shoulder, elbow and wrist (3 x 3), the force on the
  tool (1);
* wiping points: rings of points about 3 cm apart on the right upper arm and forearm
  (:func:`~.util.capsule_points`; male 81 + 48, female 56 + 35). A contact of the wiper's cloth
  with the person (not with the chest) removes every remaining point within 2.5 cm of the contact
  point on the person: each one counts once;
* reward: the closest distance tool - person, the action's size, 5 per newly wiped point and the
  human preferences; success once 30 % of the points are wiped; episode end after 200 steps.

The wiped points are sites on the arm's bodies; their colour turns invisible when wiped.
"""
import numpy as np
import mujoco

from ..core.transforms import quat_from_euler, to_frame, wxyz_to_xyzw
from .agents.jaco import Jaco
from .agents.tool import Wiper
from .bed_task import BedTaskEnv
from .human_creation import body_name
from .util import capsule_points

PARTS = ('upperarm', 'forearm')
PART_LINKS = {'upperarm': 'right_shoulder', 'forearm': 'right_elbow'}
# (length, radius) in m of the capsules the points lie on (bed_bathing.py generate_targets)
CAPSULES = {'male': {'upperarm': (0.279, 0.043), 'forearm': (0.257, 0.033)},
            'female': {'upperarm': (0.264, 0.0355), 'forearm': (0.234, 0.027)}}
POINT_SPACING = 0.03          # m
WIPE_RADIUS = 0.025           # m: a point this close to the contact on the person is wiped
EE_START = (-0.6, 0.2, 1.0)   # start position of the end effector, +-5 cm
SITE_PREFIX = 'wipe/'
SITE_RGBA = (0.0, 1.0, 1.0, 1.0)


def wiping_points(gender: str, part: str) -> np.ndarray:
    """The wiping points of one part in the frame of its link."""
    length, radius = CAPSULES[gender][part]
    return capsule_points(np.zeros(3), np.array([0.0, 0.0, -length]), radius, POINT_SPACING)


class BedBathingEnv(BedTaskEnv):
    """The task; ``envs/bed_bathing_envs.py`` has one class per robot."""
    task_name = 'bed_bathing'
    robot_class = Jaco
    tool_class = Wiper

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.tool_force = 0.0
        self.tool_force_on_human = 0.0
        self.new_contact_points = 0
        self.total_target_count = 0
        self.target_site_ids = np.zeros(0, dtype=int)
        self.target_remaining = np.zeros(0, dtype=bool)

    @classmethod
    def observation_length(cls, robot) -> int:
        return 17 + len(robot.obs_joints)

    # ------------------------------------------------------------------ model
    @classmethod
    def add_targets(cls, spec: mujoco.MjSpec, gender: str):
        for part in PARTS:
            body = spec.body(body_name(PART_LINKS[part]))
            for i, point in enumerate(wiping_points(gender, part)):
                body.add_site(name='%s%s_%d' % (SITE_PREFIX, part, i), pos=list(point), size=[0.01, 0, 0],
                              rgba=list(SITE_RGBA), group=1)

    def _resolve_ids(self):
        super()._resolve_ids()
        m = self.sim.model
        self.bind_links(('right_shoulder', 'right_elbow', 'right_wrist'))
        # upper arm first, then forearm (upstream's order)
        ids, parts = [], []
        for part in PARTS:
            n = len(wiping_points(self.gender, part))
            ids += [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, '%s%s_%d' % (SITE_PREFIX, part, i)) for i in range(n)]
            parts += [part] * n
        self.target_site_ids = np.array(ids, dtype=int)
        self.target_parts = np.array(parts)
        self.cloth_geoms = self.tool_target_geoms

    # ------------------------------------------------------------------ reset
    def start_goals(self):
        target_pos = np.array(EE_START) + self.np_random.uniform(-0.05, 0.05, size=3)
        target_quat = quat_from_euler(self.robot.toc_ee_orient_rpy[self.task])
        goals = [(target_pos, target_quat)] + [(self.link_position(link), None)
                                               for link in ('right_shoulder', 'right_elbow', 'right_wrist')]
        return target_pos, target_quat, goals

    def reset_targets(self):
        self.total_target_count = len(self.target_site_ids)
        self.target_remaining = np.ones(self.total_target_count, dtype=bool)
        self.sim.model.site_rgba[self.target_site_ids] = SITE_RGBA

    def target_positions(self) -> np.ndarray:
        """World positions of all wiping points (wiped or not), upper arm then forearm."""
        return self.sim.data.site_xpos[self.target_site_ids]

    # ------------------------------------------------------------------ forces and wiping
    def get_total_force(self):
        """Upstream ``get_total_force``: the forces, and the wiping of the points the cloth touches
        now. Returns (force on the tool, tool's force on the person, total force on the person,
        newly wiped points); zeros and no wiping while the first observation is read."""
        if self.contacts_unread:
            return 0.0, 0.0, 0.0, 0
        total = self.robot_force_on_person()
        tool_force = float(sum(f for _, _, _, f in self.sim.contacts(self.tool_geoms)))
        on_person, new_points = 0.0, 0
        wiping = {}                    # (cloth, part of the person) -> (distance, point) of the deepest contact
        for tool_geom, human_geom, point, force, distance in self.sim.contact_points(self.tool_geoms, self.human_geoms):
            total += force
            if tool_geom not in self.cloth_geoms:
                continue
            on_person += force
            if human_geom in self.chest_geoms:     # upstream: the person's base link (linkB < 0) cleans nothing
                continue
            pair = (tool_geom, human_geom)
            if pair not in wiping or distance < wiping[pair][0]:
                wiping[pair] = (distance, point)
        # One point per pair, as PyBullet gives (its narrowphase finds the deepest one). MuJoCo gives two
        # for the cloth lying along a capsule; counting both wiped 67 points where upstream wiped 55
        # over card #71's 32 scripted placements (tools/check_card71_parity.py wiping; one per pair: 55).
        for _, point in wiping.values():
            near = self.target_remaining & (np.linalg.norm(self.target_positions() - point, axis=1) < WIPE_RADIUS)
            if near.any():
                new_points += int(near.sum())
                self.task_success += int(near.sum())
                self.target_remaining[near] = False
                self.sim.model.site_rgba[self.target_site_ids[near], 3] = 0.0
        return tool_force, on_person, total, new_points

    # ------------------------------------------------------------------ observation and step
    def _get_obs(self):
        d = self.sim.data
        base_pos, base_quat = self.robot_base_frame()
        tool_pos, tool_quat = to_frame(base_pos, base_quat, *self.sim.site_pose(self.tool_tip_site))
        angles = (d.qpos[self.robot_obs_qadr] + np.pi) % (2 * np.pi) - np.pi
        arm = [to_frame(base_pos, base_quat, self.link_position(link))[0]
               for link in ('right_shoulder', 'right_elbow', 'right_wrist')]
        self.tool_force, self.tool_force_on_human, self.total_force_on_human, self.new_contact_points = \
            self.get_total_force()
        return np.concatenate([tool_pos, wxyz_to_xyzw(tool_quat), angles] + arm + [[self.tool_force]]).astype(np.float32)

    def reward_terms(self, action) -> dict:
        distance = self.sim.min_distance(self.tool_geoms, self.human_geoms, 5.0)
        end_effector_velocity = float(np.linalg.norm(self.sim.site_linear_velocity(self.ee_site)))
        preferences = self.human_preferences(end_effector_velocity=end_effector_velocity,
                                             total_force_on_human=self.total_force_on_human,
                                             tool_force_at_target=self.tool_force_on_human)
        return {'distance': self.config('distance_weight') * -distance,
                'action': self.config('action_weight') * -float(np.linalg.norm(action)),
                'wiping': self.config('wiping_reward_weight') * self.new_contact_points,
                'preferences': float(preferences)}

    def step(self, action):
        action = np.asarray(action)
        self.take_step(action)
        obs = self._get_obs()
        terms = self.reward_terms(action)
        reward = float(sum(terms.values()))
        success = self.task_success >= self.total_target_count * self.config('task_success_threshold')
        info = self.step_info(success, terms)
        info.update(wiped_points=int(self.task_success), total_points=int(self.total_target_count))
        truncated = self.iteration >= self.EPISODE_STEPS
        self.render_human()
        return obs, reward, False, truncated, info
