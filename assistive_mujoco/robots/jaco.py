"""Kinova Jaco 2 (j2s7s300), 7 DOF, mounted on the wheelchair.

Task constants are copied from ``assistive_gym/envs/agents/jaco.py`` (the PyBullet
reference). Joint names are the URDF's; PyBullet's joint indices 1..7 are the arm
joints, 8 is the end effector frame, 9/11/13 the finger joints.

Control
-------
The reference sends each joint a PyBullet POSITION_CONTROL motor with position gain
0.1 and maximum force 200 at a 0.02 s timestep. Bullet solves that motor as a
velocity constraint, ``qdot = 0.1 * (target - q) / 0.02 = 5 (target - q)``, i.e. a
first-order servo with a 0.2 s time constant and no steady-state error up to the force
limit. MuJoCo has no such motor; the port uses a position actuator with
``kp / kv = 5`` (the same rate), ``kv`` large compared with the arm's inertia so the
response is first order, the same 200 N m force limit, and gravity compensation on
the arm bodies so the servo has no gravity sag (Bullet's constraint motor has none).
Each arm joint also gets 0.1 kg m^2 of armature (rotor inertia, absent from the URDF):
without it the wrist roll (8e-4 kg m^2) and the force-limited servo oscillate at the
5 ms timestep and the simulation diverges.
"""
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import mujoco

from ..core.scene import attach_asset, freeze_joints


@dataclass
class Jaco:
    name: str = 'jaco'
    asset: str = 'jaco/jaco.xml'
    prefix: str = 'robot/'
    base_body: str = 'root'
    end_effector_body: str = 'j2s7s300_end_effector'   # PyBullet link 8 (tool joint and end effector)
    end_effector_site: str = 'end_effector'
    arm_joints: List[str] = field(default_factory=lambda: ['j2s7s300_joint_%d' % i for i in range(1, 8)])
    finger_joints: List[str] = field(default_factory=lambda: ['j2s7s300_joint_finger_%d' % i for i in range(1, 4)])
    # reference right_gripper_collision_indices = links 7..14: no contacts between these and the tool
    gripper_bodies: List[str] = field(default_factory=lambda: (
        ['j2s7s300_link_7', 'j2s7s300_end_effector'] +
        ['j2s7s300_link_finger_%d' % i for i in range(1, 4)] + ['j2s7s300_link_finger_tip_%d' % i for i in range(1, 4)]))
    wheelchair_mounted: bool = True
    action_multiplier: float = 1.0   # Robot.action_multiplier (reference default)
    gripper_pos: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [1] * 3, 'feeding': [1.33] * 3, 'drinking': [0.63] * 3, 'bed_bathing': [1.1] * 3,
        'dressing': [1.33] * 3, 'arm_manipulation': [1.05] * 3})
    tool_pos_offset: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [0, 0, 0.02], 'feeding': [0.1, -0.0225, 0.03], 'drinking': [0.05, -0.005, 0],
        'bed_bathing': [-0.01, 0, 0.03], 'arm_manipulation': [0.075, 0, 0.14]})
    tool_orient_offset: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [0, -np.pi / 2.0, 0], 'feeding': [-0.1, -np.pi / 2.0, 0], 'drinking': [0, -np.pi / 2.0, np.pi / 2.0],
        'bed_bathing': [0, -np.pi / 2.0, 0], 'arm_manipulation': [np.pi / 2.0, -np.pi / 2.0, 0]})
    toc_base_pos_offset: Dict[str, List[float]] = field(default_factory=lambda: {
        'scratch_itch': [-0.35, -0.3, 0.3], 'feeding': [-0.35, -0.3, 0.3], 'drinking': [-0.35, -0.3, 0.3],
        'bed_bathing': [-0.05, 1.05, 0.6], 'dressing': [0.35, -0.3, 0.3], 'arm_manipulation': [-0.25, 1.15, 0.6]})
    toc_ee_orient_rpy: Dict[str, list] = field(default_factory=lambda: {
        'scratch_itch': [0, np.pi / 2.0, 0], 'feeding': [np.pi / 2.0, 0, np.pi / 2.0], 'drinking': [0, np.pi / 2.0, 0],
        'bed_bathing': [0, np.pi / 2.0, 0], 'dressing': [[0, -np.pi / 2.0, 0]], 'arm_manipulation': [0, np.pi / 2.0, 0]})
    # servo (see module docstring)
    pybullet_position_gain: float = 0.1
    pybullet_timestep: float = 0.02
    # kp = 5 kv = 750: the largest target step (0.25 rad) asks for 187.5 N m, under the 200 N m
    # limit, so free motion never saturates the servo. A saturated substep is integrated
    # explicitly and kicked the elbow to 4 rad/s with kv = 200 (card #67 log).
    servo_kv: float = 150.0
    motor_force_limit: float = 200.0   # Robot.motor_forces in the reference
    # Reflected rotor inertia (kg m^2) on each arm joint. Not in the URDF. Without it the wrist
    # joint has 8e-4 kg m^2 and the force-limited servo oscillates at a 5 ms step (card #67 log).
    joint_armature: float = 0.1

    @property
    def servo_rate(self) -> float:
        return self.pybullet_position_gain / self.pybullet_timestep

    @property
    def servo_kp(self) -> float:
        return self.servo_rate * self.servo_kv

    def n(self, local_name: str) -> str:
        return self.prefix + local_name

    def add_to_scene(self, spec: mujoco.MjSpec, task: str, base_pos, base_quat):
        """Attach the arm at the base pose, freeze the fingers at the task's gripper opening,
        add the servos and gravity compensation."""
        attach_asset(spec, self.asset, self.prefix, base_pos, base_quat)
        freeze_joints(spec, {self.n(j): v for j, v in zip(self.finger_joints, self.gripper_pos[task])},
                      [self.n(j) for j in self.finger_joints])
        root = spec.body(self.n(self.base_body))
        stack = [root]
        while stack:
            b = stack.pop()
            b.gravcomp = 1.0
            stack.extend(b.bodies)
        for jname in self.arm_joints:
            joint = spec.joint(self.n(jname))
            joint.armature = self.joint_armature
            act = spec.add_actuator(name=self.n('servo_' + jname), target=self.n(jname), trntype=mujoco.mjtTrn.mjTRN_JOINT)
            act.set_to_position(kp=self.servo_kp, kv=self.servo_kv)
            act.ctrlrange = list(joint.range)
            act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
            act.forcerange = [-self.motor_force_limit, self.motor_force_limit]
            act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
