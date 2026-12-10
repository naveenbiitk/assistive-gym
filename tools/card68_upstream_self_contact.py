"""Card #68: upstream fb799c3 ScratchItchSawyer-v1, does the reset pose put the robot into itself, and how
fast does the arm move in the first step? Runs in the upstream environment (Zackory's bullet3), not the port:

    python -I tools/card68_upstream_self_contact.py N_SEEDS UPSTREAM_CHECKOUT

"self contact pts at reset" counts getClosestPoints(robot, robot) below 0 over every link pair, parent-child
pairs included (Bullet does not collide those; their overlap is the same on every seed). "contact pts after 1
step" are the self-contacts Bullet's solver handled (upstream's self-collision rule).
"""
import sys, numpy as np, gym, pybullet as p
sys.path.insert(0, sys.argv[2] if len(sys.argv) > 2 else '.')
import assistive_gym  # noqa
from assistive_gym.envs.scratch_itch_envs import ScratchItchSawyerEnv
env = ScratchItchSawyerEnv()
for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 10):
    env.seed(s); env.reset()
    r = env.robot; cid = env.id
    pts = p.getClosestPoints(r.body, r.body, distance=0.0, physicsClientId=cid)
    # pairs Bullet collides: not parent/child, not filtered by setCollisionFilterPair (upstream Sawyer.init)
    pen = [(pt[3], pt[4], pt[8]) for pt in pts if pt[8] < 0 and pt[3] != pt[4]]
    contacts = p.getContactPoints(r.body, r.body, physicsClientId=cid)
    worst = min([c[8] for c in contacts], default=0.0)
    q0 = np.array([p.getJointState(r.body, j, physicsClientId=cid)[0] for j in r.right_arm_joint_indices])
    env.step(np.zeros(env.action_robot_len))
    qd = np.array([p.getJointState(r.body, j, physicsClientId=cid)[1] for j in r.right_arm_joint_indices])
    q1 = np.array([p.getJointState(r.body, j, physicsClientId=cid)[0] for j in r.right_arm_joint_indices])
    pts2 = p.getContactPoints(r.body, r.body, physicsClientId=cid)
    print('seed %d  self contact pts at reset (closest<0, any link pair) %d, min dist %.4f; contact pts after 1 step %d (min %.4f); |qdot| max %.2f; |dq| max %.3f'
          % (s, len(pen), min([x[2] for x in pen], default=0.0), len(pts2), min([c[8] for c in pts2], default=0.0), np.abs(qd).max(), np.abs(q1 - q0).max()))
    sys.stdout.flush()
