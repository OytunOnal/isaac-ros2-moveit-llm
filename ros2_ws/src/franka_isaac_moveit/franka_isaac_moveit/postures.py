"""Arm postures that put the hand at a pose, from inverse kinematics, and how far they lie."""
import random

from franka_isaac_moveit.panda import ARM_GROUP, FINGER_JOINT, HAND
from moveit.core.robot_state import RobotState

IK_TIMEOUT_S = 0.5      # s per IK solve; IK_ATTEMPTS of them bound a posture search to 8 s
# Inverse kinematics returns the first posture it finds, which can be far from the seed: a posture
# with joint 3 0.065 rad from its limit runs that joint into its limit on the straight move down.
# So it is solved several times and the posture nearest the seed wins, among those clear of every
# joint limit.
IK_ATTEMPTS = 16
SEED_SPREAD_RAD = 0.4   # spread of the seeds around the first one, per joint
SAME_POSTURE_RAD = 0.05  # IK answers closer than this in every joint are the same posture
# A posture further than this in any joint from where IK started (READY, or the current posture
# for a vertical move) is not used: reaching one far from READY swings the arm through the table.
MAX_FROM_SEED_RAD = 1.5
LIMIT_MARGIN = 0.2      # rad a posture keeps from every joint limit, so a line from it has room


class Postures:
    """Finds an Arm's postures; `finger_position` reads where its fingers are now."""

    def __init__(self, moveit, scene, finger_position):
        self.moveit = moveit
        self.scene = scene
        self.finger_position = finger_position

    def reaching(self, goal, seed):
        """
        Return the distinct IK postures for `goal`, clear of limits, nearest `seed` first.

        IK starts from `seed` once and then from seeds spread around it: from the same seed every
        time it finds the same posture or none, and from fully random seeds only postures too far
        from READY to use.
        """
        # The fingers as they are now: a fresh RobotState has them closed, and a line checked from
        # it misses what the open fingers hit.
        fingers = self.finger_position()
        found = []
        for attempt in range(IK_ATTEMPTS):
            state = RobotState(self.moveit.get_robot_model())
            state.joint_positions = {FINGER_JOINT: fingers}
            spread = 0.0 if attempt == 0 else SEED_SPREAD_RAD
            state.set_joint_group_positions(
                ARM_GROUP, [q + random.uniform(-spread, spread) for q in seed])
            state.update()
            if not state.set_from_ik(ARM_GROUP, goal.pose, HAND, IK_TIMEOUT_S):
                continue
            joints = list(state.get_joint_group_positions(ARM_GROUP))
            new = all(max(abs(a - b) for a, b in zip(joints, other)) > SAME_POSTURE_RAD
                      for _, other, _ in found)
            # Not the wrist (joint 7): turning the hand about its own axis swings nothing, and
            # counting it drops every grip of a tilted cube with the fingers turned 90 degrees.
            near_seed = max(abs(a - b) for a, b in zip(joints[:6], seed[:6])) <= MAX_FROM_SEED_RAD
            usable = new and near_seed and self.limit_margin(joints) >= LIMIT_MARGIN
            if usable:
                state.update()
                found.append((max(abs(a - b) for a, b in zip(joints, seed)), joints, state))
        return [state for _, _, state in sorted(found, key=lambda item: item[0])]

    def limit_margin(self, joints):
        """Return how close (rad) the nearest of these joint angles is to its limit."""
        group = self.moveit.get_robot_model().get_joint_model_group(ARM_GROUP)
        bounds = [b[0] for b in group.active_joint_model_bounds]
        return min(min(q - b.min_position, b.max_position - q) for q, b in zip(joints, bounds))

    def swing(self, goal_joints):
        """Return the largest joint change (rad) from where the arm is to `goal_joints`."""
        with self.scene.read_only() as scene:
            now = scene.current_state.get_joint_group_positions(ARM_GROUP)
        return max(abs(a - b) for a, b in zip(now, goal_joints))
