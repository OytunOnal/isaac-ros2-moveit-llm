"""The Franka's fingers, driven through panda_hand_controller's gripper action."""
import time

from control_msgs.action import ParallelGripperCommand
from franka_isaac_moveit.futures import wait
from franka_isaac_moveit.panda import FINGER_JOINT
from rclpy.action import ActionClient

GRIP_EFFORT = 20.0      # N; ample for a 0.1 kg cube at friction 1.0, below Franka's 70 N


class Gripper:
    """Sends finger goals and waits for each result in the calling thread."""

    def __init__(self, node):
        self.node = node
        self.action = ActionClient(
            node, ParallelGripperCommand, '/panda_hand_controller/gripper_cmd')

    def move_to(self, position):
        """Move each finger to `position` (m); raise if refused. Return what happened."""
        goal = ParallelGripperCommand.Goal()
        goal.command.name = [FINGER_JOINT]
        goal.command.position = [position]
        goal.command.effort = [GRIP_EFFORT]
        if not self.action.wait_for_server(timeout_sec=10.0):
            raise RuntimeError('panda_hand_controller is not running')
        started = time.monotonic()
        sent = wait(self.node, self.action.send_goal_async(goal))
        if not sent.accepted:
            raise RuntimeError(f'the gripper rejected the goal {position}')
        result = wait(self.node, sent.get_result_async()).result
        return {'fingers_mm': round(result.state.position[0] * 1000, 1),
                'stalled': result.stalled, 'fingers_s': round(time.monotonic() - started, 1)}
