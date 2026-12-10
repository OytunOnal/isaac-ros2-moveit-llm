"""Waiting on a ROS future in the calling thread."""
import rclpy


def wait(node, future, timeout_s=30.0):
    """
    Spin `node` until `future` completes.

    Spun here, in the calling thread: an executor spinning in a second thread next to MoveItPy
    segfaults the process when the gripper's result comes in.
    """
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout_s)
    if not future.done():
        raise RuntimeError('no answer from the controller')   # a failed task, not a crash
    return future.result()
