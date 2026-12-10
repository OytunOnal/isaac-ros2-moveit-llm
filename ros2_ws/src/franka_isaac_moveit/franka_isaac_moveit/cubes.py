"""
Print what the robot believes is on the table: every cube it knows, where, and how it knows.

Asks cube_finder to look (/look_request) and prints the answer: cubes seen now, cubes remembered
(out of sight, or covered), and unknown ones it knows lie under a cube it sees. It does not move
the arm: a cube the arm hides now shows as remembered, at its last pose.

Reads /cube_poses and /cube_poses_remembered, keeps the first message on each and ignores later
ones.

    ros2 run franka_isaac_moveit cubes
"""
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Empty
from tf2_msgs.msg import TFMessage

WAIT_S = 10.0   # s to wait for cube_finder's answer; a new publisher takes a while to be heard


def main():
    rclpy.init()
    node = Node('cubes')
    answers = {}

    def keep(kind):
        return lambda msg: answers.setdefault(kind, msg)

    node.create_subscription(TFMessage, 'cube_poses', keep('seen'), 10)
    node.create_subscription(TFMessage, 'cube_poses_remembered', keep('remembered'), 10)
    ask = node.create_publisher(Empty, 'look_request', 10)
    end = time.monotonic() + WAIT_S
    while time.monotonic() < end and 'seen' not in answers:
        ask.publish(Empty())        # again until it is heard: a new publisher takes a while
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.1)
    for _ in range(5):              # the remembered ones follow the seen ones
        rclpy.spin_once(node, timeout_sec=0.1)
    if 'seen' not in answers:
        print(f'no answer from cube_finder in {WAIT_S:.0f} s: is MoveIt (scripts/start_moveit.sh) '
              'running?')
        return
    rows = [(t.child_frame_id, 'unknown' if t.child_frame_id.startswith('unknown') else 'seen',
             t.transform.translation) for t in answers['seen'].transforms]
    rows += [(t.child_frame_id, 'remembered', t.transform.translation)
             for t in answers.get('remembered', TFMessage()).transforms]
    print(f'{"cube":12s} {"x":>7s} {"y":>7s} {"level":>5s}  how')
    for name, how, p in sorted(rows):
        level = round((p.z - 0.0236) / 0.05)
        print(f'{name:12s} {p.x:7.3f} {p.y:7.3f} {level:5d}  {how}')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
