"""
Talk to the robot: a node that stays up, takes what the user types, and has the robot do it.

The chat panel in Isaac Sim (isaac/chat_panel.py) and this node talk over ROS topics:

    agent/command   std_msgs/String   what the user typed           panel -> here
    agent/stop      std_msgs/Empty    the Stop button               panel -> here
    agent/status    std_msgs/String   what the robot is doing now   here -> panel
    agent/reply     std_msgs/String   the model's answer            here -> panel
    agent/state     std_msgs/String   idle or busy, every 2 s       here -> panel

Unlike agent_robot.py (one command, then the process ends), the conversation is kept: the model
knows what was said and done before ("now put it back"). Stop takes effect between two cubes:
the cube in the gripper is set down first. Every command goes to results/agent_chat-<time>.jsonl.

The boundary: this node reads agent/command and agent/stop, and the cube poses the robot
believes (Truth). Any text on agent/command goes to the model as a command; commands are taken
one at a time, and one sent while the robot is busy waits its turn. A stop is read only while a
command runs; one sent while idle is dropped when the next command starts.

    ros2 launch franka_isaac_moveit chat.launch.py
"""
from dataclasses import asdict
import datetime
import json
import os
import pathlib
import threading
import time
import traceback

from franka_isaac_moveit import agent
from franka_isaac_moveit.agent_robot import RobotTable
from franka_isaac_moveit.arm import Arm
from franka_isaac_moveit.pick_place import PickPlace
from franka_isaac_moveit.truth import Truth
from moveit.planning import MoveItPy
import rclpy
from rclpy.node import Node
from std_msgs.msg import Empty, String

STATE_S = 2.0       # s between two idle/busy messages, well under the panel's 6 s OFFLINE_S
# How the status line names each build shape for the user.
SHAPE_WORDS = {'row': 'a row', 'tower': 'a tower', 'pyramid': 'a pyramid',
               'sort': 'rows by colour', 'stacks': 'towers by colour'}


def doing(name, arguments):
    """Say what a tool call does, in a few words for the user."""
    if name == 'see':
        return 'looking at the table'
    if name == 'look':
        return 'checking the result with the camera'
    if name == 'clear':
        return 'clearing the picture'
    if name == 'move':
        return f'moving {arguments.get("cube", "a cube")}'
    if name == 'build':
        shape = SHAPE_WORDS.get(arguments.get('shape'), arguments.get('shape', 'a shape'))
        return f'building {shape}, {len(arguments.get("cubes") or [])} cubes'
    if name == 'draw':
        cubes = sum(c != '.' for row in arguments.get('picture') or [] for c in row)
        rows = '\n'.join(arguments.get('picture') or [])
        return f'drawing a picture of {cubes} cubes:\n{rows}'
    return name


class ChatNode:
    """The chat's node: its topics, the robot it drives and the conversation so far."""

    def __init__(self, io):
        self.io = io
        self.truth = Truth(io)
        seen = Truth(io, 'cube_poses', also='cube_poses_remembered')
        self.task = PickPlace(Arm(io, MoveItPy(node_name='pick_place')), self.truth, '', seen)
        out = pathlib.Path('results')
        out.mkdir(parents=True, exist_ok=True)
        self.path = out / f'agent_chat-{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}.jsonl'
        self.status_pub = io.create_publisher(String, 'agent/status', 10)
        self.reply_pub = io.create_publisher(String, 'agent/reply', 10)
        self.state_pub = io.create_publisher(String, 'agent/state', 10)
        self.inbox, self.stop_asked = [], False
        io.create_subscription(String, 'agent/command',
                               lambda msg: self.inbox.append(msg.data), 10)
        io.create_subscription(Empty, 'agent/stop', self.ask_stop, 10)
        self.table = RobotTable(self.task, self.truth, self.record)
        self.table.stop = self.stop
        self.history = []
        self.state = 'idle'

    def say(self, publisher, text):
        publisher.publish(String(data=text))
        print(text, flush=True)

    def record(self, entry):
        entry = asdict(entry) if hasattr(entry, '__dataclass_fields__') else entry
        if 'cube' in entry and 'error' in entry:        # a task's result: one cube moved
            # The step it failed at, for the panel; the planner's numbers stay in the record.
            self.say(self.status_pub,
                     f'{entry["cube"]}: could not, at {entry.get("failed_at") or "a step"}'
                     if entry['error'] else f'{entry["cube"]} in place')
        with self.path.open('a') as f:
            f.write(json.dumps(entry) + '\n')

    def ask_stop(self, msg):
        self.stop_asked = True

    def stop(self):
        self.spin_io()      # a Stop pressed while the arm moved arrives here
        return self.stop_asked

    def spin_io(self):
        for _ in range(5):
            rclpy.spin_once(self.io, timeout_sec=0.0)

    def start(self):
        """Wait for the robot, say ready and start telling the state."""
        self.truth.wait_for({'panda_hand'})
        self.say(self.status_pub, 'ready')
        # Said every STATE_S from a thread of its own: the loop waits on a command for its whole
        # length, and the panel shows the robot offline after 6 s of silence.
        threading.Thread(target=self.tell_state, daemon=True).start()

    def tell_state(self):
        while rclpy.ok():
            self.state_pub.publish(String(data=self.state))
            time.sleep(STATE_S)

    def set_state(self, now):
        self.state = now
        self.state_pub.publish(String(data=now))

    def serve(self):
        """Take the commands one at a time, until ROS shuts down."""
        while rclpy.ok():
            rclpy.spin_once(self.io, timeout_sec=0.1)
            if self.inbox:
                self.take(self.inbox.pop(0))

    def take(self, command):
        """Carry out one command, back at ready after it, and reply with the model's answer."""
        self.stop_asked = False
        self.set_state('busy')
        self.record({'command': command, 'model': agent.MODEL})
        start = time.monotonic()
        answer, calls = self.run(command)
        try:
            self.task.arm.move_ready()  # out of the camera's view, the next command from ready
        except RuntimeError as error:
            self.say(self.status_pub, f'not back at ready: {error}')
        seconds = round(time.monotonic() - start, 1)
        self.record({'answer': answer, 'calls': calls, 'seconds': seconds, 'usage': agent.USAGE})
        self.say(self.reply_pub, answer)
        self.set_state('idle')

    def run(self, command):
        """Return the model's answer and tool calls; on an error, the error as the answer."""
        try:
            answer, calls = agent.run(
                command, self.table, history=self.history, stop=self.stop,
                starting=lambda name, arguments: self.say(self.status_pub, doing(name, arguments)),
                log=lambda line: None)
        except Exception as error:      # an API or robot error: say it, keep the conversation
            traceback.print_exc()       # where it came from, for the log: the message alone
            answer, calls = f'something went wrong: {error}', []    # ('NoneType'...) does not say
            agent.close_open_calls(self.history, f'an error: {error}')
        return answer, calls


def main():
    rclpy.init()
    chat = ChatNode(Node('agent_io'))
    chat.start()
    chat.serve()
    os._exit(0)         # MoveItPy crashes the process while it is torn down; see pick_place


if __name__ == '__main__':
    main()
