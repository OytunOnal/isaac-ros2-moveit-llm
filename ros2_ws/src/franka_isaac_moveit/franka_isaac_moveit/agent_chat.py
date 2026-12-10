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


def main():
    rclpy.init()
    io = Node('agent_io')
    truth = Truth(io)
    seen = Truth(io, 'cube_poses', also='cube_poses_remembered')
    task = PickPlace(Arm(io, MoveItPy(node_name='pick_place')), truth, '', seen)
    out = pathlib.Path('results')
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'agent_chat-{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}.jsonl'
    status_pub = io.create_publisher(String, 'agent/status', 10)
    reply_pub = io.create_publisher(String, 'agent/reply', 10)
    state_pub = io.create_publisher(String, 'agent/state', 10)
    inbox, asked = [], {'stop': False}
    io.create_subscription(String, 'agent/command', lambda msg: inbox.append(msg.data), 10)
    io.create_subscription(Empty, 'agent/stop', lambda msg: asked.update(stop=True), 10)

    def say(publisher, text):
        publisher.publish(String(data=text))
        print(text, flush=True)

    def record(entry):
        entry = asdict(entry) if hasattr(entry, '__dataclass_fields__') else entry
        if 'cube' in entry and 'error' in entry:        # a task's result: one cube moved
            # The step it failed at, for the panel; the planner's numbers stay in the record.
            say(status_pub, f'{entry["cube"]}: could not, at {entry.get("failed_at") or "a step"}'
                if entry['error'] else f'{entry["cube"]} in place')
        with path.open('a') as f:
            f.write(json.dumps(entry) + '\n')

    def stop():
        io_spin()           # a Stop pressed while the arm moved arrives here
        return asked['stop']

    def io_spin():
        for _ in range(5):
            rclpy.spin_once(io, timeout_sec=0.0)

    table = RobotTable(task, truth, record)
    table.stop = stop
    truth.wait_for({'panda_hand'})
    history = []
    say(status_pub, 'ready')
    # Said every STATE_S from a thread of its own: this loop waits on a command for its whole
    # length, and the panel shows the robot offline after 6 s of silence.
    state = {'now': 'idle'}

    def tell_state():
        while rclpy.ok():
            state_pub.publish(String(data=state['now']))
            time.sleep(STATE_S)

    threading.Thread(target=tell_state, daemon=True).start()
    while rclpy.ok():
        rclpy.spin_once(io, timeout_sec=0.1)
        if not inbox:
            continue
        command = inbox.pop(0)
        asked['stop'] = False
        state['now'] = 'busy'
        state_pub.publish(String(data='busy'))
        record({'command': command, 'model': agent.MODEL})
        start = time.monotonic()
        try:
            answer, calls = agent.run(
                command, table, history=history, stop=stop,
                starting=lambda name, arguments: say(status_pub, doing(name, arguments)),
                log=lambda line: None)
        except Exception as error:      # an API or robot error: say it, keep the conversation
            traceback.print_exc()       # where it came from, for the log: the message alone
            answer, calls = f'something went wrong: {error}', []    # ('NoneType'...) does not say
            agent.close_open_calls(history, f'an error: {error}')
        try:
            task.arm.move_ready()       # out of the camera's view, the next command from ready
        except RuntimeError as error:
            say(status_pub, f'not back at ready: {error}')
        seconds = round(time.monotonic() - start, 1)
        record({'answer': answer, 'calls': calls, 'seconds': seconds, 'usage': agent.USAGE})
        say(reply_pub, answer)
        state['now'] = 'idle'
        state_pub.publish(String(data='idle'))
    os._exit(0)         # MoveItPy crashes the process while it is torn down; see pick_place


if __name__ == '__main__':
    main()
