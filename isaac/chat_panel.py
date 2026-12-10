"""
A chat panel in Isaac Sim: type what the robot should do, and watch it answer and work.

Runs inside Isaac Sim, sent to its python_server like the other scripts here:

    python isaacsim_send.py --file isaac/chat_panel.py

It talks over ROS 2 topics to agent_chat.py in WSL (ros2 launch franka_isaac_moveit
chat.launch.py), through Isaac's own rclpy (the ROS 2 bridge's Jazzy libraries; the topics are
plain std_msgs, the same on both sides):

    agent/command  ->  what was typed          agent/stop  ->  the Stop button
    agent/status   <-  what the robot is doing agent/reply <-  the model's answer
    agent/state    <-  idle or busy, every 2 s (none for a while: the agent is not running)

Boundary: it reads the three agent topics above and shows their text as it comes, unchecked; a
state other than idle or busy shows in white. Of its --arg values it reads only fresh, by
presence: any value builds the panel anew.

Sending it again clears the messages and leaves the window where it was put; with
`--arg fresh=1` it builds the panel anew (after a change to this file). ROS messages are taken
in once a frame, on Kit's own loop, so the panel is only ever changed from the main thread.
"""
import asyncio
import builtins
import time

import omni.kit.app
import omni.ui as ui
import rclpy
from std_msgs.msg import Empty, String

TITLE = 'Robot chat'    # the window's title, shown on its tab
OFFLINE_S = 6.0     # s without an idle/busy message (sent every 2 s): the agent is not running
# Bubble and text colour per message kind; omni.ui colours are 0xAABBGGRR.
COLOURS = {
    'user': (0xFF8A4A1F, 0xFFFFFFFF),       # background, text: blue bubble, white text
    'reply': (0xFF3A3A3A, 0xFFF0F0F0),      # dark grey bubble
    'status': (0x00000000, 0xFFA0A0A0),     # no bubble, grey text
    'error': (0x00000000, 0xFF6060E0),      # red text
}
# The state label's colour, 0xAABBGGRR: green idle, orange busy, grey offline.
STATE_COLOURS = {'idle': 0xFF60C060, 'busy': 0xFF30A0F0, 'offline': 0xFF808080}


class ChatPanel:
    def __init__(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node('chat_panel')
        self.command_pub = self.node.create_publisher(String, 'agent/command', 10)
        self.stop_pub = self.node.create_publisher(Empty, 'agent/stop', 10)
        self.inbox = []     # (kind, text), taken from the ROS callbacks to the frame loop
        self.node.create_subscription(
            String, 'agent/status', lambda msg: self.inbox.append(('status', msg.data)), 10)
        self.node.create_subscription(
            String, 'agent/reply', lambda msg: self.inbox.append(('reply', msg.data)), 10)
        self.node.create_subscription(String, 'agent/state', self._on_state, 10)
        self.state, self.state_at = 'offline', 0.0
        self.scroll_down = 0     # frames to wait before scrolling to the newest message
        self._build()
        self.task = asyncio.ensure_future(self._loop())

    def _on_state(self, msg):
        self.state, self.state_at = msg.data, time.monotonic()

    def _build(self):
        self.window = ui.Window(TITLE, width=440, height=720)
        with self.window.frame:
            with ui.VStack(spacing=6, style={'font_size': 16}):
                with ui.HStack(height=24):
                    ui.Spacer(width=6)
                    ui.Label('Tell the robot what to do, in any language.',
                             style={'color': 0xFFB0B0B0})
                    self.state_label = ui.Label('offline', width=70, alignment=ui.Alignment.RIGHT)
                    ui.Spacer(width=6)
                self.scroll = ui.ScrollingFrame(
                    horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF,
                    vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                    style={'background_color': 0xFF202020})
                with self.scroll:
                    self.messages = ui.VStack(spacing=4, height=0)
                with ui.HStack(height=34, spacing=6):
                    self.field = ui.StringField(style={'font_size': 16})
                    self.field.model.add_end_edit_fn(lambda model: self.send())
                    ui.Button('Send', width=64, clicked_fn=self.send)
                    ui.Button('Stop', width=64, clicked_fn=self.stop,
                              style={'background_color': 0xFF3030A0})
        self.window.deferred_dock_in('Property', ui.DockPolicy.CURRENT_WINDOW_IS_ACTIVE)

    def add(self, kind, text):
        background, colour = COLOURS[kind]
        with self.messages:
            with ui.ZStack(height=0):
                ui.Rectangle(style={'background_color': background, 'border_radius': 8})
                with ui.HStack(height=0):
                    ui.Spacer(width=10 if kind in ('user', 'reply') else 14)
                    with ui.VStack(height=0):
                        ui.Spacer(height=6 if kind in ('user', 'reply') else 1)
                        ui.Label(text, word_wrap=True, height=0,
                                 style={'color': colour,
                                        'font_size': 16 if kind in ('user', 'reply') else 14})
                        ui.Spacer(height=6 if kind in ('user', 'reply') else 1)
                    ui.Spacer(width=10)
        self.scroll_down = 2         # the new label has its height after a frame or two

    def send(self):
        text = self.field.model.get_value_as_string().strip()
        if not text:
            return
        self.field.model.set_value('')
        self.add('user', text)
        if self.state == 'offline':
            self.add('error', 'The agent is not running: start it in WSL '
                              '(ros2 launch franka_isaac_moveit chat.launch.py).')
        self.command_pub.publish(String(data=text))

    def stop(self):
        self.stop_pub.publish(Empty())
        self.add('status', 'stop asked: the robot finishes the cube in hand')

    async def _loop(self):
        app = omni.kit.app.get_app()
        while True:
            await app.next_update_async()
            rclpy.spin_once(self.node, timeout_sec=0.0)
            while self.inbox:
                self.add(*self.inbox.pop(0))
            state = self.state if time.monotonic() - self.state_at < OFFLINE_S else 'offline'
            if self.state_label.text != state:
                self.state_label.text = state
                self.state_label.style = {'color': STATE_COLOURS.get(state, 0xFFFFFFFF)}
            if self.scroll_down:
                self.scroll_down -= 1
                if not self.scroll_down:
                    self.scroll.scroll_y = self.scroll.scroll_y_max

    def destroy(self):
        self.task.cancel()
        self.node.destroy_node()
        self.window.destroy()


old = getattr(builtins, '_robot_chat_panel', None)
if old and old.window.visible and 'fresh' not in dir():
    old.messages.clear()        # the window stays where the user docked it
    print('chat panel cleared')
else:
    if old:
        old.destroy()
    builtins._robot_chat_panel = ChatPanel()
    print('chat panel open')
