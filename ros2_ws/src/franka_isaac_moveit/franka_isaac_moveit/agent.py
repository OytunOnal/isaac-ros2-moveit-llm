"""
A language model that turns what the user asks into the robot's moves, through tools.

The model (Claude, through the Anthropic API) never moves the arm itself. It calls tools:

    see()                                   the cubes on the table, as the robot believes
    move(cube, onto | x, y)                 one cube onto one or two cubes, or to a table spot
    build(shape, cubes, height, x, y, along) a shape from shapes.py, the robot finding the place
                                            when x, y are not given
    draw(picture, x, y)                     a picture of cubes on the table, designed by the
                                            model; drawing.py checks it can be laid and lays it
    look()                                  an image of the table from above, turned as the user
                                            sees it: to check a picture
    clear()                                 the last picture's cubes back where they came from,
                                            to draw it again

Each tool answers in a line of text: what was done, or why it could not be ("red_2 is boxed
in..."). The model reads it and goes on, tries another way, or tells the user. Who carries the
tools out is the `table`: FakeTable here, which only keeps cube positions (to measure the model
without the robot), or the robot (agent_robot.py).

The boundary: this module reads the model's tool calls and nothing else. A call to a tool not
listed, or with arguments that do not read, is answered as text and not carried out. A call
that failed is not carried out again until the table changes, and the third such try ends the
command. A command ends after MAX_CALLS tool calls.

Credentials come from the environment, as the SDK finds them: an `ant auth login` sign-in, or
ANTHROPIC_API_KEY. A local model (qwen3.5:4b on Ollama) does 14 of 18 commands at best: it mixes
up the user's left and right and swaps cubes by stacking them.

    python3 -m franka_isaac_moveit.agent "put the red cubes in a tower"     (with FakeTable)
"""
import base64
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import anthropic
from franka_isaac_moveit import drawing, grasp, shapes

# The Claude model; AGENT_MODEL sets another, to measure it with agent_eval.
MODEL = os.environ.get('AGENT_MODEL', 'claude-opus-5-5')
# How hard the model thinks (it always does). On the fake table, high does all 24 commands, its
# pictures recognisable to a blind judge 6 of 6; medium 5 of 6, with more tokens.
EFFORT = os.environ.get('AGENT_EFFORT', 'high')
# Tool calls in one command, at most: a model going round in circles stops. A picture laid cube
# by cube with move, or cleared and drawn again, takes more than 12.
MAX_CALLS = 30
CUBE_SIZE = 0.05     # m, a cube's edge
AREA = ((0.33, 0.68), (-0.25, 0.25))     # m, where a cube can be set down (grasp.FREE_AREA)
STOPPED = 'stopped: the user stopped the robot'     # the answer to a command the user stops
USAGE = {'input_tokens': 0, 'output_tokens': 0, 'requests': 0}     # summed over every request

# The model's instructions: the frame, the user's view, and which tool fits which request.
SYSTEM = f"""You control a robot arm that moves 5 cm cubes on a table, by calling tools.
Coordinates are metres in the robot's frame: x points forward from the robot's base (cubes can
be set down at x {AREA[0][0]} to {AREA[0][1]}) and y points to the robot's own left (y
{AREA[1][0]} to {AREA[1][1]}). The user stands across the table, facing the robot. The user
does not know the cubes' names: they describe cubes by colour and where they are, and you pick
the cube that fits from what see lists. Place words are from the user's view unless they say
"your" or "the robot's": the user's left is negative y and their right positive y; near the user
is large x, near the robot small x; the robot's own left is positive y.
Cubes are named by colour: red_1, blue_2... A cube called unknown_N lies under another cube
and its colour is not known until the cube on it is moved.
see lists only what the camera can make out: cubes may be hidden under or behind others.
Asked how many cubes there are, count only the cubes see names by colour, not the unknown_N
ones, and say that there may be more the camera cannot see; never give a total as certain.

Call see first and use only the names it lists. For several cubes in a pattern (a row, a tower,
a pyramid, rows or towers by colour) call build once with the cubes in the order asked, leaving
x and y out so the robot finds a free place; for a single cube, call move. A tool's answer says
whether it was done or why not: when it could not, try another way (another cube of the colour,
another order or place) or stop and say why. Asked to draw or write something, design the
picture yourself and call draw; if it says why the picture cannot be laid, change the design.
After drawing, look at the table: if the picture does not read as what was asked, clear it and
draw a better one.
The robot is slow, so do not repeat what is done.
When the request is done, answer the user in one or two plain sentences, in their language."""

# What the model can call; read_call reads each call against these names.
TOOLS = [
    {'name': 'see',
     'description': 'List the cubes on the table: name, colour, x, y, level (0 on the table, '
                    '1 on one cube...), and whether tilted.',
     'input_schema': {'type': 'object', 'properties': {}}},
    {'name': 'move',
     'description': 'Move one cube onto another cube (onto), across two cubes (onto with two '
                    'names), or to a free spot on the table (x and y).',
     'input_schema': {'type': 'object', 'properties': {
         'cube': {'type': 'string', 'description': 'the cube to move'},
         'onto': {'type': 'array', 'items': {'type': 'string'},
                  'description': 'one or two cubes to put it on'},
         'x': {'type': 'number'}, 'y': {'type': 'number'}},
         'required': ['cube']}},
    {'name': 'build',
     'description': 'Build a shape from cubes, in the order given (bottom first). row: side by '
                    'side. tower: each on the one before. pyramid: 3 or 6 cubes. sort: a row '
                    'per colour. stacks: towers per colour, height cubes each, or one per colour.',
     'input_schema': {'type': 'object', 'properties': {
         'shape': {'type': 'string', 'enum': list(shapes.KINDS)},
         'cubes': {'type': 'array', 'items': {'type': 'string'}},
         'height': {'type': 'integer',
                    'description': 'stacks only: cubes per tower; left out, one per colour'},
         'x': {'type': 'number'}, 'y': {'type': 'number'},
         'along': {'type': 'string', 'enum': ['x', 'y']}},
         'required': ['shape', 'cubes']}},
    {'name': 'look',
     'description': 'An image of the table from above, turned as the user sees it from their '
                    'side: the bottom of the image is nearest the user.',
     'input_schema': {'type': 'object', 'properties': {}}},
    {'name': 'clear',
     'description': "Take the last picture's cubes off and put them back where they came from, "
                    'to draw a new picture there.',
     'input_schema': {'type': 'object', 'properties': {}}},
    {'name': 'draw',
     'description': (
         'Draw a picture with cubes lying on the table, one cube per filled cell, cells 5 cm '
         'apart. The picture is rows of letters as the user sees the table from their side: the '
         "first row is the far side from the user, the first column the user's left. R red, G "
         f"green, B blue, Y yellow, '.' empty. At most {drawing.MAX_ROWS} rows of "
         f'{drawing.MAX_COLS} letters, and no more cubes of a colour than see lists. No 2x2 block '
         'of filled cells: the gripper needs room beside each cube, so lines, outlines and '
         'corners can be laid, filled areas cannot. Leave x and y out and the robot finds the '
         'place.'),
     'input_schema': {'type': 'object', 'properties': {
         'picture': {'type': 'array', 'items': {'type': 'string'},
                     'description': 'the rows, first the far side from the user'},
         'x': {'type': 'number'}, 'y': {'type': 'number'}},
         'required': ['picture']}},
]


def ask(client, messages, model=MODEL):
    """Send the conversation to Claude; return its response and the seconds it took."""
    start = time.monotonic()
    # fallbacks: if a safety classifier declines a turn, the server lets another model continue
    response = client.beta.messages.create(
        model=model, max_tokens=16000, system=SYSTEM, tools=TOOLS, messages=messages,
        output_config={'effort': EFFORT},
        betas=['server-side-fallback-2026-07-01'], fallbacks='default')
    USAGE['input_tokens'] += response.usage.input_tokens
    USAGE['output_tokens'] += response.usage.output_tokens
    USAGE['requests'] += 1
    return response, time.monotonic() - start


def run(command, table, model=MODEL, log=print, client=None, history=None,
        stop=lambda: False, starting=lambda name, arguments: None):
    """
    Carry out one command: the model calls tools on `table` until it answers in words.

    Return (answer, calls): the model's last words and every tool call with its result.
    `history`, a list, is the conversation so far and grows by this command's turns: given, the
    model knows what was said and done before ("now move it a little left"). `stop` is asked
    before each request and tool call: true, the command ends there. `starting` is told of each
    tool call before it is carried out.
    """
    client = client or anthropic.Anthropic()
    messages = [] if history is None else history
    forget_images(messages)
    if messages and messages[-1]['role'] == 'user':     # the last command ended between turns
        messages[-1]['content'] = as_blocks(messages[-1]['content']) + [
            {'type': 'text', 'text': command}]
    else:
        messages.append({'role': 'user', 'content': command})
    calls = []
    failed, failed_why = {}, {}     # calls that failed, and why: told, not carried out, again
    changes = 0     # moves done: a call that failed may work once the table has changed
    while len(calls) < MAX_CALLS:
        if stop():
            return STOPPED, calls
        response, seconds = ask(client, messages, model)
        if response.stop_reason == 'refusal':
            return 'stopped: the model declined the request', calls
        messages.append({'role': 'assistant', 'content': response.content})
        wanted = [b for b in response.content if b.type == 'tool_use']
        if not wanted:
            return ' '.join(b.text for b in response.content if b.type == 'text').strip(), calls
        results, ending = [], None
        for block in wanted:
            name, arguments = block.name, dict(block.input or {})
            key = (name, json.dumps(arguments, sort_keys=True), changes)
            # Every tool call is answered, even when the command ends: the conversation can go on.
            if ending:
                result = 'not done: the command ended'
            elif failed.get(key, 0) >= 2:   # a model that keeps trying the same thing stops
                ending = f'stopped: {name} failed the same way three times'
                result = 'not done: tried the same way three times'
            elif stop():
                ending = STOPPED
                result = 'not done: the user stopped the robot'
            elif key in failed:
                result = (f'you already tried exactly this and it failed '
                          f'({failed_why[key]}): change something, or stop and say why')
                failed[key] += 1
            else:
                # A shape or a picture is told of once its plan passes and the robot moves, so
                # the panel lists what the robot does, not each try the plan refuses.
                if name in ('build', 'draw') and hasattr(table, 'started'):
                    table.started = lambda n=name, a=arguments: starting(n, a)
                else:
                    starting(name, arguments)
                result = carry_out(table, name, arguments)
                if isinstance(result, bytes):
                    pass
                elif result.startswith('done'):
                    changes += 1
                elif name not in ('see', 'look'):
                    failed[key], failed_why[key] = 1, result
            text, content = result, result
            if isinstance(result, bytes):           # an image: a PNG of the table
                text = f'an image of the table ({len(result)} bytes)'
                content = [{'type': 'image', 'source': {
                    'type': 'base64', 'media_type': 'image/png',
                    'data': base64.standard_b64encode(result).decode()}}]
            calls.append({'tool': name, 'arguments': arguments, 'result': text,
                          'model_s': round(seconds, 1)})
            log(f'{name}({json.dumps(arguments)}) -> {text}')
            results.append({'type': 'tool_result', 'tool_use_id': block.id, 'content': content})
        messages.append({'role': 'user', 'content': results})     # every result in one message
        if ending or stop():
            return ending or STOPPED, calls
    return f'stopped after {MAX_CALLS} tool calls', calls


def close_open_calls(messages, why):
    """
    Answer the tool calls of the last turn, if an error ended the command before they were.

    Without an answer for each, the API refuses the conversation from then on.
    """
    if not messages or messages[-1]['role'] != 'assistant':
        return
    open_calls = [b for b in messages[-1]['content']
                  if getattr(b, 'type', None) == 'tool_use' or
                  (isinstance(b, dict) and b.get('type') == 'tool_use')]
    if open_calls:
        messages.append({'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': getattr(b, 'id', None) or b['id'],
             'content': f'not done: {why}'} for b in open_calls]})


def as_blocks(content):
    """Return a message's content as a list of blocks."""
    return [{'type': 'text', 'text': content}] if isinstance(content, str) else list(content)


def forget_images(messages):
    """
    Put a line of text in place of every image of the table sent before.

    An old image tells the model nothing it cannot see again, and each costs about as much as a
    page of text.
    """
    for message in messages:
        if message['role'] != 'user' or isinstance(message['content'], str):
            continue
        for block in message['content']:
            if block.get('type') == 'tool_result' and isinstance(block.get('content'), list):
                block['content'] = 'an image of the table, from earlier'


def carry_out(table, name, arguments):
    """
    Call the tool on the table; a mistake in the call comes back as text for the model.

    Only reading the call's arguments is guarded: an error inside the robot's run is raised, since
    told as a call not understood it would hide a cube left in the hand.
    """
    try:
        call = read_call(table, name, arguments)
    except (KeyError, TypeError, ValueError) as error:
        return f'the call was not understood: {error}'
    return call() if callable(call) else call


def read_call(table, name, arguments):
    """Return the table method to call with the arguments read, or the answer as text."""
    if name == 'see':
        return table.see
    if name == 'move':
        onto = arguments.get('onto') or []
        if isinstance(onto, str):
            onto = [onto]
        to = None
        if not onto:
            if arguments.get('x') is None or arguments.get('y') is None:
                return 'move needs onto, or x and y'
            to = [float(arguments['x']), float(arguments['y'])]
        cube = arguments['cube']
        return lambda: table.move(cube, onto, to)
    if name == 'build':
        at = None
        if arguments.get('x') is not None and arguments.get('y') is not None:
            at = [float(arguments['x']), float(arguments['y'])]
        shape, cubes = arguments['shape'], list(arguments['cubes'])
        height, along = arguments.get('height'), arguments.get('along') or 'y'
        return lambda: table.build(shape, cubes, height, at, along)
    if name == 'look':
        return table.look
    if name == 'clear':
        return table.clear
    if name == 'draw':
        at = None
        if arguments.get('x') is not None and arguments.get('y') is not None:
            at = [float(arguments['x']), float(arguments['y'])]
        picture = [str(row) for row in arguments['picture']]
        return lambda: table.draw(picture, at)
    return f'there is no tool called {name}'


class FakeTable:
    """
    Cubes on a table that move as told, for measuring the model without the robot.

    It refuses what the robot would: unknown cubes, a cube with another on it, a spot taken, a
    shape that does not plan. It does not grip, so nothing fails for want of room.
    """

    def __init__(self, cubes):
        """`cubes`: name -> [x, y, level], level 0 on the table."""
        self.cubes = {name: list(xyl) for name, xyl in cubes.items()}

    def see(self):
        lines = [f'{n}: {n.split("_")[0]}, x {x:.2f}, y {y:.2f}, level {level}'
                 for n, (x, y, level) in sorted(self.cubes.items())]
        return '\n'.join(lines) or 'no cubes'

    def on(self, name):
        x, y, level = self.cubes[name]
        return [n for n, (ox, oy, ol) in self.cubes.items()
                if n != name and ol == level + 1 and math.dist((x, y), (ox, oy)) < CUBE_SIZE]

    def move(self, cube, onto, to):
        for name in [cube] + onto:
            if name not in self.cubes:
                return f'no cube called {name}: call see for the names'
        if self.on(cube):
            top = self.on(cube)[0]
            return f'{cube} has {top} on it: {self.aside_hint(top, [cube] + onto)}'
        if onto:
            if cube in onto:
                return f'{cube} cannot go onto itself'
            covered = [b for b in onto if self.on(b)]
            if covered:
                top = self.on(covered[0])[0]
                return (f'{covered[0]} already has {top} on it: '
                        f'{self.aside_hint(top, [cube] + onto)}')
            x = sum(self.cubes[b][0] for b in onto) / len(onto)
            y = sum(self.cubes[b][1] for b in onto) / len(onto)
            level = max(self.cubes[b][2] for b in onto) + 1
        else:
            (x_low, x_high), (y_low, y_high) = AREA
            x, y = to
            if not (x_low <= x <= x_high and y_low <= y <= y_high):
                return (f'({x:.2f}, {y:.2f}) is out of reach: '
                        f'x {x_low}..{x_high}, y {y_low}..{y_high}')
            taken = [n for n, (ox, oy, _) in self.cubes.items()
                     if n != cube and math.dist((x, y), (ox, oy)) < CUBE_SIZE]
            if taken:
                return f'({x:.2f}, {y:.2f}) is taken by {", ".join(taken)}'
            level = 0
        self.cubes[cube] = [x, y, level]
        where = f'onto {" and ".join(onto)}' if onto else f'to ({x:.2f}, {y:.2f})'
        return f'done: {cube} moved {where}'

    def draw(self, picture, at):
        now = {n: tuple(v) for n, v in self.cubes.items()}
        try:
            cubes = shapes.drawing_cubes(picture, now)
            if at is None:
                at = shapes.free_place('drawing', cubes, 'y', now, grid=picture)
                if at is None:
                    return 'no free place on the table for the picture'
            shapes.plan('drawing', cubes, at, 'y', now, grid=picture)
            final = shapes.expected('drawing', cubes, at, 'y', grid=picture)
        except shapes.ShapeError as error:
            return f'cannot draw it: {error}'
        self.last_picture = {name: list(self.cubes[name]) for name in final}
        for name, spot in final.items():
            self.cubes[name] = list(spot)
        return f'done: a picture of {len(cubes)} cubes at ({at[0]:.2f}, {at[1]:.2f})'

    def clear(self):
        if not getattr(self, 'last_picture', None):
            return 'there is no picture to clear'
        self.cubes.update(self.last_picture)
        count, self.last_picture = len(self.last_picture), None
        return f'done: the {count} cubes of the picture are back where they came from'

    def look(self):
        """Draw the table from above as a PNG, turned as the user sees it."""
        import cv2
        import numpy as np
        size, (x_low, x_high), (y_low, y_high) = 480, (0.28, 0.82), (-0.32, 0.32)
        image = np.full((size, size, 3), 200, np.uint8)          # a grey table
        bgr = {'red': (40, 40, 210), 'green': (60, 170, 60), 'blue': (200, 80, 40),
               'yellow': (30, 200, 230)}
        half = CUBE_SIZE / 2
        for name, (x, y, level) in sorted(self.cubes.items(), key=lambda item: item[1][2]):
            # the user's view: the far side (small x) at the top, their left (-y) at the left
            top = int((x - half - x_low) / (x_high - x_low) * size)
            left = int((y - half - y_low) / (y_high - y_low) * size)
            side = int(CUBE_SIZE / (x_high - x_low) * size)
            colour = bgr.get(name.split('_')[0], (90, 90, 90))
            cv2.rectangle(image, (left, top), (left + side - 2, top + side - 2), colour, -1)
        return cv2.imencode('.png', image)[1].tobytes()

    def aside_hint(self, cube, keep_off):
        """
        Say where `cube` could be set aside: a free spot, away from the cubes in `keep_off`.

        A spot is named because a model told only to move a cube first may set it on the very cube
        it is to stack on.
        """
        others = [SimpleNamespace(x=x, y=y, z=CUBE_SIZE / 2 + level * CUBE_SIZE, yaw=0.0)
                  for n, (x, y, level) in self.cubes.items() if n != cube]
        x, y, _ = self.cubes[cube]
        spot = grasp.free_spot((x, y), others,
                               keep_off=[tuple(self.cubes[k][:2]) for k in keep_off])
        if spot is None:
            return f'move {cube} off first'
        return f'move {cube} to a free spot first, e.g. x {spot[0]:.2f}, y {spot[1]:.2f}'

    def build(self, shape, cubes, height, at, along):
        missing = [c for c in cubes if c not in self.cubes]
        if missing:
            return f'no cube called {", ".join(missing)}: call see for the names'
        now = {n: tuple(v) for n, v in self.cubes.items()}
        if shape == 'stacks':       # as the robot does (pick_place.plan_shape)
            cubes = shapes.by_side(cubes, now, along)
        try:
            if at is None:
                at = shapes.free_place(shape, cubes, along, now, height=height)
                if at is None:
                    return f'no free place on the table for the {shape}'
            shapes.plan(shape, cubes, at, along, now, height=height)
            final = shapes.expected(shape, cubes, at, along, height)
        except shapes.ShapeError as error:
            return f'cannot build the {shape}: {error}'
        for name, spot in final.items():
            self.cubes[name] = list(spot)
        return f'done: {shape} of {", ".join(cubes)} at ({at[0]:.2f}, {at[1]:.2f})'


def main():
    table = FakeTable({'red_1': [0.40, -0.15, 0], 'red_2': [0.55, 0.10, 0],
                       'blue_1': [0.50, 0.0, 0], 'green_1': [0.60, -0.10, 0]})
    answer, calls = run(' '.join(sys.argv[1:]) or 'put the red cubes on the blue one', table)
    print(f'answer: {answer}\n{len(calls)} tool calls')


if __name__ == '__main__':
    main()
