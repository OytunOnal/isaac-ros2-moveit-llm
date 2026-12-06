"""
A language model that turns what the user asks into the robot's moves, through tools.

The model (a local one, served by Ollama) never moves the arm itself. It calls tools:

    see()                                   the cubes on the table, as the robot believes
    move(cube, onto | x, y)                 one cube onto one or two cubes, or to a table spot
    build(shape, cubes, height, x, y, along) a shape from shapes.py, the robot finding the place
                                            when x, y are not given

Each tool answers in a line of text: what was done, or why it could not be ("red_2 is boxed
in..."). The model reads it and goes on, tries another way, or tells the user. Who carries the
tools out is the `table`: FakeTable here, which only keeps cube positions (to measure the model
without the robot), or the robot.

    python3 -m franka_isaac_moveit.agent "put the red cubes in a tower"     (with FakeTable)
"""
import json
import math
import os
import sys
import time
from types import SimpleNamespace
import urllib.request

from franka_isaac_moveit import grasp, shapes

MODEL = os.environ.get('AGENT_MODEL', 'qwen3.5:4b')
# Ollama runs on Windows; from WSL it is reached at the Windows host's address, not localhost.
# Not OLLAMA_HOST: that is the server's own listening address (0.0.0.0 here), not a URL.
HOST = os.environ.get('AGENT_OLLAMA_URL', 'http://127.0.0.1:11434')
MAX_CALLS = 12          # tool calls in one command, at most: a model going round in circles stops
THINK = os.environ.get('AGENT_THINK', '') == '1'    # let the model reason before it answers
CUBE_SIZE = 0.05
AREA = ((0.33, 0.68), (-0.25, 0.25))     # m, where a cube can be set down (grasp.FREE_AREA)

SYSTEM = f"""You control a robot arm that moves 5 cm cubes on a table, by calling tools.
Coordinates are metres in the robot's frame: x points forward from the robot's base (cubes can
be set down at x {AREA[0][0]} to {AREA[0][1]}) and y points to the robot's own left (y
{AREA[1][0]} to {AREA[1][1]}). The user stands across the table, facing the robot. The user
does not know the cubes' names: they describe cubes by colour and where they are, and you pick
the cube that fits from what see lists. Place words are from the user's view unless they say
"your" or "the robot's":
- the user's left is negative y, the user's right is positive y;
- near the user is large x, near the robot is small x, the middle is around x 0.5, y 0;
- "your left" or "the robot's left" is positive y, "your right" negative y.
To move a cube to a side, give x and y there (e.g. the user's left: y -0.2). Cubes are named by colour: red_1, blue_2... A cube called unknown_N lies under
another cube and its colour is not known until the cube on it is moved.

Rules:
- Call see first, and use only the cube names it lists.
- For several cubes in a pattern (a row, a tower, a pyramid, rows or towers sorted by colour)
  call build once with the cubes in the order asked; leave x and y out and the robot finds a
  free place. Example: "stack the red cubes" -> build(shape="tower",
  cubes=["red_1", "red_2", "red_3"]). "A row of red, green, blue" -> build(shape="row",
  cubes=[a red one, a green one, a blue one]). "Sort into towers by colour" -> build(
  shape="stacks", cubes=[every cube], height=the most cubes of one colour).
- For one cube, call move.
- If a tool answers that it could not do something, read why and try another way (other cubes
  of the same colour, another order, another place), or stop and say why. Never repeat a call
  that failed.
- A tool answering "done" did it: do not do it again. When the request is done, stop calling
  tools and answer the user in one or two plain sentences."""

TOOLS = [
    {'type': 'function', 'function': {
        'name': 'see',
        'description': 'List the cubes on the table: name, colour, x, y, level (0 on the table, '
                       '1 on one cube...), and whether tilted.',
        'parameters': {'type': 'object', 'properties': {}}}},
    {'type': 'function', 'function': {
        'name': 'move',
        'description': 'Move one cube onto another cube (onto), across two cubes (onto with two '
                       'names), or to a free spot on the table (x and y).',
        'parameters': {'type': 'object', 'properties': {
            'cube': {'type': 'string', 'description': 'the cube to move'},
            'onto': {'type': 'array', 'items': {'type': 'string'},
                     'description': 'one or two cubes to put it on'},
            'x': {'type': 'number'}, 'y': {'type': 'number'}},
            'required': ['cube']}}},
    {'type': 'function', 'function': {
        'name': 'build',
        'description': 'Build a shape from cubes, in the order given (bottom first). row: side '
                       'by side. tower: each on the one before. pyramid: 3 or 6 cubes. sort: a '
                       'row per colour. stacks: towers per colour, height cubes each.',
        'parameters': {'type': 'object', 'properties': {
            'shape': {'type': 'string', 'enum': list(shapes.KINDS)},
            'cubes': {'type': 'array', 'items': {'type': 'string'}},
            'height': {'type': 'integer', 'description': 'stacks only: cubes per tower'},
            'x': {'type': 'number'}, 'y': {'type': 'number'},
            'along': {'type': 'string', 'enum': ['x', 'y']}},
            'required': ['shape', 'cubes']}}},
]


def chat(messages, tools=TOOLS, model=MODEL, host=HOST, timeout_s=180):
    """Send the conversation to Ollama; return its reply message and the seconds it took."""
    body = json.dumps({'model': model, 'messages': messages, 'tools': tools, 'stream': False,
                       'think': THINK, 'options': {'temperature': 0}}).encode()
    request = urllib.request.Request(f'{host}/api/chat', body,
                                     {'Content-Type': 'application/json'})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout_s) as answer:
        reply = json.loads(answer.read())
    return reply['message'], time.monotonic() - start


def run(command, table, model=MODEL, host=HOST, log=print):
    """
    Carry out one command: the model calls tools on `table` until it answers in words.

    Return (answer, calls): the model's last words and every tool call with its result.
    """
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': command}]
    calls = []
    failed, failed_why = {}, {}     # calls that failed, and why: told, not carried out, again
    changes = 0     # moves done: a call that failed may work once the table has changed
    while len(calls) < MAX_CALLS:
        reply, seconds = chat(messages, model=model, host=host)
        messages.append(reply)
        wanted = reply.get('tool_calls') or []
        if not wanted:
            return reply.get('content', '').strip(), calls
        for call in wanted:
            name = call['function']['name']
            arguments = call['function'].get('arguments') or {}
            key = (name, json.dumps(arguments, sort_keys=True), changes)
            if failed.get(key, 0) >= 2:     # a model that keeps trying the same thing stops
                return f'stopped: {name} failed the same way three times', calls
            if key in failed:
                result = (f'you already tried exactly this and it failed '
                          f'({failed_why[key]}): change something, or stop and say why')
                failed[key] += 1
            else:
                result = carry_out(table, name, arguments)
                if result.startswith('done'):
                    changes += 1
                elif name != 'see':
                    failed[key], failed_why[key] = 1, result
            calls.append({'tool': name, 'arguments': arguments, 'result': result,
                          'model_s': round(seconds, 1)})
            log(f'{name}({json.dumps(arguments)}) -> {result}')
            messages.append({'role': 'tool', 'tool_name': name, 'content': result})
    return f'stopped after {MAX_CALLS} tool calls', calls


def carry_out(table, name, arguments):
    """Call the tool on the table; any mistake in the call comes back as text for the model."""
    try:
        if name == 'see':
            return table.see()
        if name == 'move':
            onto = arguments.get('onto') or []
            if isinstance(onto, str):
                onto = [onto]
            to = None
            if not onto:
                if arguments.get('x') is None or arguments.get('y') is None:
                    return 'move needs onto, or x and y'
                to = [float(arguments['x']), float(arguments['y'])]
            return table.move(arguments['cube'], onto, to)
        if name == 'build':
            at = None
            if arguments.get('x') is not None and arguments.get('y') is not None:
                at = [float(arguments['x']), float(arguments['y'])]
            return table.build(arguments['shape'], list(arguments['cubes']),
                               arguments.get('height'), at, arguments.get('along') or 'y')
        return f'there is no tool called {name}'
    except (KeyError, TypeError, ValueError) as error:
        return f'the call was not understood: {error}'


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

    def aside_hint(self, cube, keep_off):
        """
        Say where `cube` could be set aside: a free spot, away from the cubes in `keep_off`.

        Told only to move a cube first, the model put it on the very cube it was to stack on.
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
