"""The conversation kept across commands (agent_chat.py): every tool call answered, stop obeyed."""
from types import SimpleNamespace

from franka_isaac_moveit import agent


def tool_use(id_, name, **arguments):
    return SimpleNamespace(type='tool_use', id=id_, name=name, input=arguments)


def text(words):
    return SimpleNamespace(type='text', text=words)


class ScriptedClient:
    """Stands in for anthropic.Anthropic: answers each request with the next scripted turn."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.sent = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, messages, **_):
        self.sent.append([dict(m) for m in messages])
        content = self.turns.pop(0)
        stop_reason = 'tool_use' if any(b.type == 'tool_use' for b in content) else 'end_turn'
        return SimpleNamespace(content=content, stop_reason=stop_reason,
                               usage=SimpleNamespace(input_tokens=1, output_tokens=1))


class Table:
    """A table with one cube, that only answers see."""

    def __init__(self):
        self.seen = 0

    def see(self):
        self.seen += 1
        return 'red_1: red, x 0.40, y 0.00, level 0'


def answered(messages):
    """Return True if every tool_use has a tool_result in the next message."""
    for i, message in enumerate(messages):
        if message['role'] != 'assistant':
            continue
        ids = {b.id for b in message['content'] if getattr(b, 'type', '') == 'tool_use'}
        if not ids:
            continue
        results = messages[i + 1]['content'] if i + 1 < len(messages) else []
        if ids != {r['tool_use_id'] for r in results if r.get('type') == 'tool_result'}:
            return False
    return True


def test_history_carries_the_earlier_command():
    client = ScriptedClient([[tool_use('a', 'see')], [text('One red cube.')],
                             [text('It is the red one.')]])
    history = []
    agent.run('what is on the table?', Table(), client=client, history=history, log=lambda _: 0)
    answer, _ = agent.run('which one did you mean?', Table(), client=client, history=history,
                          log=lambda _: 0)
    assert answer == 'It is the red one.'
    assert client.sent[-1][0]['content'] == 'what is on the table?'     # the first command too
    assert answered(history)


def test_stop_answers_the_open_calls_and_the_next_command_goes_on():
    stopped = {'now': False}
    table = Table()

    def see_then_stop():
        stopped['now'] = True
        return 'red_1: red, x 0.40, y 0.00, level 0'
    table.see = see_then_stop
    client = ScriptedClient([[tool_use('a', 'see'), tool_use('b', 'see')], [text('Done.')]])
    history = []
    answer, _ = agent.run('look twice', table, client=client, history=history,
                          stop=lambda: stopped['now'], log=lambda _: 0)
    assert answer == agent.STOPPED
    assert answered(history)            # the second call, not carried out, is answered too
    stopped['now'] = False
    answer, _ = agent.run('never mind', Table(), client=client, history=history,
                          log=lambda _: 0)
    assert answer == 'Done.'
    assert history[-2]['role'] == 'user'    # the new command joined the stopped turn's results
    assert history[-2]['content'][-1] == {'type': 'text', 'text': 'never mind'}


def test_close_open_calls_after_an_error():
    history = [{'role': 'user', 'content': 'draw'},
               {'role': 'assistant', 'content': [tool_use('x', 'draw', picture=['R'])]}]
    agent.close_open_calls(history, 'an error: boom')
    assert answered(history)
    assert history[-1]['content'][0]['content'] == 'not done: an error: boom'


def test_old_images_become_text():
    image = [{'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png',
                                          'data': 'AAAA'}}]
    history = [{'role': 'user', 'content': [
        {'type': 'tool_result', 'tool_use_id': 'a', 'content': image}]}]
    agent.forget_images(history)
    assert history[0]['content'][0]['content'] == 'an image of the table, from earlier'


class Drawer:
    """A table whose draw refuses a picture with five green cubes, and draws any other."""

    started = None

    def draw(self, picture, at):
        if ''.join(picture).count('G') > 4:
            return 'cannot draw it: the picture needs 5 green (there are 4)'
        self.started()                  # the plan passed: the robot starts moving
        return 'done: a picture of 3 cubes at (0.5, 0.0)'


def test_a_drawing_is_announced_once_the_plan_passes_not_for_each_try():
    # The panel showed "drawing a picture of 14 cubes" three times: two tries had been refused
    # before the robot moved.
    client = ScriptedClient([[tool_use('a', 'draw', picture=['GGGGG'])],
                             [tool_use('b', 'draw', picture=['GGR'])], [text('Done.')]])
    told = []
    agent.run('draw', Drawer(), client=client, log=lambda _: 0,
              starting=lambda name, arguments: told.append(arguments['picture']))
    assert told == [['GGR']]
