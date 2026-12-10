"""
Measure the language model on commands, with a FakeTable: are the cubes left as asked.

    python3 -m franka_isaac_moveit.agent_eval eval/agent_commands.yaml [results]

Each case starts from a fresh copy of its world; a case passes when every check holds on where
the cubes end up. Writes results/agent-<time>.jsonl as it goes and a .md table at the end.

The boundary: this module reads the cases YAML (its worlds and cases), an optional third
argument of case labels to run, and the blind judge's answer. A check it does not know stops the
run with a ValueError; the judge's answer is only searched for the case's words.
"""
from dataclasses import asdict, dataclass
import datetime
import itertools
import json
import math
import pathlib
import sys
import time

import anthropic
from franka_isaac_moveit.agent import MODEL, run, USAGE
from franka_isaac_moveit.fake_table import FakeTable
import yaml

SAME_SPOT = 0.010       # m: two positions this close are the same, a fifth of a cube's edge
CUBE_SIZE = 0.05        # m, a cube's edge, as on fake_table.FakeTable


@dataclass
class Outcome:
    label: str
    command: str
    passed: bool
    failed_checks: list
    answer: str
    calls: list
    seconds: float


def colour(name):
    return name.split('_')[0]


def rests_on(cubes, top, base):
    x, y, level = cubes[top]
    bx, by, blevel = cubes[base]
    return level == blevel + 1 and math.dist((x, y), (bx, by)) < CUBE_SIZE


def stacked(cubes, names):
    """Whether the cubes stand in one tower: one on the table, each other on one of them."""
    names = sorted(names, key=lambda n: cubes[n][2])
    return (len(names) > 0 and cubes[names[0]][2] == 0
            and all(cubes[n][2] == i and math.dist(cubes[n][:2], cubes[names[0]][:2]) < SAME_SPOT
                    for i, n in enumerate(names)))


def in_a_row(cubes, names):
    """Whether the cubes stand on the table side by side in a straight line, any order."""
    if any(cubes[n][2] != 0 for n in names) or len(names) < 2:
        return False
    for axis in (0, 1):
        other = 1 - axis
        if max(cubes[n][other] for n in names) - min(cubes[n][other] for n in names) > SAME_SPOT:
            continue
        line = sorted(cubes[n][axis] for n in names)
        gaps = [b - a for a, b in zip(line, line[1:])]
        if all(CUBE_SIZE - 0.002 <= gap <= CUBE_SIZE + SAME_SPOT for gap in gaps):
            return True
    return False


def of_colour(cubes):
    """Map each colour on the table to the names of its cubes."""
    return {c: [n for n in cubes if colour(n) == c] for c in {colour(n) for n in cubes}}


def in_order_row(cubes, names):
    """Whether the cubes stand in a row in the order named, the first and last at its ends."""
    if not in_a_row(cubes, names):
        return False
    ends = [cubes[n][:2] for n in names]
    return math.dist(ends[0], ends[-1]) > max(
        math.dist(ends[0], e) for e in ends[1:-1])     # in that order


def check_rests_on(value, cubes, before):
    return rests_on(cubes, *value)


def check_stacked(value, cubes, before):
    return stacked(cubes, of_colour(cubes)[value])


def check_stacked_by_colour(value, cubes, before):
    return all(stacked(cubes, names) for names in of_colour(cubes).values())


def check_row(value, cubes, before):
    return in_a_row(cubes, of_colour(cubes)[value])


def check_row_colours(value, cubes, before):
    of = of_colour(cubes)
    return any(in_order_row(cubes, list(names))
               for names in itertools.product(*(of.get(c, []) for c in value)))


def check_each_on(value, cubes, before):
    top, base = value
    of = of_colour(cubes)
    return all(any(rests_on(cubes, t, b) for t in of.get(top, [])) for b in of[base])


def check_any_on(value, cubes, before):
    top, base = value
    of = of_colour(cubes)
    return any(rests_on(cubes, t, b) for t in of.get(top, []) for b in of.get(base, []))


def check_y_below(value, cubes, before):
    name, y = value
    return cubes[name][1] <= y


def check_y_above(value, cubes, before):
    name, y = value
    return cubes[name][1] >= y


def check_across(value, cubes, before):
    return any(level == 1 and sum(
        1 for b, (bx, by, bl) in cubes.items()
        if bl == 0 and math.dist((x, y), (bx, by)) < CUBE_SIZE * 0.75) == 2
        for x, y, level in cubes.values())


def check_swapped(value, cubes, before):
    a, b = value
    return (math.dist(cubes[a][:2], before[b][:2]) < SAME_SPOT
            and math.dist(cubes[b][:2], before[a][:2]) < SAME_SPOT)


def check_looks_like(value, cubes, before):
    """Ask a blind judge what the moved cubes picture, and look for the words."""
    answer = name_the_picture(picture_of(cubes, before))
    check.last_guess = answer
    return any(word.lower() in answer.lower() for word in value)


def check_unchanged(value, cubes, before):
    return all(math.dist(cubes[n][:2], before[n][:2]) < 1e-9 and cubes[n][2] == before[n][2]
               for n in cubes)


# Each check of the YAML, by name: its value, the cubes now and before -> whether it holds.
CHECKS = {'rests_on': check_rests_on, 'stacked': check_stacked,
          'stacked_by_colour': check_stacked_by_colour, 'row': check_row,
          'row_colours': check_row_colours, 'each_on': check_each_on, 'any_on': check_any_on,
          'y_below': check_y_below, 'y_above': check_y_above, 'across': check_across,
          'swapped': check_swapped, 'looks_like': check_looks_like,
          'unchanged': check_unchanged}


def check(item, cubes, before):
    """Whether one check holds; `item` is a name or a one-key dict, as in the YAML."""
    kind, value = (item, None) if isinstance(item, str) else next(iter(item.items()))
    if kind not in CHECKS:
        raise ValueError(f'no check called {kind}')
    return CHECKS[kind](value, cubes, before)


def picture_of(cubes, before):
    """
    Return the cubes moved onto the table, as rows of letters seen from the user's side.

    Rows run from the far side (small x) to the user, columns from the user's left (negative y),
    as drawing.py lays them.
    """
    moved = {n: v for n, v in cubes.items()
             if v[2] == 0 and math.dist(v[:2], before[n][:2]) > 1e-6}
    if not moved:
        return []
    x0 = min(v[0] for v in moved.values())
    y0 = min(v[1] for v in moved.values())
    step = CUBE_SIZE + 0.001
    cells = {(round((v[0] - x0) / step), round((v[1] - y0) / step)): colour(n)[0].upper()
             for n, v in moved.items()}
    rows = 1 + max(r for r, _ in cells)
    cols = 1 + max(c for _, c in cells)
    return [''.join(cells.get((r, c), '.') for c in range(cols)) for r in range(rows)]


def name_the_picture(rows, model=MODEL):
    """Ask a model that was not told what was asked for what the picture shows."""
    if not rows:
        return 'nothing'
    text = '\n'.join(rows)
    response = anthropic.Anthropic().messages.create(
        model=model, max_tokens=2000, output_config={'effort': 'low'},
        messages=[{'role': 'user', 'content': (
            'These are coloured cubes lying on a table, seen from above by a person at the bottom '
            'edge of this grid (R red, G green, B blue, Y yellow, . empty):\n\n' + text +
            '\n\nWhat does the picture show? Answer in a few words.')}])
    return ' '.join(b.text for b in response.content if b.type == 'text').strip()


def evaluate(case, worlds, log=print):
    table = FakeTable(worlds[case['world']])
    before = {n: list(v) for n, v in table.cubes.items()}
    start = time.monotonic()
    answer, calls = run(case['command'], table, log=lambda line: log(f'   {line}'))
    failed = [c for c in case['checks'] if not check(c, table.cubes, before)]
    if any('looks_like' in c for c in case['checks'] if isinstance(c, dict)):
        log(f'   picture: {picture_of(table.cubes, before)}; a blind judge sees: '
            f'{getattr(check, "last_guess", "")}')
    if answer.startswith('stopped'):    # the cubes may be right, but the model did not know
        failed.append('finished by itself')
    return Outcome(case['label'], case['command'], not failed, failed, answer, calls,
                   round(time.monotonic() - start, 1))


def table_md(outcomes, model):
    passed = sum(o.passed for o in outcomes)
    lines = [f'# Agent: {model}', '', f'{passed} / {len(outcomes)} commands done as asked', '',
             '| case | command | done | tool calls | seconds | answer |',
             '|---|---|---|---|---|---|']
    lines += [f'| {o.label} | {o.command} | {"yes" if o.passed else "no"} | {len(o.calls)} '
              f'| {o.seconds} | {o.answer.replace("|", "/")[:120]} |' for o in outcomes]
    return '\n'.join(lines) + '\n'


def main():
    spec = yaml.safe_load(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))
    out = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else 'results')
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'agent-{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}'
    only = sys.argv[3].split(',') if len(sys.argv) > 3 else None
    outcomes = []
    for case in spec['cases']:
        if only and case['label'] not in only:
            continue
        print(f'{case["label"]}: {case["command"]}', flush=True)
        outcome = evaluate(case, spec['worlds'])
        outcomes.append(outcome)
        print(f'   -> {"PASS" if outcome.passed else "FAIL " + str(outcome.failed_checks)} '
              f'in {outcome.seconds} s: {outcome.answer[:100]}', flush=True)
        with path.with_suffix('.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(asdict(outcome)) + '\n')
    path.with_suffix('.md').write_text(table_md(outcomes, MODEL), encoding='utf-8')
    print(f'{sum(o.passed for o in outcomes)} / {len(outcomes)} passed; wrote {path}.md')
    print(f'{USAGE["requests"]} requests, {USAGE["input_tokens"]} input and '
          f'{USAGE["output_tokens"]} output tokens')


if __name__ == '__main__':
    main()
