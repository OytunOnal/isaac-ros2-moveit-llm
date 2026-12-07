"""
Measure the language model on commands, with a FakeTable: are the cubes left as asked.

    python3 -m franka_isaac_moveit.agent_eval eval/agent_commands.yaml [results]

Each case starts from a fresh copy of its world; a case passes when every check holds on where
the cubes end up. Writes results/agent-<time>.jsonl as it goes and a .md table at the end.
"""
from dataclasses import asdict, dataclass
import datetime
import itertools
import json
import math
import pathlib
import sys
import time

from franka_isaac_moveit.agent import FakeTable, MODEL, run, USAGE
import yaml

SAME_SPOT = 0.010       # m: two positions this close are the same
CUBE_SIZE = 0.05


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


def check(item, cubes, before):
    """Whether one check holds; `item` is a name or a one-key dict, as in the YAML."""
    kind, value = (item, None) if isinstance(item, str) else next(iter(item.items()))
    of = {c: [n for n in cubes if colour(n) == c] for c in {colour(n) for n in cubes}}
    if kind == 'rests_on':
        return rests_on(cubes, *value)
    if kind == 'stacked':
        return stacked(cubes, of[value])
    if kind == 'stacked_by_colour':
        return all(stacked(cubes, names) for names in of.values())
    if kind == 'row':
        return in_a_row(cubes, of[value])
    if kind == 'row_colours':
        for names in itertools.product(*(of.get(c, []) for c in value)):
            if in_a_row(cubes, list(names)):
                ends = [cubes[n][:2] for n in names]
                if math.dist(ends[0], ends[-1]) > max(
                        math.dist(ends[0], e) for e in ends[1:-1]):     # in that order
                    return True
        return False
    if kind == 'each_on':
        top, base = value
        return all(any(rests_on(cubes, t, b) for t in of.get(top, [])) for b in of[base])
    if kind == 'any_on':
        top, base = value
        return any(rests_on(cubes, t, b) for t in of.get(top, []) for b in of.get(base, []))
    if kind == 'y_below':
        name, y = value
        return cubes[name][1] <= y
    if kind == 'y_above':
        name, y = value
        return cubes[name][1] >= y
    if kind == 'across':
        return any(level == 1 and sum(
            1 for b, (bx, by, bl) in cubes.items()
            if bl == 0 and math.dist((x, y), (bx, by)) < CUBE_SIZE * 0.75) == 2
            for x, y, level in cubes.values())
    if kind == 'swapped':
        a, b = value
        return (math.dist(cubes[a][:2], before[b][:2]) < SAME_SPOT
                and math.dist(cubes[b][:2], before[a][:2]) < SAME_SPOT)
    if kind == 'unchanged':
        return all(math.dist(cubes[n][:2], before[n][:2]) < 1e-9 and cubes[n][2] == before[n][2]
                   for n in cubes)
    raise ValueError(f'no check called {kind}')


def evaluate(case, worlds, log=print):
    table = FakeTable(worlds[case['world']])
    before = {n: list(v) for n, v in table.cubes.items()}
    start = time.monotonic()
    answer, calls = run(case['command'], table, log=lambda line: log(f'   {line}'))
    failed = [c for c in case['checks'] if not check(c, table.cubes, before)]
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
