"""
A picture drawn with cubes on the table: a grid of cells, each a cube of a colour or empty.

The language model designs the picture; this module only checks it against what the gripper can
do and works out how to lay it. The grid is rows of letters as the user sees the table from their
side: R red, G green, B blue, Y yellow, '.' empty. The first row is the far side from the user
(near the robot), the first column the user's left.

The grid is the one outside input. parse() refuses an empty picture, one larger than MAX_ROWS by
MAX_COLS, a letter outside R, G, B, Y and '.', and a picture with no cubes; order() refuses a
filled 2 x 2 block and a picture with no order that leaves the fingers room; assign() refuses a
colour short of cubes. Each refusal is a DrawingError worded for the model to redraw.

Laying it: the open fingers come down on either side of a cube along one axis, so a cube cannot
go down between two cubes already down on different axes (one beside it, one above or below
it). Every 2 x 2 block of filled cells has a last cube in that position, whatever the order, so
none is possible; lines, corners and crossings are, with corners and crossings put down before
the cubes around them. order() finds such an order or says which cells make it impossible.
Diagonal neighbours do not matter: they stand clear of the fingers.
"""
import math

CUBE_SIZE = 0.05                    # m: the edge of every cube in the scene
STEP = CUBE_SIZE + 0.001            # m between cell centres, as shapes.STEP
# A cube that will not go down into its cell (a neighbour set a little off holds it up) is tried
# again NUDGE m further from its neighbours each time, up to NUDGE_TRIES times: steps of the 1 mm
# gap between cells, at most 5 mm off the grid.
NUDGE = 0.001
NUDGE_TRIES = 5     # up to 5 mm off the grid, see above
COLOURS = {'R': 'red', 'G': 'green', 'B': 'blue', 'Y': 'yellow'}   # the scene's cube colours
EMPTY = '.'                         # the letter for an empty cell
MAX_ROWS, MAX_COLS = 6, 7           # what fits between the cubes kept along the table's sides
SEARCH_LIMIT = 20000                # orders tried, so a picture with no order fails fast


class DrawingError(ValueError):
    """The picture cannot be laid: what is wrong, in words the model can act on."""


def parse(grid):
    """Return {(row, col): colour} of the filled cells of `grid`, a list of strings."""
    rows = [str(row).strip().upper() for row in grid if str(row).strip()]
    if not rows:
        raise DrawingError('the picture is empty')
    if len(rows) > MAX_ROWS or max(len(r) for r in rows) > MAX_COLS:
        raise DrawingError(f'the picture is {len(rows)} rows by {max(len(r) for r in rows)} '
                           f'columns; at most {MAX_ROWS} by {MAX_COLS} fit on the table')
    cells = {}
    for r, row in enumerate(rows):
        for c, letter in enumerate(row):
            if letter == EMPTY:
                continue
            if letter not in COLOURS:
                raise DrawingError(f"row {r + 1} has '{letter}': use R, G, B, Y or '.'")
            cells[(r, c)] = COLOURS[letter]
    if not cells:
        raise DrawingError('the picture has no cubes')
    return cells


def blocks(cells):
    """Return the top-left cells of every 2 x 2 block of filled cells."""
    return sorted((r, c) for r, c in cells
                  if {(r, c + 1), (r + 1, c), (r + 1, c + 1)} <= set(cells))


def fits(cell, placed):
    """Whether `cell` can go down: the cubes beside it already down are all on one axis."""
    r, c = cell
    across = (r, c - 1) in placed or (r, c + 1) in placed     # beside it along the row
    along = (r - 1, c) in placed or (r + 1, c) in placed      # above or below it
    return not (across and along)


def order(cells):
    """
    Return the filled cells in an order they can be put down in; DrawingError if there is none.

    Cells with neighbours on both axes (corners, crossings) go first, as they must come before
    the cubes around them; then a depth-first search with that preference backs up when stuck.
    """
    found = blocks(cells)
    if found:
        where = ', '.join(f'rows {r + 1}-{r + 2} and columns {c + 1}-{c + 2}' for r, c in found)
        raise DrawingError(f'a 2x2 block of cubes cannot be laid (the fingers need room on one '
                           f'side): {where}. Draw outlines and lines, not filled areas.')

    def needs_first(cell):
        r, c = cell
        across = (r, c - 1) in cells or (r, c + 1) in cells
        along = (r - 1, c) in cells or (r + 1, c) in cells
        return across and along

    preferred = sorted(cells, key=lambda cell: (not needs_first(cell), cell))
    tries = [0]

    def search(placed, done):
        if len(done) == len(cells):
            return done
        tries[0] += 1
        if tries[0] > SEARCH_LIMIT:
            return None
        for cell in preferred:
            if cell not in placed and fits(cell, placed):
                result = search(placed | {cell}, done + [cell])
                if result:
                    return result
        return None

    result = search(frozenset(), [])
    if result is None:
        raise DrawingError('no order lets every cube go down with room for the fingers')
    return result


def beside(cell, placed):
    """
    Return where a cube goes for `cell` (x, y on the grid), from where its neighbours are now.

    `placed` lists (cell, now) of the cubes already down: their grid spot and where the camera
    sees them. Each neighbour next to `cell` (one step along a row or column) says the cube goes
    at its own place plus the grid's step between them; the cube goes at the middle of what
    they say. With none next to it, at `cell`. A later pick can push a cube more than the 1 mm
    gap, so a cube set at its bare grid spot can overlap a neighbour.
    """
    said = [(now[0] + cell[0] - at[0], now[1] + cell[1] - at[1]) for at, now in placed
            if abs(math.dist(at[:2], cell[:2]) - STEP) < STEP / 4]
    if not said:
        return tuple(cell[:2])
    return (sum(s[0] for s in said) / len(said), sum(s[1] for s in said) / len(said))


def nudged(spot, neighbours, by):
    """
    Return `spot` moved `by` metres away from the cubes in `neighbours` next to it.

    Next to it: within one and a half cells (sides and corners). Away from the middle of them;
    with none next to it, or them all around it, the spot is kept.
    """
    near = [n for n in neighbours if 0 < math.dist(n[:2], spot[:2]) < 1.5 * STEP]
    if not near:
        return tuple(spot[:2])
    away = (spot[0] - sum(n[0] for n in near) / len(near),
            spot[1] - sum(n[1] for n in near) / len(near))
    length = math.hypot(*away)
    if length < 1e-6:
        return tuple(spot[:2])
    return (spot[0] + by * away[0] / length, spot[1] + by * away[1] / length)


def spots(cells, at):
    """Return {(row, col): (x, y)} in panda_link0, the picture centred on `at`."""
    rows = 1 + max(r for r, _ in cells)
    cols = 1 + max(c for _, c in cells)
    # The user faces the robot from across the table: their far side (row 0) is small x, their
    # left (column 0) negative y.
    return {(r, c): (at[0] + (r - (rows - 1) / 2) * STEP, at[1] + (c - (cols - 1) / 2) * STEP)
            for r, c in cells}


def assign(cells, cell_order, where, available):
    """
    Return the cube to put on each cell, in `cell_order`: of its colour, the nearest left.

    `where` is spots(); `available` maps cube names to (x, y). A colour short of cubes raises
    DrawingError.
    """
    need = {}
    for colour in cells.values():
        need[colour] = need.get(colour, 0) + 1
    have = {}
    for name in available:
        colour = name.split('_')[0]
        have[colour] = have.get(colour, 0) + 1
    short = [f'{n} {colour} (there are {have.get(colour, 0)})' for colour, n in need.items()
             if have.get(colour, 0) < n]
    if short:
        raise DrawingError(f'the picture needs {", ".join(short)}')
    left = dict(available)
    chosen = []
    for cell in cell_order:
        x, y = where[cell]
        name = min((n for n in left if n.split('_')[0] == cells[cell]),
                   key=lambda n: (left[n][0] - x) ** 2 + (left[n][1] - y) ** 2)
        chosen.append(name)
        del left[name]
    return chosen
