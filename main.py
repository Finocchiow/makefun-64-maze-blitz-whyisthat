# 64-Maze Blitz solver (executor rewrite of Finocchiow's design).
# Bidirectional bitset BFS: one Python int holds the whole grid, one bit
# per cell, with a guard bit at each end of every row (stride C+2) so
# horizontal shifts cannot wrap between rows. Each level is a few C-level
# big-int operations. The shallower side expands first; when a frontier
# meets the other side's visited set, the answer uses the minimum depth
# on that side. Long corridors make level-by-level bitset work expensive,
# so past a per-side level budget we fall back to a deque BFS on a padded
# grid. Stdlib only. Reads /input/<id>.in, writes /output/<id>.out, with
# stdin/stdout fallback for local checks.

import os
import sys

# translate table: '#' (35) -> '0', every other byte -> '1'
_TABLE = bytearray(b"1" * 256)
_TABLE[35] = 48  # '0'
_TABLE = bytes(_TABLE)

_BUDGET = 600  # bitset levels per side before deque fallback


def _expand(frontier, stride):
    return ((frontier >> 1) | (frontier << 1)
            | (frontier >> stride) | (frontier << stride))


def _bitset_bfs(open_mask, start_bit, goal_bit, cols):
    """Shortest distance, -1 if unreachable, None if budget exceeded."""
    stride = cols + 2
    front = [start_bit, goal_bit]
    seen = [start_bit, goal_bit]
    levels = [[start_bit], [goal_bit]]
    depth = [0, 0]
    while True:
        side = 0 if depth[0] <= depth[1] else 1
        other = 1 - side
        new = _expand(front[side], stride) & open_mask & ~seen[side]
        if not new:
            return -1
        hit = new & seen[other]
        if hit:
            for i, lev in enumerate(levels[other]):
                if lev & hit:
                    return depth[side] + 1 + i
        seen[side] |= new
        front[side] = new
        levels[side].append(new)
        depth[side] += 1
        if depth[side] > _BUDGET:
            return None


def _deque_bfs(rows, nrows, cols, start, goal):
    """Level-by-level BFS on a '#'-padded flat grid."""
    width = cols + 2
    grid = (b"#" * width
            + b"".join(b"#" + row + b"#" for row in rows)
            + b"#" * width)
    s_idx = (start[0] + 1) * width + start[1] + 1
    e_idx = (goal[0] + 1) * width + goal[1] + 1
    dist = [-1] * len(grid)
    dist[s_idx] = 0
    queue = [s_idx]
    head = 0
    level = 0
    while head < len(queue):
        level += 1
        for _ in range(len(queue) - head):
            i = queue[head]
            head += 1
            for nb in (i - 1, i + 1, i - width, i + width):
                if grid[nb] != 35 and dist[nb] < 0:
                    if nb == e_idx:
                        return level
                    dist[nb] = level
                    queue.append(nb)
    return -1


def solve(data):
    toks = data.split()
    if not toks:
        return b""
    count = int(toks[0])
    idx = 1
    answers = []
    for _ in range(count):
        nrows = int(toks[idx])
        cols = int(toks[idx + 1])
        idx += 2
        rows = toks[idx:idx + nrows]
        idx += nrows
        stride = cols + 2
        open_mask = 0
        start_bit = goal_bit = 0
        start = goal = None
        for r, row in enumerate(rows):
            open_mask |= int(row.translate(_TABLE), 2) << (r * stride + 1)
            j = row.find(b"S")
            if j >= 0:
                start_bit = 1 << (r * stride + cols - j)
                start = (r, j)
            j = row.find(b"E")
            if j >= 0:
                goal_bit = 1 << (r * stride + cols - j)
                goal = (r, j)
        d = _bitset_bfs(open_mask, start_bit, goal_bit, cols)
        if d is None:
            d = _deque_bfs(rows, nrows, cols, start, goal)
        answers.append(str(d))
    return ("\n".join(answers) + "\n").encode()


def main():
    name = None
    if os.path.isdir("/input"):
        names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
        if names:
            name = names[0]
    if name is None:
        sys.stdout.buffer.write(solve(sys.stdin.buffer.read()))
        return
    with open(os.path.join("/input", name), "rb") as fh:
        result = solve(fh.read())
    os.makedirs("/output", exist_ok=True)
    with open(os.path.join("/output", name[:-3] + ".out"), "wb") as fh:
        fh.write(result)


if __name__ == "__main__":
    main()
