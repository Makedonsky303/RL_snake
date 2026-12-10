"""Non-learned planners: A* with a tail-reachability check, and a Hamiltonian cycle.

Both read the 4-channel grid observation (head, body, food, wall). They are
batch-capable like every other agent and know nothing about the environment's
internal state, so they can be compared with the learned agents on equal terms.

The Hamiltonian agent follows one fixed cycle through every cell, so it never
collides (given the standard start) but reaches food only when it happens to
lie ahead on the cycle. That makes it a lower bound on efficiency and an upper
bound on safety, exactly as described in the proposal.
"""

from __future__ import annotations

import heapq

import numpy as np

STRAIGHT, TURN_RIGHT, TURN_LEFT = 0, 1, 2
_TURN = (0, 1, 3)
_DELTA = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=np.int64)


def _decode(grid: np.ndarray):
    """Turn a batch of grid observations into head/food/body arrays.

    Returns (heads, foods, body, length): heads/foods are inner (r, c) ints,
    body is the (n, s, s) float tensor with the padded border removed, and
    length counts the snake cells.
    """
    grid = np.asarray(grid, dtype=np.float32)
    if grid.ndim == 3:
        grid = grid[None, ...]
    n, _, h, w = grid.shape
    s = h - 2

    def argmax_inner(channel: np.ndarray) -> np.ndarray:
        flat = channel.reshape(n, -1).argmax(axis=1)
        rows, cols = np.divmod(flat, w)
        return np.stack([rows - 1, cols - 1], axis=1)

    heads = argmax_inner(grid[:, 0])
    foods = argmax_inner(grid[:, 2])
    body = grid[:, 1][:, 1 : s + 1, 1 : s + 1]
    length = 1 + (body > 1e-6).sum(axis=(1, 2))
    return heads, foods, body, length


def _heading(head: np.ndarray, body: np.ndarray, length: np.ndarray) -> int:
    """Absolute heading from the neck (the body cell closest to the head)."""
    if int(length) <= 1:
        return 1
    flat = body.reshape(-1)
    neck_flat = int(flat.argmax())
    r, c = divmod(neck_flat, body.shape[1])
    delta = (int(head[0]) - r, int(head[1]) - c)
    for d, (dr, dc) in enumerate(_DELTA.tolist()):
        if (dr, dc) == delta:
            return d
    return 1


def _relative_action(heading: int, target: int) -> int:
    diff = (target - heading) % 4
    return {0: STRAIGHT, 1: TURN_RIGHT, 3: TURN_LEFT}.get(diff, STRAIGHT)


def _deadly_mask(body: np.ndarray, length: int) -> np.ndarray:
    """True where a body cell will still be occupied next step (value k > 1)."""
    k = np.rint(body * length).astype(np.int64)
    return k > 1


def _flood_size(start: tuple[int, int], blocked: np.ndarray, s: int) -> int:
    """Number of free cells reachable from `start` (4-neighbourhood)."""
    if not (0 <= start[0] < s and 0 <= start[1] < s):
        return 0
    seen = np.zeros((s, s), dtype=bool)
    stack = [start]
    seen[start] = True
    count = 0
    while stack:
        r, c = stack.pop()
        count += 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < s and 0 <= nc < s and not blocked[nr, nc] and not seen[nr, nc]:
                seen[nr, nc] = True
                stack.append((nr, nc))
    return count


def _astar(start, goal, blocked: np.ndarray, s: int):
    """Shortest 4-neighbour path from start to goal, or None."""
    if start == goal:
        return []
    open_heap = [(abs(start[0] - goal[0]) + abs(start[1] - goal[1]), 0, start)]
    came: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    cost = {start: 0}
    while open_heap:
        _, g, cur = heapq.heappop(open_heap)
        if cur == goal:
            path = []
            while cur != start:
                path.append(cur)
                cur = came[cur]  # type: ignore[assignment]
            path.reverse()
            return path
        if g > cost.get(cur, 1 << 30):
            continue
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cur[0] + dr, cur[1] + dc
            if not (0 <= nr < s and 0 <= nc < s):
                continue
            if blocked[nr, nc] and (nr, nc) != goal:
                continue
            nxt = (nr, nc)
            ng = g + 1
            if ng < cost.get(nxt, 1 << 30):
                cost[nxt] = ng
                came[nxt] = cur
                h = abs(nr - goal[0]) + abs(nc - goal[1])
                heapq.heappush(open_heap, (ng + h, ng, nxt))
    return None


class AStarAgent:
    """A* to the food, taking the step only if the tail stays reachable.

    The classic planning baseline: short-sighted A* alone walks into traps, so
    after the candidate step we flood-fill the free space and require it to fit
    the whole body. When no safe food path exists it makes the move that keeps
    the most space reachable.
    """

    def act(self, obs: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        grids = np.asarray(obs, dtype=np.float32)
        single = grids.ndim == 3
        if single:
            grids = grids[None, ...]
        heads, foods, body, lengths = _decode(grids)
        s = body.shape[1]
        batch = grids.shape[0]
        actions = np.zeros(batch, dtype=np.int64)

        for i in range(batch):
            actions[i] = self._act_one(heads[i], foods[i], body[i], int(lengths[i]), s, rng)

        return actions[0] if single else actions

    def _act_one(self, head, food, body, length, s, rng) -> int:
        heading = _heading(head, body, length)
        deadly = _deadly_mask(body, length)
        tail_cells = np.argwhere(np.rint(body * length).astype(np.int64) == 1)
        tail = tuple(tail_cells[0]) if len(tail_cells) else tuple(head)

        free = ~deadly.copy()
        free[tail] = True
        food_t = tuple(int(x) for x in food)
        path = _astar(tuple(int(x) for x in head), food_t, ~free, s)

        def legal_cell(direction: int):
            cell = (head[0] + _DELTA[direction][0], head[1] + _DELTA[direction][1])
            if not (0 <= cell[0] < s and 0 <= cell[1] < s):
                return None
            if deadly[cell[0], cell[1]]:
                return None
            return cell

        def tail_reachable(after_head) -> bool:
            blocked = deadly.copy()
            blocked[tuple(int(x) for x in head)] = True
            blocked[tail] = False
            return _flood_size(after_head, blocked, s) >= length

        if path:
            first = path[0]
            if tail_reachable(first):
                target = 0
                for direction in range(4):
                    if head[0] + _DELTA[direction][0] == first[0] and head[1] + _DELTA[direction][1] == first[1]:
                        target = direction
                        break
                diff = (target - heading) % 4
                if diff in (0, 1, 3):
                    return {0: STRAIGHT, 1: TURN_RIGHT, 3: TURN_LEFT}[diff]

        best_action, best_key = None, None
        for turn, action in zip(_TURN, (STRAIGHT, TURN_RIGHT, TURN_LEFT)):
            direction = (heading + turn) % 4
            cell = legal_cell(direction)
            if cell is None:
                continue
            blocked = deadly.copy()
            blocked[tuple(int(x) for x in head)] = True
            blocked[tail] = False
            room = _flood_size(cell, blocked, s)
            dist = abs(cell[0] - food_t[0]) + abs(cell[1] - food_t[1])
            key = (room, -dist)
            if best_key is None or key > best_key:
                best_action, best_key = action, key

        if best_action is not None:
            return best_action
        if rng is not None:
            return int(rng.integers(0, 3))
        return STRAIGHT


def _hamiltonian_cycle(s: int) -> list[tuple[int, int]]:
    """A cycle visiting every cell of an even s x s board exactly once."""
    if s % 2 != 0:
        raise ValueError("HamiltonianAgent needs an even grid size")
    path: list[tuple[int, int]] = []
    for r in range(s):
        cols = range(1, s) if r % 2 == 0 else range(s - 1, 0, -1)
        path.extend((r, c) for c in cols)
    path.append((s - 1, 0))
    path.extend((r, 0) for r in range(s - 2, -1, -1))
    return path


class HamiltonianAgent:
    """Follow a fixed cycle through every cell; never collides, rarely feeds."""

    def __init__(self) -> None:
        self._cache: dict[int, tuple[list[tuple[int, int]], dict[tuple[int, int], int]]] = {}

    def _cycle(self, s: int):
        if s not in self._cache:
            cycle = _hamiltonian_cycle(s)
            start = (s // 2, s // 2)
            pos = {cell: i for i, cell in enumerate(cycle)}
            successor = cycle[(pos[start] + 1) % len(cycle)]
            if successor != (start[0], start[1] + 1):
                cycle = list(reversed(cycle))
                pos = {cell: i for i, cell in enumerate(cycle)}
            self._cache[s] = (cycle, pos)
        return self._cache[s]

    def act(self, obs: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        grids = np.asarray(obs, dtype=np.float32)
        single = grids.ndim == 3
        if single:
            grids = grids[None, ...]
        heads, _, body, lengths = _decode(grids)
        s = body.shape[1]
        cycle, pos = self._cycle(s)
        actions = np.zeros(grids.shape[0], dtype=np.int64)
        for i in range(grids.shape[0]):
            head = (int(heads[i, 0]), int(heads[i, 1]))
            length = int(lengths[i])
            heading = _heading(heads[i], body[i], length)
            successor = cycle[(pos[head] + 1) % len(cycle)]
            action = self._action_to(head, heading, successor)
            actions[i] = action
        return actions[0] if single else actions

    @staticmethod
    def _action_to(head, heading, target) -> int:
        for turn, action in zip(_TURN, (STRAIGHT, TURN_RIGHT, TURN_LEFT)):
            direction = (heading + turn) % 4
            cell = (head[0] + int(_DELTA[direction][0]), head[1] + int(_DELTA[direction][1]))
            if cell == target:
                return action
        return STRAIGHT
