"""网格行分组及带上下文的排序。"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .path import held_karp


def _uncross(chains, horizontal, distance, columns):
    """两行中途错接时交换尾段。每一步至少消除一条过长链。"""
    def spread(row):
        return distance[np.ix_(row, row)].sum() / len(row)

    while True:
        options = []
        for i, long in enumerate(chains):
            if len(long) <= columns:
                continue
            for j, short in enumerate(chains):
                if len(short) >= columns or len(short) + len(long) > 2 * columns:
                    continue
                old = spread(long) + spread(short)
                for a in range(1, len(long)):
                    for b in range(1, len(short)):
                        if max(a + len(short) - b, b + len(long) - a) > columns:
                            continue
                        p, q = long[a-1:a+1]
                        s, t = short[b-1:b+1]
                        delta = (horizontal[p, t] + horizontal[s, q]
                                 - horizontal[p, q] - horizontal[s, t])
                        new = spread(long[:a] + short[b:]) + spread(short[:b] + long[a:])
                        options.append((delta + 0.1 * (new - old), i, j, a, b))
        if not options:
            return
        _, i, j, a, b = min(options)
        chains[i][a:], chains[j][b:] = chains[j][b:], chains[i][a:]


def assign_rows(horizontal, start, finish, distance, rows, columns):
    """加虚拟首尾节点做指派，再补齐不足列数的链。"""
    count = len(horizontal)
    matrix = np.full((count + rows, count + rows), np.inf)
    matrix[:count, :count] = horizontal
    np.fill_diagonal(matrix, np.inf)
    matrix[count:, :count] = start
    matrix[:count, count:] = finish[:, None]
    _, successor = linear_sum_assignment(matrix)
    chains = []
    seen = np.zeros(count, dtype=bool)
    for first in successor[count:]:
        row = []
        i = first
        while i < count and not seen[i]:
            row.append(int(i))
            seen[i] = True
            i = successor[i]
        chains.append(row)

    # 与虚拟页边不连通的环没有固定起点。超长链保留与本行投影最接近的片。
    original_lengths = [len(chain) for chain in chains]
    _uncross(chains, horizontal, distance, columns)
    repair = np.array([len(chain) != columns for chain in chains])
    for k, row in enumerate(chains):
        if len(row) > columns:
            penalty = distance[np.ix_(row, row)].mean(axis=1)
            keep = np.sort(np.argsort(penalty)[:columns])
            seen[row] = False
            chains[k] = [row[idx] for idx in keep]
            seen[chains[k]] = True
    free = np.flatnonzero(~seen)
    missing = np.repeat(np.arange(rows), [columns - len(c) for c in chains])
    if free.size:
        differences = np.stack([
            distance[np.ix_(free, row)].mean(axis=1) for row in chains
        ], axis=1)
        _, slots = linear_sum_assignment(differences[:, missing])
        for i, row in zip(free, missing[slots]):
            chains[row].append(int(i))
    return np.array(chains), repair, original_lengths


def sort_rows(groups, uncertain, profiles, vertical, pitch):
    """合并整行竖向接缝与跨行的文字周期，计算全局行序。"""
    occupancy = profiles[groups].mean(axis=1)
    period_error = np.abs(
        occupancy[:, None, -pitch:] - occupancy[None, :, :pitch]
    ).sum(axis=2)
    seams = vertical[groups[:, None], groups[None, :]].sum(axis=2)
    for i, upper in enumerate(groups):
        for j, lower in enumerate(groups):
            if uncertain[i] or uncertain[j]:
                # 此时仅知道行成员，对未知列序先使用最小配对代价作为下界。
                block = vertical[np.ix_(upper, lower)]
                seams[i, j] = block[linear_sum_assignment(block)].sum()
    border = min(30, profiles.shape[1] // 4)
    top = occupancy[:, :border].sum(axis=1) * groups.shape[1] * 5
    bottom = occupancy[:, -border:].sum(axis=1) * groups.shape[1] * 5
    costs = seams + 10 * period_error
    return held_karp(*(np.rint(v).astype(int) for v in (costs, top, bottom)))


def repair_rows(grid, uncertain, horizontal, vertical, start, finish):
    """固定其他行，将上下接缝作为位置代价，重排未形成完整链的行。"""
    notes = []
    for k in np.flatnonzero(uncertain):
        row = grid[k]
        position = np.zeros((len(row), len(row)))
        if k > 0:
            position += vertical[np.ix_(grid[k - 1], row)]
        if k + 1 < len(grid):
            position += vertical[np.ix_(row, grid[k + 1])].T
        path, best, second = held_karp(
            _scaled(horizontal[np.ix_(row, row)]), _scaled(start[row]), _scaled(finish[row]),
            position_cost=_scaled(position),
        )
        grid[k] = row[path]
        notes.append({"row": int(k) + 1, "cost": best / 100,
                      "gap": (second - best) / 100 if second is not None else None})
    return notes


def _scaled(cost):
    return np.rint(cost * 100).astype(int)
