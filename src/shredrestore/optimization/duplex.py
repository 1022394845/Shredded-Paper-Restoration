"""双面纸的实体约束。面图成对存储，索引 i ^ 1 对应同一实体的另一面。"""

import numpy as np
from scipy.optimize import linear_sum_assignment


class IncompleteChains(ValueError):
    """常规指派未能覆盖所有实体并组成等长行。"""


def horizontal_paths(cost, margin, rows, columns):
    """把每个实体的两个物理侧边各用一次，抽取互不相交的横链。"""
    count = 2 * rows * columns
    rev = np.arange(count) ^ 1
    # 节点 i 表示面图 i 的右边。它连到 j 的右边，等价于正面 i 接 j^1。
    graph = np.full((count + 2 * rows,) * 2, np.inf)
    graph[:count, :count] = cost[:, rev]
    np.fill_diagonal(graph, np.inf)
    graph[np.arange(count), rev] = np.inf
    graph[:count, count:] = margin[:, None]
    graph[count:, :count] = margin
    _, partner = linear_sum_assignment(graph)
    # 线性指派是无向匹配的松弛。仅接受内部边成对互指、未匹配端点一致的解。
    link = partner[:count]
    inside = np.flatnonzero(link < count)
    if not np.array_equal(link[link[inside]], inside):
        return None
    used = np.zeros(rows * columns, dtype=bool)
    paths = []
    for end in np.flatnonzero(link >= count):
        if used[end // 2]:
            continue
        path = []
        side = end ^ 1
        while side < count:
            if used[side // 2]:
                return None
            path.append(side)
            used[side // 2] = True
            side = link[side] ^ 1
        if len(path) != columns:
            return None
        paths.append(path)
    if len(paths) != rows or not used.all():
        return None
    return np.asarray(paths)


def oriented_path(cost, start, finish):
    """每行有两个朝向，求最优顺序和除整页换面外的次优代价。"""
    n = len(start) // 2
    if not 1 <= n <= 15 or cost.shape != (2 * n, 2 * n):
        raise ValueError("朝向动态规划要求 1 至 15 组双面行")
    # 规定第 0 组只能使用状态 0，消除正反两面整体交换造成的重复解。
    dp = np.full((1 << n, 2 * n, 2), np.inf)
    parent = np.full((1 << n, 2 * n), -1, dtype=int)
    states = [0, *range(2, 2 * n)]
    for j in states:
        dp[1 << (j // 2), j, 0] = start[j]
    for mask in range(1, 1 << n):
        if mask.bit_count() < 2:
            continue
        for j in states:
            bit = 1 << (j // 2)
            if mask & bit:
                incoming = dp[mask ^ bit] + cost[:, j, None]
                dp[mask, j] = np.partition(incoming.ravel(), 1)[:2]
                parent[mask, j] = incoming[:, 0].argmin()

    final = dp[-1] + finish[:, None]
    best, second = np.partition(final.ravel(), 1)[:2]
    last = final[:, 0].argmin()
    mask = (1 << n) - 1
    order = []
    while mask:
        order.append(int(last))
        last, mask = parent[mask, last], mask ^ (1 << (last // 2))
    return order[::-1], float(best), float(second - best) if n > 1 else None


def row_order(chains, vertical, profiles, foreground, pitch):
    """在两个面同时度量跨行接缝、相邻文字行周期和版心边距。"""
    rows, columns = chains.shape
    states = np.stack((chains, chains[:, ::-1] ^ 1), axis=1).reshape(-1, columns)
    reverse = np.arange(2 * rows) ^ 1
    occupancy = profiles[states].mean(axis=1)
    period = np.abs(occupancy[:, None, -pitch:] - occupancy[None, :, :pitch]).sum(2)
    seams = vertical[states[:, None], states[None, :]].sum(2)

    # 在空白横切线上，比较文字左右外缘，避免错误地把后续整段翻面。
    spans = foreground.any(axis=1)[states].reshape(2 * rows, -1)
    margins = np.stack((spans.argmax(1), spans[:, ::-1].argmax(1)), axis=1)
    jumps = np.minimum((margins[:, None] - margins[None, :]) ** 2, 100).sum(2)
    single = seams + 10 * period + 5 * jumps
    transitions = single + single[np.ix_(reverse, reverse)]
    pair_ink = occupancy + occupancy[reverse]
    border = min(30, profiles.shape[1] // 4)
    start = pair_ink[:, :border].sum(1) * columns * 5
    finish = pair_ink[:, -border:].sum(1) * columns * 5
    path, best, gap = oriented_path(transitions, start, finish)
    return states[path], best, gap


def refine(grid, horizontal, vertical, margin):
    """反序并换面一个连续片段，只有双面总接缝代价严格下降才接受。"""
    n = grid.shape[1]
    first, last = np.triu_indices(n)
    col = np.arange(n)[None, :]
    flipped = (first[:, None] <= col) & (col <= last[:, None])
    index = np.where(flipped, (first + last)[:, None] - col, col)
    changes = []
    for _ in range(20):
        changed = False
        for k, row in enumerate(grid):
            variants = np.vstack((row, row[index] ^ flipped))
            values = horizontal[variants[:, :-1], variants[:, 1:]].sum(1)
            values += margin[variants[:, 0] ^ 1] + margin[variants[:, -1]]
            if k:
                values += vertical[grid[k - 1], variants].sum(1)
            if k + 1 < len(grid):
                values += vertical[variants, grid[k + 1]].sum(1)
            best = int(values.argmin())
            if values[best] < values[0] - 1e-6:
                grid[k] = variants[best]
                changes.append({
                    "row": k + 1, "first_col": int(first[best-1]) + 1,
                    "last_col": int(last[best-1]) + 1,
                    "decrease": round(float(values[0] - values[best]), 3),
                })
                changed = True
        if not changed:
            break
    return changes
