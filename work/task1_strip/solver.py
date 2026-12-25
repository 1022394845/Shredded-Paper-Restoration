"""由整条接缝和页边的二值差异求全局最优纸条顺序。"""

import numpy as np

from shredrestore.optimization import single_chain
from shredrestore.optimization.path import held_karp


def solve(tiles, pairs, config):
    if config.rows != 1 or config.duplex or len(tiles) != config.columns:
        raise ValueError("任务一要求单面、单行，纸条数与列数相等")
    ids = sorted(tiles)
    left = np.stack([tiles[k][:, 0] for k in ids]) < config.ink_threshold
    right = np.stack([tiles[k][:, -1] for k in ids]) < config.ink_threshold
    # 比较每一对朝向固定的纸条，不用互选结果剪枝。
    cost = np.count_nonzero(right[:, None, :] != left[None, :, :], axis=2)
    start, finish = left.sum(axis=1), right.sum(axis=1)
    path, best, runner_up = held_karp(cost, start, finish)
    order = [ids[i] for i in path]
    mutual = set(pairs["right"])
    seams = [
        {
            "left": ids[i], "right": ids[j],
            "different_rows": int(cost[i, j]),
            "mutual_best": (ids[i], ids[j]) in mutual,
        }
        for i, j in zip(path, path[1:])
    ]
    return {
        "stage": "ambiguous" if runner_up == best else "restored",
        "algorithm": "held_karp", "order": order, "cost": best,
        "runner_up_cost": runner_up,
        "gap": None if runner_up is None else runner_up - best,
        "left_margin_ink": int(start[path[0]]), "right_margin_ink": int(finish[path[-1]]),
        "matches_mutual_chain": order == single_chain(ids, pairs["right"]),
        "seams": seams, "manual_interventions": [],
    }
