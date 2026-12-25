"""包含两端页边代价的有向开放路径精确求解。"""

import numpy as np


def held_karp(cost, start, finish, *, position_cost=None):
    """返回最优排列、总代价、次优排列代价。可附加 [位置, 节点] 的代价。"""
    cost, start, finish = map(np.asarray, (cost, start, finish))
    n = len(cost)
    if not 1 <= n <= 19:
        raise ValueError("精确排序适用于 1 至 19 条，状态空间随条数指数增长")
    if cost.shape != (n, n) or start.shape != (n,) or finish.shape != (n,):
        raise ValueError("接缝矩阵或页边代价维度不符")
    inf = 1 << 30
    position = (np.zeros((n, n), dtype=np.int32) if position_cost is None
                else np.asarray(position_cost))
    if position.shape != (n, n):
        raise ValueError("位置代价维度不符")
    for values in (cost, start, finish, position):
        if (values.dtype.kind not in "iu" or values.min() < 0
                or int(values.max()) * (n + 1) >= inf):
            raise ValueError("代价必须是非负整数且路径代价小于 2^30")
    cost, start, finish = (v.astype(np.int32) for v in (cost, start, finish))
    position = position.astype(np.int32)
    if (int(cost.max()) * (n - 1) + int(start.max()) + int(finish.max())
            + int(position.max()) * n >= inf):
        raise ValueError("总路径代价必须小于 2^30")
    # dp[集合, 末条, 名次]。仅保留前两名即可区分唯一最优与并列最优。
    dp = np.full((1 << n, n, 2), inf, dtype=np.int32)
    indices = np.arange(n)
    dp[1 << indices, indices, 0] = start + position[0]
    sizes = np.fromiter(map(int.bit_count, range(1 << n)), dtype=np.uint8)
    for size in range(1, n):
        layer = np.flatnonzero(sizes == size)
        for j in range(n):
            bit = 1 << j
            prev = layer[(layer & bit) == 0]
            # 分块限制临时数组大小。每个前驱的两条路径都可能进入前两名。
            for offset in range(0, len(prev), 8192):
                masks = prev[offset:offset + 8192]
                values = dp[masks] + cost[:, j, None]
                options = values.reshape(len(masks), 2 * n)
                options.partition(1, axis=1)
                dp[masks | bit, j] = np.minimum(options[:, :2] + position[size, j], inf)

    end_cost = dp[-1] + finish[:, None]
    best, runner_up = np.partition(end_cost.ravel(), 1)[:2]
    last = int(end_cost[:, 0].argmin())
    order = [last]
    remaining = (1 << n) - 1
    while remaining != 1 << last:
        remaining ^= 1 << last
        last = int((dp[remaining, :, 0] + cost[:, last]).argmin())
        order.append(last)
    return order[::-1], int(best), int(runner_up) if n > 1 else None
