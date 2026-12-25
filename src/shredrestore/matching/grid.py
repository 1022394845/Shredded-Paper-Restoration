"""面向印刷体网格的接缝代价。值越小越连续。"""

import numpy as np


def seam_cost(ink):
    """比较右缘和左缘。输入为 [片数, 高, 宽] 的浮点墨迹强度。"""
    right, left = ink[:, :, -1], ink[:, :, 0]
    before = right - ink[:, :, -2]
    after = ink[:, :, 1] - left
    # 以相邻两列的灰度变化估计笔画在切口处延续的方向。
    # 按小批量广播，避免同时分配多个 209 × 209 × 180 张量。
    result = np.empty((len(ink), len(ink)))
    for offset in range(0, len(ink), 16):
        part = slice(offset, offset + 16)
        delta = right[part, None] - left[None]
        deviation = (np.abs(delta + before[part, None]) + np.abs(delta + after[None]))
        result[part] = np.abs(delta).sum(2) + 0.5 * (
            deviation.sum(2) - np.abs(before[part]).sum(1)[:, None] - np.abs(after).sum(1)
        )
    return np.maximum(0, result)


def profile_distance(profiles):
    """两块纸片逐扫描行的有无墨迹状态有多少处不同。"""
    x = profiles.astype(float)
    length = x.sum(axis=1)
    return length[:, None] + length[None, :] - 2 * (x @ x.T)


def text_pitch(profiles):
    """去均值的自相关估计文字行距，假设每片高度约覆盖 2 至 4.5 行。"""
    height = profiles.shape[1]
    x = profiles - profiles.mean(axis=1, keepdims=True)
    lags = range(max(1, round(height / 4.5)), height // 2 + 1)
    return max(lags, key=lambda k: (x[:, :-k] * x[:, k:]).mean())
