"""单面纵横切复原。输入编号仅用于标识图像。"""

import numpy as np

from shredrestore.matching.grid import profile_distance, seam_cost, text_pitch
from shredrestore.optimization.grid import assign_rows, repair_rows, sort_rows


def solve(tiles, pairs, config):
    if config.duplex or config.rows * config.columns != len(tiles):
        raise ValueError("单面碎片数应等于行数乘以列数")
    if not 2 <= config.rows <= 19 or not 2 <= config.columns <= 19:
        raise ValueError("本求解器支持 2 至 19 行、2 至 19 列")
    ids = sorted(tiles)
    pixels = np.stack([tiles[key] for key in ids])
    if pixels.shape[1] < 4 or pixels.shape[2] < 2:
        raise ValueError("碎片尺寸过小")
    profiles = (pixels < config.ink_threshold).any(axis=2)
    distance = profile_distance(profiles)
    pitch = text_pitch(profiles)
    ink = (255 - pixels) / 255.0
    horizontal = seam_cost(ink) + 0.1 * distance
    vertical = seam_cost(ink.transpose(0, 2, 1))
    start = ink[:, :, :10].sum(axis=(1, 2))
    finish = ink[:, :, -10:].sum(axis=(1, 2))
    groups, uncertain, lengths = assign_rows(
        horizontal, start, finish, distance, config.rows, config.columns
    )
    order, cost, second = sort_rows(groups, uncertain, profiles, vertical, pitch)
    grid = groups[order]
    repairs = repair_rows(grid, uncertain[order], horizontal, vertical, start, finish)
    if sorted(grid.ravel().tolist()) != list(range(len(ids))):
        raise ValueError("复原网格存在缺片或重复")
    matrix = np.asarray(ids)[grid].tolist()
    matches = {}
    for direction, seq in (("right", grid), ("down", grid.T)):
        edges = {(ids[i], ids[j]) for row in seq for i, j in zip(row, row[1:])}
        matches[direction] = len(edges.intersection(map(tuple, pairs[direction])))
    ambiguous = cost == second or any(item["gap"] == 0 for item in repairs)
    return {
        "stage": "ambiguous" if ambiguous else "restored",
        "order": matrix, "text_pitch_px": pitch, "row_order_cost": cost,
        "row_order_gap": second - cost, "initial_chain_lengths": [lengths[i] for i in order],
        "row_repairs": repairs, "mutual_agreements": matches,
        "horizontal_costs": horizontal[grid[:, :-1], grid[:, 1:]].round(3).tolist(),
        "vertical_costs": vertical[grid[:-1], grid[1:]].round(3).tolist(),
        "manual_interventions": [],
    }
