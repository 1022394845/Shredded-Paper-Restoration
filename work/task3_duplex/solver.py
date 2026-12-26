"""从两面配对扫描图恢复实体布局、选面和两面各自的可读列序。"""

import numpy as np

from shredrestore.matching.grid import profile_distance, seam_cost, text_pitch
from shredrestore.optimization.duplex import IncompleteChains, horizontal_paths, refine, row_order


def other_side(piece):
    return piece[:-1] + {"a": "b", "b": "a"}[piece[-1]]


def flip_evidence(pairs, axis):
    supported = {}
    for direction, edges in pairs.items():
        lookup = set(edges)
        supported[direction] = []
        for first, second in edges:
            back = (other_side(first), other_side(second))
            if (direction == "right") == (axis == "vertical"):
                back = back[::-1]
            if back in lookup:
                supported[direction].append((first, second))
    return supported


def solve(tiles, pairs, config, *, learned_cost=None):
    ids = sorted(tiles)
    count = config.rows * config.columns
    if not config.duplex or len(ids) != 2 * count or any(
        not a.endswith("a") or other_side(a) != b for a, b in zip(ids[::2], ids[1::2])
    ):
        raise ValueError("双面拼接要求每个实体有且仅有 a、b 两张面图")
    if config.width < 2 or config.height < 4:
        raise ValueError("碎片过小，无法计算接缝或行距")
    supported = flip_evidence(pairs, "vertical")
    alternate = flip_evidence(pairs, "horizontal")
    if sum(map(len, alternate.values())) > sum(map(len, supported.values())):
        raise ValueError("数据更支持上下翻页，当前求解器适用于附件 5 的左右翻页")

    pixels = np.stack([tiles[key] for key in ids])
    ink = (255 - pixels) / 255.0
    mask = pixels < config.ink_threshold
    profiles = mask.any(axis=2)
    pitch = text_pitch(profiles)
    rev = np.arange(len(ids)) ^ 1
    right = seam_cost(ink)
    if learned_cost is not None:
        # 双面重试时，按 sorted(tiles) 的顺序加入各面图的接缝代价。
        if learned_cost.shape != right.shape or not np.isfinite(learned_cost).all():
            raise ValueError("神经网络接缝代价应与全部面图一一对应")
        right += learned_cost
    down = seam_cost(ink.transpose(0, 2, 1))
    both = np.ix_(rev, rev)
    vertical = down + down[both]
    margin = ink[:, :, -10:].sum((1, 2)) + ink[rev, :, :10].sum((1, 2))
    distance = profile_distance(profiles)
    # 只接受完整的等长链。失败时通过调整投影权重重新匹配。
    for weight in (0.1, 0.05, 0.2, 0.0, 0.3):
        single = right + weight * distance
        horizontal = single + single[both].T
        chains = horizontal_paths(horizontal, margin, config.rows, config.columns)
        if chains is not None:
            break
    else:
        raise IncompleteChains("未得到完整等长双面行，请检查尺寸、方向及边界质量")
    grid, cost, gap = row_order(chains, down, profiles, mask, pitch)
    changes = refine(grid, horizontal, vertical, margin)
    back = grid[:, ::-1] ^ 1

    # 两面整体对换是等价解。用较小的左页边距命名 A，避免依赖原始编号。
    def naming_key(face):
        spans = mask.any(axis=1)[face].reshape(config.rows, -1)
        return int(spans.argmax(1).sum()), pixels[face[0, 0]].tobytes()

    if naming_key(back) < naming_key(grid):
        grid, back = back, grid
        for change in changes:
            change["first_col"], change["last_col"] = (
                config.columns + 1 - change["last_col"], config.columns + 1 - change["first_col"]
            )
    if sorted((grid // 2).ravel()) != list(range(count)):
        raise ValueError("实体碎片重复或缺失")
    pages = {key: np.asarray(ids)[face].tolist() for key, face in (("A", grid), ("B", back))}
    return {
        "stage": "ambiguous" if gap is not None and gap < 1e-6 else "restored",
        "physical_pieces": count, "flip_axis": "vertical", "supported": supported,
        "flip_evidence": {
            "vertical": {k: len(v) for k, v in supported.items()},
            "horizontal": {k: len(v) for k, v in alternate.items()},
        },
        "text_pitch_px": pitch, "projection_weight": weight,
        "row_order_cost": round(cost, 3), "row_order_gap": round(gap, 3) if gap is not None else None,
        "order": pages, "automatic_changes": changes, "manual_interventions": [],
        "horizontal_costs": horizontal[grid[:, :-1], grid[:, 1:]].round(3).tolist(),
        "vertical_costs": vertical[grid[:-1], grid[1:]].round(3).tolist(),
    }
