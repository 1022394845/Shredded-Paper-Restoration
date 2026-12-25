"""从 [行, 列, 高, 宽] 的规则网格提取真实相邻边带。"""


def positive_bands(grid, direction, width=16):
    if width < 1 or width > min(grid.shape[-2:]):
        raise ValueError("边带宽度超出碎片尺寸")
    if direction == "right":
        a, b = grid[:, :-1, :, -width:], grid[:, 1:, :, :width]
    elif direction == "down":
        a, b = grid[:-1, :, -width:, :], grid[1:, :, :width, :]
    else:
        raise ValueError(direction)
    return a.reshape(-1, 1, *a.shape[-2:]), b.reshape(-1, 1, *b.shape[-2:])
