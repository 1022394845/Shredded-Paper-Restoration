"""从一张完整的二维灰度数组生成规则网格，保留行列索引。"""


def cut_grid(page, rows=11, columns=19):
    height, width = page.shape
    if rows < 1 or columns < 1 or height % rows or width % columns:
        raise ValueError("页面必须能被网格整除")
    blocks = page.reshape(rows, height // rows, columns, width // columns)
    return blocks.swapaxes(1, 2)
