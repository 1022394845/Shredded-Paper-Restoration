"""导出两张朝向正确的页面及逐片物理对应表。"""

import csv

from shredrestore.utils.grid import export_grid

from .solver import other_side


def export(report_path, tiles, result):
    pages = result["order"]
    a, b = pages["A"], pages["B"]
    width = len(a[0])
    if len(a) != len(b) or any(len(row) != width for row in a + b):
        raise ValueError("双面网格形状不一致")
    mapping = []
    for i, row in enumerate(a):
        for j, key in enumerate(row):
            opposite = b[i][width - 1 - j]
            if other_side(key) != opposite:
                raise ValueError(f"碎片 {key} 与背面不匹配")
            mapping.append([key[:-1], i + 1, j + 1, key + ".bmp", i + 1, width - j, opposite + ".bmp"])
    if sorted(k for row in a + b for k in row) != sorted(tiles):
        raise ValueError("双面网格与输入面图清单不一致")
    files = {}
    for side, order in pages.items():
        stem = report_path.with_name(f"{report_path.stem}_{side}.json")
        files[side] = export_grid(stem, tiles, order)
    manifest = report_path.with_name(report_path.stem + "_pairs.csv")
    with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["实体编号", "A行", "A列", "A文件", "B行", "B列", "B文件"])
        writer.writerows(sorted(mapping))
    return {"pages": files, "pairs_csv": manifest.name, "mirror_verified": True}
