"""复原图、对照图和编号矩阵。图中标注放在纸片之外。"""

import csv

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def contact_sheet(page, order, width, height):
    label, gap, margin = 24, 2, 40
    stride_x, stride_y = width + gap, height + label
    w = margin + stride_x * len(order[0])
    h = margin + stride_y * len(order)
    sheet = Image.new("RGB", (w, h), "#102d40")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    for j in range(len(order[0])):
        draw.text((margin + j * stride_x + width // 2, margin // 2), f"C{j + 1:02}",
                  font=font, anchor="mm", fill="#91e2d4")
    for i, row in enumerate(order):
        y = margin + i * stride_y
        draw.text((margin // 2, y + stride_y // 2), f"R{i + 1:02}",
                  font=font, anchor="mm", fill="#91e2d4")
        for j, key in enumerate(row):
            x = margin + j * stride_x
            draw.rectangle((x, y, x + width - 1, y + label - 1),
                           fill="#165663" if (i + j) % 2 else "#224359")
            draw.text((x + width // 2, y + label // 2), key, font=font, anchor="mm", fill="white")
            region = (j * width, i * height, (j + 1) * width, (i + 1) * height)
            sheet.paste(page.crop(region), (x, y + label))
    return sheet


def export(report_path, tiles, result):
    order = result["order"]
    height, width = next(iter(tiles.values())).shape
    page = Image.fromarray(np.block([[tiles[key] for key in row] for row in order]))
    clean = report_path.with_suffix(".png")
    marked = report_path.with_name(report_path.stem + "_grid.png")
    manifest = report_path.with_name(report_path.stem + "_order.csv")
    page.save(clean)
    with Image.open(clean) as saved:
        pixels = np.asarray(saved)
        for i, row in enumerate(order):
            for j, key in enumerate(row):
                block = pixels[i * height:(i + 1) * height, j * width:(j + 1) * width]
                if not np.array_equal(block, tiles[key]):
                    raise ValueError(f"导出后碎片 {key} 与原始像素不一致")
    contact_sheet(page, order, width, height).save(marked)
    with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream).writerows(order)
    return {
        "page": clean.name, "annotated": marked.name, "order_csv": manifest.name,
        "size": list(page.size), "pixel_verified": True,
    }
