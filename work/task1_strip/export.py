"""导出原始灰度拼接、接缝定位图及编号清单。"""

import csv

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def annotated(page, order, seams):
    width, height = page.size
    step = width // len(order)
    bar = 46
    image = Image.new("RGB", (width, height + 2 * bar), "#132d44")
    image.paste(page, (0, bar))
    draw = ImageDraw.Draw(image, "RGBA")
    font = ImageFont.load_default(size=20)
    for pos, key in enumerate(order):
        x = pos * step
        for y in (0, height + bar):
            if pos % 2 == 1:
                draw.rectangle((x, y, x + step - 1, y + bar - 1), fill="#21445c")
            draw.text((x + step // 2, y + bar // 2), key, fill="white", anchor="mm", font=font)
        if pos:
            color = (0, 137, 142) if seams[pos - 1]["mutual_best"] else (211, 89, 20)
            draw.line((x, bar, x, height + bar - 1), fill=(*color, 115))
            for y, sign in ((bar, 1), (bar + height, -1)):
                draw.polygon([(x - 6, y), (x + 6, y), (x, y + sign * 9)], fill=color)
    return image


def export(report_path, tiles, result):
    order = result["order"]
    if len(order) != len(tiles) or set(order) != set(tiles):
        raise ValueError("复原顺序存在缺片或重复")
    page = Image.fromarray(np.concatenate([tiles[k] for k in order], axis=1))
    clean = report_path.with_suffix(".png")
    marked = report_path.with_name(report_path.stem + "_seams.png")
    manifest = report_path.with_name(report_path.stem + "_order.csv")
    page.save(clean)
    width = page.width // len(order)
    with Image.open(clean) as saved:
        pixels = np.asarray(saved)
        for pos, key in enumerate(order):
            if not np.array_equal(pixels[:, pos * width:(pos + 1) * width], tiles[key]):
                raise ValueError(f"导出后的纸条 {key} 与输入像素不符")
    annotated(page, order, result["seams"]).save(marked)
    with manifest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["从左起第几条", "源文件", "起始列(含)", "结束列(含)", "与右邻不同的像素行数"])
        for pos, key in enumerate(order):
            mismatch = result["seams"][pos]["different_rows"] if pos < len(order) - 1 else ""
            writer.writerow([pos + 1, key + ".bmp", pos * width, (pos + 1) * width - 1, mismatch])
    return {
        "page": clean.name, "annotated": marked.name, "order_csv": manifest.name,
        "size": list(page.size), "pixel_verified": True,
    }
