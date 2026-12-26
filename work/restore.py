"""统一运行五组附件，按导出清单打包复原图、矩阵和复核报告。"""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .task1_strip.main import main as strips
from .task2_grid.main import main as grids
from .task3_duplex.main import main as duplex

ROOT = Path(__file__).resolve().parents[1]


def deliverables(report):
    files = report["artifacts"]
    if "pages" in files:
        if not files["mirror_verified"]:
            raise ValueError("双面映射校验失败")
        yield files["pairs_csv"]
        pages = files["pages"].values()
    else:
        pages = [files]
    for page in pages:
        if not page["pixel_verified"]:
            raise ValueError("导出像素校验失败")
        yield from (page["page"], page["annotated"], page["order_csv"])
    if "preview" in report["review"]:
        yield report["review"]["preview"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", choices=("auto", "required", "off"), default="auto")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/release")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/review.pt")
    args = parser.parse_args()
    out = args.output_dir
    files = []
    pages, alerts = [], []
    summary = ["# 五组附件复原记录", "", "## 处理概览", "",
               "| 附件 | 输入图数 | 求解状态 | 复核状态 | CNN 初筛 | 注意力重排 | 提示 | 换位建议 |",
               "|---|---:|---|---|---:|---:|---:|---:|"]
    for i, task in enumerate((strips, grids, duplex), start=1):
        folder = out / f"task{i}"
        task(["--review", args.review, "--data-dir", str(args.data_dir),
              "--output-dir", str(folder), "--checkpoint", str(args.checkpoint)])
        for n in ((1, 2), (3, 4), (5,))[i-1]:
            path = folder / f"attachment{n}.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            files.append(path)
            files.extend(folder / name for name in deliverables(report))
            check = report["review"]
            artifacts = report["artifacts"]
            for side, page in artifacts.get("pages", {"": artifacts}).items():
                links = [(title, page[field]) for title, field in (
                    ("复原图", "page"), ("编号图", "annotated"), ("编号表", "order_csv")
                )]
                if "pairs_csv" in artifacts:
                    links.append(("双面坐标", artifacts["pairs_csv"]))
                if "preview" in check:
                    links.append(("复核图", check["preview"]))
                links.append(("求解报告", path.name))
                links = " · ".join(f"[{label}]({folder.name}/{file})" for label, file in links)
                pages.append(f"| 附件 {n}{side} | {links} |")
            for item in check.get("checks", []):
                if item.get("alert"):
                    alerts.append(f"| {n} | {item['row']} | {item['col']} | "
                                  f"{item['left']} → {item['right']} | "
                                  f"{item['local']['rank']} | {item['ranked']['rank']} |")
            scored = check["status"] in ("clear", "reviewed")
            summary.append(f"| {n} | {report['images']} | {report['result']['stage']} | "
                           f"{check['status']} | {check.get('screened', 0) if scored else '—'} | "
                           f"{check.get('reranked', '—')} | {check.get('alerts', '—')} | "
                           f"{len(check.get('proposals', [])) if scored else '—'} |")
    summary.extend(["", "六张复原图均已逐片回读校验。附件 5 通过两面互补及列镜像校验。",
                    "", "## 页面与文件", "", "| 页面 | 文件 |", "|---|---|", *pages])
    if alerts:
        summary.extend(["", "## 建议复查的接缝", "",
                        "行列从 1 开始，列号对应接缝左侧的碎片。双面页使用 A 面坐标。", "",
                        "| 附件 | 行 | 列 | 接缝 | CNN 名次 | 重排名次 |",
                        "|---|---:|---:|---|---:|---:|", *alerts])
    summary.extend(["", "## 阅读说明",
                    "", "clear 表示结构检查没有触发学习复核。reviewed 表示已调用网络。"
                    "disabled 表示主动关闭，unavailable 表示缺少权重或依赖。"
                    "unsupported_shape 表示尺寸不适合模型。ambiguous 表示应检查并列解或重试结果。", "",
                    "复核图左侧为当前接缝，其余三列为模型候选。橙色标出建议检查的位置。"
                    "复核排名只在当前行和选面内比较，不能直接解释为复原准确率。"])
    summary_path = out / "复原记录.md"
    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    files.append(summary_path)
    with ZipFile(out / "复原结果.zip", "w", ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(out))
    print(out / "复原结果.zip")


if __name__ == "__main__":
    main()
