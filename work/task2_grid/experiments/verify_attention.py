"""独立复核行内接缝。用合成文字训练，不用碎片原文或求解结果训练。"""

import argparse
import json
from pathlib import Path

from shredrestore.preprocessing import TaskConfig, load_tiles
from shredrestore.utils import write_report
from training.grid_attention import BATCH, SEED, STEPS, audit, train
import torch

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--english-font", default="times.ttf")
    parser.add_argument("--chinese-font", default="simsun.ttc")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/task2")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    fonts = [
        (args.english_font, "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ ,.  "),
        (args.chinese_font, "计算机视觉与数学模型研究数据分析文字图像边缘纸张拼接复原算法判断方向顺序相邻位置。"),
    ]
    model = train(fonts)
    result = {"seed": SEED, "steps": STEPS, "batch_size": BATCH,
              "fonts": [name for name, _ in fonts], "pages": {}}
    for number in (3, 4):
        name = f"attachment{number}"
        page = json.loads((args.output_dir / f"{name}.json").read_text("utf-8"))
        tiles = load_tiles(args.data_dir / name, TaskConfig(**page["config"]))
        summary = audit(model, tiles, page["result"]["order"])
        result["pages"][name] = summary
        print(name, "Top-1", summary["top1"], "Top-3", summary["top3"], "/", summary["count"])
    write_report(args.output_dir / "attention_check.json", result)


if __name__ == "__main__":
    main()
