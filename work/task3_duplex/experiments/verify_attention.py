"""对全部跨实体水平接缝进行神经网络评分，重新求解双面布局。"""

import argparse
import json
from pathlib import Path

import numpy as np

from shredrestore.matching import baseline
from shredrestore.preprocessing import TaskConfig, load_tiles
from shredrestore.utils import write_report
from training.grid_attention import BATCH, HEIGHT, SEED, STEPS, WIDTH, train
from work.task3_duplex.solver import solve
import torch


ROOT = Path(__file__).resolve().parents[3]
WEIGHT = 4.0


@torch.inference_mode()
def score_all(model, tiles):
    """遍历 418 × 416 个有向边。推理不使用行序、选面结果或参考图。"""
    pixels = torch.from_numpy(np.stack([tiles[k] for k in sorted(tiles)]))
    count, height, width = pixels.shape
    windows = (1 - pixels.float() / 255).reshape(count, height // HEIGHT, HEIGHT, width)
    right = windows[:, :, :, -WIDTH:].contiguous()
    left = windows[:, :, :, :WIDTH].contiguous()
    scores = torch.zeros((count, count))
    entity = torch.arange(count) // 2
    src, dst = torch.where(entity[:, None] != entity[None, :])
    for i, j in zip(src.split(512), dst.split(512)):
        logits = model(right[i].flatten(0, 1), left[j].flatten(0, 1))
        scores[i, j] = logits.reshape(len(i), -1).sigmoid().mean(dim=1)
    return scores.numpy()


def rank_agreement(scores, layout, ids):
    """固定左片当前面，所有其他实体的两个可能面均是候选。"""
    index = {name: i for i, name in enumerate(ids)}
    rev = np.arange(len(ids)) ^ 1
    joint = scores + scores[np.ix_(rev, rev)].T
    ranks = []
    for row in layout:
        for key, right in zip(row, row[1:]):
            i, j = index[key], index[right]
            ranks.append(int(np.count_nonzero(
                (joint[i] >= joint[i, j]) & (rev // 2 != i // 2)
            )))
    return {"count": len(ranks), "top1": ranks.count(1), "top3": sum(r <= 3 for r in ranks),
            "ranks": ranks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--english-font", default="times.ttf")
    parser.add_argument("--chinese-font", default="simsun.ttc")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/task3")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    fonts = [
        (args.english_font, "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ ,.  "),
        (args.chinese_font, "计算机视觉与数学模型研究数据分析文字图像边缘纸张拼接复原算法判断方向顺序相邻位置。"),
    ]
    report = json.loads((args.output_dir / "attachment5.json").read_text("utf-8"))
    config = TaskConfig(**report["config"])
    tiles = load_tiles(args.data_dir / "attachment5", config)
    scores = score_all(train(fonts), tiles)
    result = solve(tiles, baseline(tiles, config), config, learned_cost=WEIGHT * (1 - scores))
    reference = report["result"]["order"]
    agreement = {key: int(np.count_nonzero(np.asarray(reference[key]) == result["order"][key]))
                 for key in reference}
    ranking = rank_agreement(scores, reference["A"], sorted(tiles))
    summary = {
        "seed": SEED, "steps": STEPS, "positive_batch": BATCH, "weight": WEIGHT,
        "fonts": [f[0] for f in fonts], "directed_pairs": len(tiles) * (len(tiles) - 2),
        "neural_only_right_neighbor": ranking, "hybrid_order": result["order"],
        "same_positions": agreement,
    }
    write_report(args.output_dir / "attention_check.json", summary)
    print("双面右邻排名", ranking["top1"], ranking["top3"], "/", ranking["count"])
    print("融合后布局一致位置数", agreement)


if __name__ == "__main__":
    main()
