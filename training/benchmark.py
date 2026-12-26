"""独立整页与局部评分实验。合成真值不传给整页求解器。"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from shredrestore.matching import baseline
from shredrestore.matching.grid import profile_distance, seam_cost
from shredrestore.models.inference import ReviewModels
from shredrestore.preprocessing import TaskConfig
from shredrestore.review import review, solve_with_recovery
from shredrestore.utils import write_report
from training.synthetic import cut_grid, page, scramble
from work.task1_strip import solver as strip
from work.task2_grid import solver as grid
from work.task3_duplex import solver as duplex
import torch


ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"validation": (12101, "simhei.ttf", "arial.ttf"),
          "development": (92801, "simkai.ttf", "georgia.ttf"),
          "test": (37651, "msyh.ttc", "tahoma.ttf")}


def measures(pred, truth):
    def edges(g):
        return {(a, b) for row in g for a, b in zip(row, row[1:])}
    return {"positions": int((pred == truth).sum()), "total": int(truth.size),
            "right": len(edges(pred) & edges(truth)), "down": len(edges(pred.T) & edges(truth.T)),
            "rows_exact": int((pred == truth).all(1).sum()), "exact": bool(np.array_equal(pred, truth))}


def whole(pages, rows, seed, models):
    cfg = TaskConfig([1], rows, 19, 72, 1980 // rows, len(pages) == 2, 128)
    tiles, truth = scramble(pages, cfg, seed)
    solver = duplex if cfg.duplex else strip if rows == 1 else grid
    start = perf_counter()
    try:
        pairs = baseline(tiles, cfg)
        result = solve_with_recovery(solver.solve, tiles, pairs, cfg, lambda: models)
    except ValueError as exc:
        return {"error": str(exc), "exact": False, "seconds": round(perf_counter()-start, 3)}
    seconds = round(perf_counter()-start, 3)
    start = perf_counter()
    assessment = review(tiles, result, pairs, cfg, models)
    info = {k: assessment[k] for k in ("screened", "reranked", "alerts")}
    info["changes"] = len(assessment["proposals"])
    info["seconds"] = round(perf_counter()-start, 3)
    metrics = compare_order(result["order"], cfg, truth)
    if "candidate_order" in assessment:
        info["candidate_faces"] = compare_order(assessment["candidate_order"], cfg, truth)
    actual = result["order"]["A"] if cfg.duplex else np.asarray(result["order"]).reshape(rows, -1)
    true_edges = {(a, b) for page in truth for row in page for a, b in zip(row, row[1:])}
    errors = {(a, b) for row in actual for a, b in zip(row, row[1:])} - true_edges
    alerts = {(j["left"], j["right"]) for j in assessment["checks"] if j.get("alert")}
    info.update(wrong_edges=len(errors), detected=len(errors & alerts), false_alerts=len(alerts-errors))
    return {"seconds": seconds, "exact": all(m["exact"] for m in metrics), "faces": metrics,
            "recovery": result.get("recovery"), "review": info}


def compare_order(order, cfg, truth):
    if cfg.duplex:
        pred = [np.asarray(order[s]) for s in ("A", "B")]
        if (pred[0] == truth[1]).sum() > (pred[0] == truth[0]).sum():
            pred.reverse()
    else:
        pred = [np.asarray(order).reshape(cfg.rows, -1)]
    return [measures(a, b) for a, b in zip(pred, truth)]


def evaluate(blocks, models):
    """真值行内的局部对照，构造错误接缝时跳过一片，候选集合保持不变。"""
    totals = {}
    for row in blocks:
        cost = seam_cost((255 - row) / 255.) + 0.1 * profile_distance((row < 128).any(axis=2))
        scores = {"visual": -cost}
        pairs = [(i, j) for i in range(18) for j in range(19) if i != j]
        start = perf_counter()
        for name in models.models:
            values = models.score(row, pairs, [name])[name]
            matrix = np.full((19, 19), -np.inf)
            matrix[tuple(zip(*pairs))] = values
            scores[name] = matrix
            totals.setdefault(name, {"seconds": 0})["seconds"] += perf_counter() - start
            start = perf_counter()
        for name, matrix in scores.items():
            np.fill_diagonal(matrix, -np.inf)
            item = totals.setdefault(name, {})
            for offset in (1, 2):
                rank = (matrix[:-offset] >= matrix.diagonal(offset)[:, None]).sum(axis=1)
                counts = ({"top1": (rank == 1).sum(), "false_alerts": (rank > 3).sum()}
                          if offset == 1 else {"detected": (rank > 3).sum()})
                for key, value in counts.items():
                    item[key] = item.get(key, 0) + int(value)
    for item in totals.values():
        if "seconds" in item:
            item["seconds"] = round(item["seconds"], 3)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/review.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/research/benchmark.json")
    parser.add_argument("--split", choices=SPLITS)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    models = ReviewModels(args.checkpoint)
    report = {"model": models.info, "splits": {}}
    for split, (seed, zh, en) in SPLITS.items():
        if args.split and args.split != split:
            continue
        pages = [page(seed+i, f, i % 2 == 0 and i < 4)
                 for i, f in enumerate([zh, en, zh, en, en, en])]
        cases = {"strip_zh": whole(pages[:1], 1, seed, models),
                 "strip_en": whole(pages[1:2], 1, seed+1, models),
                 "grid_zh": whole(pages[2:3], 11, seed+2, models),
                 "grid_en": whole(pages[3:4], 11, seed+3, models),
                 "duplex": whole(pages[4:], 11, seed+4, models)}
        blocks = np.concatenate([cut_grid(p) for p in pages[2:4]])
        rng = np.random.default_rng(seed + 6)
        noisy = np.clip(blocks + rng.normal(0, 12, blocks.shape), 0, 255).round().astype(np.uint8)
        scores = {k: evaluate(v, models) for k, v in
                  (("clean", blocks), ("noise", noisy), ("crop", blocks[..., 1:-1]))}
        report["splits"][split] = {"seed": seed, "fonts": [zh, en], "whole": cases,
                                    "positive": 396, "negative": 374, "ranking": scores}
        print(split, cases, scores, flush=True)
    write_report(args.output, report)


if __name__ == "__main__":
    main()
