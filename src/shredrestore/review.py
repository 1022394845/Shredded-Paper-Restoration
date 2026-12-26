"""在原始求解之后分级复核水平接缝。建议布局单独保存，不覆写已验收的页面。"""

from copy import deepcopy
from functools import cached_property
from importlib.util import find_spec

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .matching.grid import profile_distance, seam_cost
from .optimization.duplex import IncompleteChains


def solve_with_recovery(solve, tiles, pairs, cfg, load_models):
    """仅在双面等长行构建失败时，使用全体跨实体 CNN 分数重试一次。"""
    try:
        return solve(tiles, pairs, cfg)
    except IncompleteChains:
        if not cfg.duplex or cfg.height % 60 or cfg.width < 8:
            raise
        models = load_models()
        if models is None:
            raise
    ids = sorted(tiles)
    entity = np.arange(len(ids)) // 2
    i, j = np.where(entity[:, None] != entity[None, :])
    edges = [(ids[a], ids[b]) for a, b in zip(i, j)]
    logits = models.score(tiles, edges, ["local"])["local"]
    penalty = np.zeros((len(ids), len(ids)))
    penalty[i, j] = 10 / (1 + np.exp(np.clip(logits, -60, 60)))
    result = solve(tiles, pairs, cfg, learned_cost=penalty)
    result["recovery"] = {"reason": "incomplete_chains", "scorer": "local",
                          "weight": 10, "pairs": len(edges)}
    result["stage"] = "ambiguous"
    return result


def _sides(result, cfg):
    order = result["order"]
    if cfg.duplex:
        return [order["A"], order["B"]]
    return [[order] if cfg.rows == 1 else order]


def _jobs(faces, result, pairs, cfg):
    mutual = set(map(tuple, pairs["right"]))
    repairs = {r["row"] for r in result.get("row_repairs", []) + result.get("automatic_changes", [])}
    for r, row in enumerate(faces[0]):
        for c, (a, b) in enumerate(zip(row, row[1:])):
            reasons = []
            if (a, b) not in mutual:
                reasons.append("not_mutual")
            if cfg.duplex:
                back = faces[1][r]
                if (back[-c-2], back[-c-1]) not in mutual:
                    reasons.append("back_not_mutual")
            if r + 1 in repairs:
                reasons.append("repaired_row")
            if result["stage"] == "ambiguous":
                reasons.append("tie")
            if reasons:
                yield {"row": r + 1, "col": c + 1, "left": a, "right": b, "reasons": reasons}


def _score(tiles, models, faces, r, sources, name):
    row = faces[0][r]
    pairs = [(i, j) for i in sources for j in range(len(row)) if i != j]
    edges = [(row[i], row[j]) for i, j in pairs]
    if len(faces) == 2:
        back = faces[1][r][::-1]
        edges += [(back[j], back[i]) for i, j in pairs]
    values = models.score(tiles, edges, [name])[name].reshape(len(faces), -1).mean(0)
    scores = np.full((len(row), len(row)), -np.inf)
    scores[tuple(zip(*pairs))] = values
    return scores


def _ranking(row, scores, c):
    values = scores[c]
    best = np.argsort(-values, kind="stable")[:min(3, len(row)-1)]
    return {"rank": int((values >= values[c+1]).sum()),
            "top": [row[i] for i in best], "tie": bool((values == values[best[0]]).sum() > 1)}


def _structural(tiles, faces, r, variants, cfg, weight):
    """计算所有受影响的横缝、竖缝与左右页边。固定分行与选面，不变的行距项抵消。"""
    costs = np.zeros(len(variants))
    for side, face in enumerate(faces):
        paths = variants if not side else cfg.columns - 1 - variants[:, ::-1]
        def ink(k):
            return (255 - np.stack([tiles[i] for i in face[k]])) / 255.
        current = ink(r)
        horizontal = seam_cost(current) + weight * profile_distance(
            (current > (255 - cfg.ink_threshold) / 255).any(axis=2))
        costs += horizontal[paths[:, :-1], paths[:, 1:]].sum(1)
        costs += current[paths[:, 0], :, :10].sum((1, 2))
        costs += current[paths[:, -1], :, -10:].sum((1, 2))
        cols = np.arange(cfg.columns)
        for other in (r-1, r+1):
            if 0 <= other < cfg.rows:
                block = np.concatenate((current, ink(other))).transpose(0, 2, 1)
                vertical = seam_cost(block)
                if other < r:
                    costs += vertical[cols + cfg.columns, paths].sum(1)
                else:
                    costs += vertical[paths, cols + cfg.columns].sum(1)
    return costs


def _propose(tiles, faces, r, flags, cfg, weight, models):
    """枚举将候选移到左片右侧的合法换位。仅保留结构和两种模型都支持的方案。"""
    row = faces[0][r]
    base = list(range(len(row)))
    variants = [base]
    for check in flags:
        c = check["col"] - 1
        for key in check["ranked"]["top"]:
            j = row.index(key)
            if j == c + 1:
                continue
            swap = base.copy()
            swap[c+1], swap[j] = swap[j], swap[c+1]
            if swap not in variants:
                variants.append(swap)
    if len(variants) == 1:
        return None
    paths = np.array(variants)
    costs = _structural(tiles, faces, r, paths, cfg, weight)
    eligible = costs < costs[0] - 1e-6
    if not eligible.any():
        return None
    gains = {}
    for key in ("local", "ranked"):
        matrix = _score(tiles, models, faces, r, base, key)
        totals = matrix[paths[:, :-1], paths[:, 1:]].sum(1)
        gains[key] = totals - totals[0]
        eligible &= gains[key] > 1e-6
    if not eligible.any():
        return None
    best = int(np.argmin(np.where(eligible, costs, np.inf)))
    before = row.copy()
    row[:] = [before[i] for i in paths[best]]
    if cfg.duplex:
        back = faces[1][r][::-1]
        faces[1][r][:] = [back[i] for i in paths[best, ::-1]]
    return {"row": r+1, "before": before, "after": row.copy(),
            "cost_decrease": round(float(costs[0]-costs[best]), 4),
            "model_gains": {k: round(float(v[best]), 4) for k, v in gains.items()}}


def review(tiles, result, pairs, cfg, models):
    faces = _sides(result, cfg)
    jobs = list(_jobs(faces, result, pairs, cfg))
    report = {"status": "clear", "total": cfg.rows * (cfg.columns-1), "checks": jobs,
              "screened": len(jobs), "reranked": 0, "alerts": 0, "proposals": []}
    if not jobs:
        return report
    if cfg.height % 60 or cfg.width < 8:
        report["status"] = "unsupported_shape"
        return report
    if models is None:
        report["status"] = "unavailable"
        return report
    report.update(status="reviewed", model=models.info)
    candidate = deepcopy(faces)
    for r, row in enumerate(faces[0]):
        group = [j for j in jobs if j["row"] == r+1]
        if not group:
            continue
        local = _score(tiles, models, faces, r, [j["col"]-1 for j in group], "local")
        uncertain = []
        for job in group:
            c = job["col"]-1
            job["local"] = _ranking(row, local, c)
            if job["local"]["rank"] > 1:
                uncertain.append(job)
        if not uncertain:
            continue
        report["reranked"] += len(uncertain)
        scores = _score(tiles, models, faces, r, [j["col"]-1 for j in uncertain], "ranked")
        flags = []
        for job in uncertain:
            c = job["col"]-1
            job["ranked"] = _ranking(row, scores, c)
            job["alert"] = max(job["local"]["rank"], job["ranked"]["rank"]) > 3
            report["alerts"] += int(job["alert"])
            if (min(job["local"]["rank"], job["ranked"]["rank"]) > 3
                    and not job["local"]["tie"] and not job["ranked"]["tie"]):
                flags.append(job)
        if flags and cfg.rows > 1:
            change = _propose(tiles, candidate, r, flags, cfg, result.get("projection_weight", .1), models)
            if change:
                report["proposals"].append(change)
    if report["proposals"]:
        report["candidate_order"] = dict(zip(("A", "B"), candidate)) if cfg.duplex else candidate[0]
    return report


class Reviewer:
    def __init__(self, mode, path):
        self.mode = mode
        self.path = path

    @cached_property
    def models(self):
        if self.mode == "off":
            return None
        if not self.path.is_file() or find_spec("torch") is None:
            if self.mode == "required":
                raise RuntimeError("复核需要 ml 依赖及权重，请先执行 python -m training.train_review")
            return None
        from .models.inference import ReviewModels
        import torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        return ReviewModels(self.path)

    def __call__(self, tiles, result, pairs, cfg):
        if self.mode == "off":
            return {"status": "disabled"}
        # 强互选链直接通过，避免为纵切任务加载网络。
        active = self.mode == "required" or any(_jobs(_sides(result, cfg), result, pairs, cfg))
        report = review(tiles, result, pairs, cfg, self.models if active else None)
        if self.mode == "required" and report["status"] == "unsupported_shape":
            raise ValueError("模型需要碎片高度为 60 的倍数且宽度至少为 8")
        return report


def preview(path, tiles, report):
    """每行并排显示原接缝和排序器前三名，保留原始像素和编号。"""
    items = [j for j in report.get("checks", []) if "ranked" in j]
    if not items:
        return
    items.sort(key=lambda j: (-int(j["alert"]), -j["ranked"]["rank"]))
    h, w = next(iter(tiles.values())).shape
    stride = 2*w+24
    canvas = Image.new("RGB", (145+4*stride, len(items)*(h+48)+16), "#11283a")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    for n, job in enumerate(items):
        y = 12+n*(h+48)
        a = job["left"]
        color = "#ffc882" if job["alert"] else "#83ddcd"
        draw.text((16, y+30), f"R{job['row']:02}  C{job['col']:02}", font=font, fill=color)
        draw.text((16, y+60), f"CNN     {job['local']['rank']}", font=font)
        draw.text((16, y+84), f"Ranker  {job['ranked']['rank']}", font=font)
        for k, b in enumerate([job["right"], *job["ranked"]["top"]]):
            x = 145 + k*stride
            label = "Base" if k == 0 else f"#{k}"
            draw.text((x, y), f"{label}  {a} / {b}", font=font, fill=color if not k else "white")
            canvas.paste(Image.fromarray(np.hstack([tiles[a], tiles[b]])), (x, y+24))
    canvas.save(path)
    report["preview"] = path.name
