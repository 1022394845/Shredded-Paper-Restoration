"""三个任务共用参数解析、附件校验和报告格式。"""

import argparse
from dataclasses import asdict
from pathlib import Path

import yaml

from .evaluation import candidate_counts
from .matching import baseline
from .preprocessing import TaskConfig, load_tiles
from .utils import write_report


def run(entry: Path, solve, argv=None, *, export=None):
    task = entry.resolve().parent
    root = task.parents[1]
    output = root / "outputs" / task.name.split("_")[0]
    parser = argparse.ArgumentParser(description=task.name)
    parser.add_argument("--config", type=Path, default=task / "config.yaml")
    parser.add_argument("--attachment", type=int, help="只运行配置中的一个附件")
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--output-dir", type=Path, default=output)
    args = parser.parse_args(argv)
    config = TaskConfig(**yaml.safe_load(args.config.read_text(encoding="utf-8")))
    if args.attachment is not None and args.attachment not in config.attachments:
        parser.error(f"可选附件为 {config.attachments}")
    selected = config.attachments if args.attachment is None else [args.attachment]
    for number in selected:
        name = f"attachment{number}"
        tiles = load_tiles(args.data_dir / name, config)
        pairs = baseline(tiles, config)
        report = {
            "task": task.name, "attachment": number, "config": asdict(config),
            "images": len(tiles), "candidate_counts": candidate_counts(pairs),
            "pairs": pairs, "result": solve(tiles, pairs, config),
        }
        path = args.output_dir / f"{name}.json"
        if export is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            report["artifacts"] = export(path, tiles, report["result"])
        write_report(path, report)
        print(f"{name} | {len(tiles)} 张 | {report['candidate_counts']} | {path}")
