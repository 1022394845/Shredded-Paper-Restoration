"""任务二的单页导出入口。"""

from shredrestore.utils.grid import export_grid


def export(report_path, tiles, result):
    return export_grid(report_path, tiles, result["order"])
