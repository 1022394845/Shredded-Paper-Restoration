"""从未连接的碎片入手，定位后续分行和搜索需要处理的难点。"""


def solve(ids, pairs, config=None):
    linked = {piece for edges in pairs.values() for pair in edges for piece in pair}
    return {"stage": "candidates_only", "isolated": sorted(set(ids) - linked)}
