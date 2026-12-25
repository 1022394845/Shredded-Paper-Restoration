"""共享的排序和约束求解工具。"""

from shredrestore.matching import Pair


def single_chain(ids: list[str], pairs: list[Pair]) -> list[str] | None:
    """仅在候选构成唯一、完整、无环的路径时返回顺序。"""
    successor = dict(pairs)
    starts = set(ids) - set(successor.values())
    if len(starts) != 1 or len(successor) != len(pairs) or len(pairs) != len(ids) - 1:
        return None
    order = []
    current = starts.pop()
    while current is not None and current not in order:
        order.append(current)
        current = successor.get(current)
    if current is None and set(order) == set(ids):
        return order
    return None
