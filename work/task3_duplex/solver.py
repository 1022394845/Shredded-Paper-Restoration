"""按实体配对，在左右翻页假设下检查接缝是否得到背面支持。"""


def other_side(piece):
    return piece[:-1] + {"a": "b", "b": "a"}[piece[-1]]


def solve(ids, pairs, config=None):
    supported = {}
    for direction, edges in pairs.items():
        lookup = set(edges)
        supported[direction] = []
        for first, second in edges:
            back = (other_side(first), other_side(second))
            if direction == "right":
                back = back[::-1]
            if back in lookup:
                supported[direction].append((first, second))
    return {
        "stage": "duplex_candidates", "physical_pieces": len(ids) // 2,
        "flip_axis": "vertical", "supported": supported,
    }
