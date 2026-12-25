"""候选统计不能替代有标准答案的复原准确率。"""


def candidate_counts(pairs):
    return {direction: len(edges) for direction, edges in pairs.items()}
