import torch
import torch.nn.functional as F


def info_nce(first, second, temperature=0.07):
    """同一索引为正样本，其余为批内负样本。"""
    if first.shape != second.shape or len(first) < 2 or temperature <= 0:
        raise ValueError("需要至少两对同维度的向量和正温度")
    logits = (first @ second.T) / temperature
    labels = torch.arange(len(first), device=first.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
