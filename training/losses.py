from shredrestore.matching import OPPOSITE
from shredrestore.models.contrastive import info_nce


def adjacency_loss(model, first, second, direction):
    return info_nce(model(first, direction), model(second, OPPOSITE[direction]))
