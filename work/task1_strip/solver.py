from shredrestore.optimization import single_chain


def solve(ids, pairs):
    order = single_chain(ids, pairs["right"])
    return {"stage": "candidate_order" if order else "candidates_only", "order": order}
