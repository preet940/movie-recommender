import numpy as np


def evaluate(recommend_fn, train, test, k=10):
    """Score a recommender on the held-out test item of each user.

    recommend_fn(user_id, k, seen_items) -> list of k item_ids, best first.
    """
    seen = train.groupby("user_id")["item_id"].apply(set).to_dict()
    hits, ndcgs = [], []
    for user, true_item in zip(test["user_id"], test["item_id"]):
        recs = recommend_fn(user, k, seen.get(user, set()))
        if true_item in recs:
            rank = recs.index(true_item)  # 0 = top of the list
            hits.append(1)
            ndcgs.append(1 / np.log2(rank + 2))
        else:
            hits.append(0)
            ndcgs.append(0)
    return {f"HitRate@{k}": float(np.mean(hits)), f"NDCG@{k}": float(np.mean(ndcgs))}