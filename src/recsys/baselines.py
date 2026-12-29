import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize
from sklearn.decomposition import TruncatedSVD




def make_popularity_recommender(train):
    """Recommend the globally most-rated items the user hasn't seen."""
    ranked = train["item_id"].value_counts().index.tolist()

    def recommend(user_id, k, seen):
        out = []
        for item in ranked:
            if item not in seen:
                out.append(item)
                if len(out) == k:
                    break
        return out

    return recommend

def make_item_cf_recommender(train):
    """Item-item collaborative filtering with cosine similarity."""
    users = train["user_id"].astype("category")
    items = train["item_id"].astype("category")
    item_ids = items.cat.categories.values
    item_map = {item: idx for idx, item in enumerate(item_ids)}

    # user x item matrix: 1 if the user rated the item
    X = sp.csr_matrix(
        (np.ones(len(train)), (users.cat.codes.values, items.cat.codes.values)),
        shape=(users.cat.categories.size, item_ids.size),
    )

    Xn = normalize(X, axis=0)       # unit-length item columns
    S = (Xn.T @ Xn).toarray()       # item x item cosine similarity
    np.fill_diagonal(S, 0)          # an item isn't its own neighbor

    def recommend(user_id, k, seen):
        seen_idx = [item_map[i] for i in seen if i in item_map]
        scores = S[seen_idx].sum(axis=0)    # add up similarity to everything they've seen
        scores[seen_idx] = -np.inf          # never recommend already-seen items
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]  # sort the top k, best first
        return [int(item_ids[i]) for i in top]

    return recommend

def build_interaction_matrix(train):
    """Return (X, user_map, item_ids, item_map) for a user x item 0/1 matrix."""
    users = train["user_id"].astype("category")
    items = train["item_id"].astype("category")
    item_ids = items.cat.categories.values
    user_map = {u: i for i, u in enumerate(users.cat.categories.values)}
    item_map = {it: i for i, it in enumerate(item_ids)}
    X = sp.csr_matrix(
        (np.ones(len(train)), (users.cat.codes.values, items.cat.codes.values)),
        shape=(len(user_map), len(item_ids)),
    )
    return X, user_map, item_ids, item_map


def make_svd_recommender(train, n_factors=64):
    """Matrix factorization via truncated SVD (PureSVD)."""
    X, user_map, item_ids, item_map = build_interaction_matrix(train)

    svd = TruncatedSVD(n_components=n_factors, random_state=42)
    user_factors = svd.fit_transform(X)   # (users, n_factors): one vector per user
    item_factors = svd.components_        # (n_factors, items): one vector per item

    def recommend(user_id, k, seen):
        scores = user_factors[user_map[user_id]] @ item_factors  # dot product with every item
        seen_idx = [item_map[i] for i in seen if i in item_map]
        scores[seen_idx] = -np.inf
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
        return [int(item_ids[i]) for i in top]

    recommend.user_factors = user_factors
    recommend.item_factors = item_factors
    recommend.user_map = user_map
    recommend.item_ids = item_ids

    return recommend