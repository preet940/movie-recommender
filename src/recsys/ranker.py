import numpy as np
import pandas as pd

FEATURES = [
    "svd_score", "svd_rank", "tt_score", "tt_rank",
    "item_pop", "item_mean", "user_n", "user_mean",
    "year", "n_genres", "genre_affinity",
]


def build_candidates(retrievers, users, seen, k=100):
    """Union of every retriever's top-k for each user -> (user_id, item_id) rows."""
    rows = []
    for u in users:
        s = seen.get(u, set())
        cands = set()
        for r in retrievers:
            cands.update(r(u, k, s))
        rows.extend((u, i) for i in cands)
    return pd.DataFrame(rows, columns=["user_id", "item_id"])


def add_labels(cand, target):
    """label = 1 if the candidate is the user's true held-out item."""
    true_item = cand["user_id"].map(dict(zip(target["user_id"], target["item_id"])))
    cand = cand.copy()
    cand["label"] = (true_item == cand["item_id"]).astype(int)
    return cand


def _dot_scores(cand, U, V, user_map, item_ids, chunk=100_000):
    """Dot product of each row's user vector and item vector (chunked to save memory)."""
    u_idx = cand["user_id"].map(user_map).to_numpy().astype(int)
    item_pos = pd.Series(np.arange(len(item_ids)), index=item_ids)
    i_idx = cand["item_id"].map(item_pos).to_numpy().astype(int)
    out = np.empty(len(cand), dtype="float32")
    for s in range(0, len(cand), chunk):
        sl = slice(s, s + chunk)
        out[sl] = (U[u_idx[sl]] * V[i_idx[sl]]).sum(axis=1)
    return out


def build_feature_tables(train, movies):
    """Precompute everything add_features needs. Uses `train` only (no leakage)."""
    m = movies.set_index("item_id")
    G = m["genres"].str.get_dummies(sep="|").astype("float32")   # item x genre, 0/1
    tr = train[["user_id", "item_id"]].join(G, on="item_id")
    return {
        "item_stats": train.groupby("item_id")["rating"].agg(item_pop="size", item_mean="mean"),
        "user_stats": train.groupby("user_id")["rating"].agg(user_n="size", user_mean="mean"),
        "year": m["year"],
        "n_genres": G.sum(axis=1),
        "G": G,
        # share of each user's training ratings that fall in each genre
        "user_genre": tr.groupby("user_id")[list(G.columns)].mean(),
    }


def add_features(cand, tables, svd, tt):
    """Attach ranking features using precomputed tables and the two retrievers' vectors."""
    cand = cand.copy()

    # scores from the two retrieval models, plus rank within each user's candidates
    cand["svd_score"] = _dot_scores(cand, svd.user_factors, svd.item_factors.T, svd.user_map, svd.item_ids)
    cand["tt_score"] = _dot_scores(cand, tt.user_emb, tt.item_emb, tt.user_map, tt.item_ids)
    cand["svd_rank"] = cand.groupby("user_id")["svd_score"].rank(ascending=False)
    cand["tt_rank"] = cand.groupby("user_id")["tt_score"].rank(ascending=False)

    # item and user statistics
    cand = cand.join(tables["item_stats"], on="item_id").join(tables["user_stats"], on="user_id")

    # movie metadata and genre match
    cand["year"] = cand["item_id"].map(tables["year"])
    cand["n_genres"] = cand["item_id"].map(tables["n_genres"])
    UG = tables["user_genre"].reindex(cand["user_id"].to_numpy()).to_numpy(dtype="float32")
    IG = tables["G"].reindex(cand["item_id"].to_numpy()).to_numpy(dtype="float32")
    cand["genre_affinity"] = (UG * IG).sum(axis=1) / np.maximum(IG.sum(axis=1), 1)

    return cand


def evaluate_ranked(cand, scores, n_users, k=10):
    """End-to-end HitRate@k / NDCG@k. Users whose true item isn't a candidate count as misses."""
    c = cand[["user_id", "label"]].copy()
    c["score"] = scores
    c["rank"] = c.groupby("user_id")["score"].rank(ascending=False, method="first")
    hit = c[(c["label"] == 1) & (c["rank"] <= k)]
    return {
        f"HitRate@{k}": len(hit) / n_users,
        f"NDCG@{k}": float((1 / np.log2(hit["rank"] + 1)).sum() / n_users),
    }