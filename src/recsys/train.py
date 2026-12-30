"""Train the full two-stage pipeline and save everything the API needs.

Run from the repo root:
    python -m src.recsys.train
"""
import os

# Set before the numeric libraries load: PyTorch, FAISS and LightGBM each bundle
# an OpenMP runtime, and on macOS they can clash.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

import faiss  # noqa: F401  (imported early on purpose, before torch)
import lightgbm as lgb
import numpy as np
import pandas as pd

from .baselines import make_svd_recommender
from .data import load_movies, load_ratings
from .metrics import evaluate
from .ranker import (
    FEATURES, add_features, add_labels, build_candidates,
    build_feature_tables, evaluate_ranked,
)
from .retrieval import make_faiss_recommender
from .split import leave_last_out
from .twotower import make_two_tower_recommender


def train_ranker(val_c, seed=42):
    """LambdaRank ranker, early-stopped on a 20% slice of users."""
    users = sorted(val_c["user_id"].unique())
    rng = np.random.default_rng(seed)
    es_users = set(rng.choice(users, size=len(users) // 5, replace=False))
    is_es = val_c["user_id"].isin(es_users)

    tr = val_c[~is_es].sort_values("user_id")
    es = val_c[is_es].sort_values("user_id")
    sizes = lambda d: d.groupby("user_id", sort=False).size().values

    ranker = lgb.LGBMRanker(
        objective="lambdarank", n_estimators=500, learning_rate=0.05,
        num_leaves=31, min_child_samples=50, random_state=seed, verbose=-1,
    )
    ranker.fit(
        tr[FEATURES], tr["label"], group=sizes(tr),
        eval_set=[(es[FEATURES], es["label"])], eval_group=[sizes(es)],
        eval_at=[10],
        callbacks=[lgb.early_stopping(30), lgb.log_evaluation(25)],
    )
    return ranker


def main(data_dir="data/ml-1m", out_dir="artifacts", k_cand=100, svd_factors=128, tt_epochs=20):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_ratings(data_dir / "ratings.dat")
    movies = load_movies(data_dir / "movies.dat")
    train, val, test = leave_last_out(df)
    train_val = pd.concat([train, val])

    # stage 1: candidate generators
    print("== training retrievers ==")
    svd = make_svd_recommender(train, n_factors=svd_factors)
    tt = make_two_tower_recommender(train, epochs=tt_epochs, lr=5e-3)
    assert svd.user_map == tt.user_map and np.array_equal(svd.item_ids, tt.item_ids)
    retrievers = [svd, make_faiss_recommender(tt)]

    # ranker data: candidates + features, labeled with val (train ranker) and test (evaluate)
    print("== building ranker data ==")
    tables = build_feature_tables(train, movies)
    users = sorted(val["user_id"].unique())
    seen_train = train.groupby("user_id")["item_id"].apply(set).to_dict()
    seen_trval = train_val.groupby("user_id")["item_id"].apply(set).to_dict()

    val_c = add_features(
        add_labels(build_candidates(retrievers, users, seen_train, k_cand), val), tables, svd, tt)
    test_c = add_features(
        add_labels(build_candidates(retrievers, users, seen_trval, k_cand), test), tables, svd, tt)

    # stage 2: ranker
    print("== training ranker ==")
    ranker = train_ranker(val_c)

    test_c = test_c.sort_values("user_id").reset_index(drop=True)
    metrics = {
        "two_stage": evaluate_ranked(test_c, ranker.predict(test_c[FEATURES]), n_users=len(test), k=10),
        "svd_alone": evaluate(svd, train_val, test, k=10),
        "candidate_ceiling": float(test_c.groupby("user_id")["label"].max().mean()),
    }
    print(json.dumps(metrics, indent=2))

    # save everything the API needs
    user_ids = np.array(sorted(svd.user_map, key=svd.user_map.get))
    np.savez_compressed(
        out_dir / "retrieval.npz",
        user_ids=user_ids, item_ids=svd.item_ids,
        svd_user=svd.user_factors, svd_item=svd.item_factors,
        tt_user=tt.user_emb, tt_item=tt.item_emb,
    )
    ranker.booster_.save_model(str(out_dir / "ranker.txt"))
    pd.to_pickle(tables, out_dir / "tables.pkl")
    pd.to_pickle(df.groupby("user_id")["item_id"].apply(set).to_dict(), out_dir / "seen.pkl")
    movies.to_parquet(out_dir / "movies.parquet")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved artifacts to {out_dir}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/ml-1m")
    p.add_argument("--out-dir", default="artifacts")
    args = p.parse_args()
    main(args.data_dir, args.out_dir)