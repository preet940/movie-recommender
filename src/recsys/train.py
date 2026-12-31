"""Train the full two-stage pipeline and save everything the API needs.

Run from the repo root:
    python -m src.recsys.train
"""
import os

# Set before the numeric libraries load: PyTorch and FAISS each bundle an OpenMP
# runtime, and on macOS they can clash.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import subprocess
import sys
from pathlib import Path

import faiss  # noqa: F401  (imported early on purpose, before torch)
import numpy as np
import pandas as pd

from .baselines import make_svd_recommender
from .data import load_movies, load_ratings
from .metrics import evaluate
from .ranker import add_features, add_labels, build_candidates, build_feature_tables
from .retrieval import make_faiss_recommender
from .split import leave_last_out
from .twotower import make_two_tower_recommender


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

    # ranker data: candidates + features, labeled with val (to train) and test (to evaluate)
    print("== building ranker data ==")
    tables = build_feature_tables(train, movies)
    users = sorted(val["user_id"].unique())
    seen_train = train.groupby("user_id")["item_id"].apply(set).to_dict()
    seen_trval = train_val.groupby("user_id")["item_id"].apply(set).to_dict()

    val_c = add_features(
        add_labels(build_candidates(retrievers, users, seen_train, k_cand), val), tables, svd, tt)
    test_c = add_features(
        add_labels(build_candidates(retrievers, users, seen_trval, k_cand), test), tables, svd, tt)
    val_c.to_parquet(out_dir / "val_candidates.parquet")
    test_c.to_parquet(out_dir / "test_candidates.parquet")

    # artifacts the API needs
    user_ids = np.array(sorted(svd.user_map, key=svd.user_map.get))
    np.savez_compressed(
        out_dir / "retrieval.npz",
        user_ids=user_ids, item_ids=svd.item_ids,
        svd_user=svd.user_factors, svd_item=svd.item_factors,
        tt_user=tt.user_emb, tt_item=tt.item_emb,
    )
    pd.to_pickle(tables, out_dir / "tables.pkl")
    pd.to_pickle(df.groupby("user_id")["item_id"].apply(set).to_dict(), out_dir / "seen.pkl")
    movies.to_parquet(out_dir / "movies.parquet")

    metrics = {
        "svd_alone": evaluate(svd, train_val, test, k=10),
        "candidate_ceiling": float(test_c.groupby("user_id")["label"].max().mean()),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # stage 2 runs in a fresh process, so LightGBM never shares memory with torch/faiss
    print("== training ranker (separate process) ==")
    subprocess.run(
        [sys.executable, "-m", "src.recsys.fit_ranker", "--out-dir", str(out_dir)],
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/ml-1m")
    p.add_argument("--out-dir", default="artifacts")
    args = p.parse_args()
    main(args.data_dir, args.out_dir)