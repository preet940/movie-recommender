"""Train the LightGBM ranker.

Runs in its own process so LightGBM never shares an OpenMP runtime with PyTorch/FAISS.
    python -m src.recsys.fit_ranker --out-dir artifacts
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .ranker import FEATURES, evaluate_ranked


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


def main(out_dir="artifacts"):
    out_dir = Path(out_dir)
    val_c = pd.read_parquet(out_dir / "val_candidates.parquet")
    test_c = pd.read_parquet(out_dir / "test_candidates.parquet")

    ranker = train_ranker(val_c)

    test_c = test_c.sort_values("user_id").reset_index(drop=True)
    scores = ranker.predict(test_c[FEATURES])
    two_stage = evaluate_ranked(test_c, scores, n_users=test_c["user_id"].nunique(), k=10)

    metrics_path = out_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    metrics["two_stage"] = two_stage
    metrics_path.write_text(json.dumps(metrics, indent=2))

    ranker.booster_.save_model(str(out_dir / "ranker.txt"))
    print(json.dumps(metrics, indent=2))
    print(f"saved ranker to {out_dir}/ranker.txt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="artifacts")
    main(p.parse_args().out_dir)