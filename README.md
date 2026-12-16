# Movie Recommender

Two-stage movie recommendation system (candidate generation + ranking) built on MovieLens 1M.

## Evaluation protocol
- **Temporal leave-last-out split:** for each user, the most recent rating is the test item, the one before it is validation, and the rest is training. No future data leaks into training.
- **Full ranking:** the held-out item is ranked against all ~3,700 movies, not a small sample of negatives. Items the user already rated are excluded.
- **Metrics:** HitRate@10 and NDCG@10.

## Results (test set)
| Model | HitRate@10 | NDCG@10 |
|---|---|---|
| Popularity | 0.0368 | 0.0179 |
| Item-item CF (cosine) | 0.0671 | 0.0341 |
| SVD, 128 factors (tuned on val) | 0.0914 | 0.0452 |
## Setup
    uv venv --python 3.12 .venv && source .venv/bin/activate
    uv pip install -r requirements.txt