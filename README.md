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
| SVD, 128 factors | 0.0914 | 0.0452 |
| **Two-stage: SVD + two-tower candidates → LightGBM LambdaRank** | **0.1061** | **0.0555** |

Candidate generation (SVD + two-tower via FAISS, ~149 candidates/user) reaches a recall ceiling of 0.50.
For a like-for-like comparison with the two-stage row, where each user's validation item is also excluded from recommendations, SVD alone scores 0.0929 / 0.0462.