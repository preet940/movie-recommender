import faiss
import numpy as np


def make_faiss_recommender(rec):
    """Candidate generation: nearest item vectors to the user vector, via FAISS.

    `rec` is a recommender from make_two_tower_recommender (it carries the embeddings).
    """
    item_emb = np.ascontiguousarray(rec.item_emb, dtype="float32")
    index = faiss.IndexFlatIP(item_emb.shape[1])  # inner product = cosine (vectors are unit length)
    index.add(item_emb)

    def recommend(user_id, k, seen):
        q = rec.user_emb[rec.user_map[user_id]].astype("float32")[None, :]
        n = min(k + len(seen), index.ntotal)   # fetch extra, since we drop seen items
        _, idx = index.search(q, n)
        out = []
        for i in idx[0]:
            item = int(rec.item_ids[i])
            if item not in seen:
                out.append(item)
                if len(out) == k:
                    break
        return out

    return recommend