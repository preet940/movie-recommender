import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Tower(nn.Module):
    """ID -> embedding -> small MLP -> unit-length vector."""

    def __init__(self, n_ids, emb_dim=64, hidden=128, out_dim=64):
        super().__init__()
        self.emb = nn.Embedding(n_ids, emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, ids):
        return F.normalize(self.mlp(self.emb(ids)), dim=-1)


class TwoTower(nn.Module):
    def __init__(self, n_users, n_items, dim=64):
        super().__init__()
        self.user_tower = Tower(n_users, out_dim=dim)
        self.item_tower = Tower(n_items, out_dim=dim)


def make_two_tower_recommender(
    train, epochs=20, batch_size=1024, dim=64, lr=5e-3, temperature=0.05, seed=42
):
    torch.manual_seed(seed)

    users = train["user_id"].astype("category")
    items = train["item_id"].astype("category")
    user_map = {u: i for i, u in enumerate(users.cat.categories.values)}
    item_ids = items.cat.categories.values
    item_map = {it: i for i, it in enumerate(item_ids)}

    u_all = torch.tensor(users.cat.codes.values, dtype=torch.long)
    i_all = torch.tensor(items.cat.codes.values, dtype=torch.long)

    # how often each item appears in training -> used for the logQ correction
    counts = torch.bincount(i_all, minlength=len(item_ids)).float()
    log_q = torch.log(counts / counts.sum())

    model = TwoTower(len(user_map), len(item_ids), dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(u_all)

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            items_b = i_all[idx]
            u = model.user_tower(u_all[idx])
            v = model.item_tower(items_b)

            logits = (u @ v.T) / temperature
            logits = logits - log_q[items_b].unsqueeze(0)       # logQ correction

            same = items_b.unsqueeze(0) == items_b.unsqueeze(1)  # same movie twice in batch
            same.fill_diagonal_(False)                           # keep the true pair
            logits = logits.masked_fill(same, -1e9)

            labels = torch.arange(len(idx))
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"epoch {epoch + 1}/{epochs}  loss {total / n:.4f}")

    model.eval()
    with torch.no_grad():
        user_emb = model.user_tower(torch.arange(len(user_map))).numpy()
        item_emb = model.item_tower(torch.arange(len(item_ids))).numpy()

    def recommend(user_id, k, seen):
        scores = item_emb @ user_emb[user_map[user_id]]
        seen_idx = [item_map[i] for i in seen if i in item_map]
        scores[seen_idx] = -np.inf
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
        return [int(item_ids[i]) for i in top]


    recommend.user_emb = user_emb
    recommend.item_emb = item_emb
    recommend.user_map = user_map
    recommend.item_ids = item_ids
    
    return recommend