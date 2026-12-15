import pandas as pd


def leave_last_out(df: pd.DataFrame):
    """Per user: last item -> test, second-to-last -> val, rest -> train."""
    df = df.sort_values(["user_id", "timestamp"])
    # 0 = user's most recent rating, 1 = second most recent, ...
    rank = df.groupby("user_id").cumcount(ascending=False)
    train = df[rank >= 2]
    val = df[rank == 1]
    test = df[rank == 0]
    return train, val, test