import polars as pl

from semtower.data.kcore import kcore_filter, reindex


def _toy() -> pl.DataFrame:
    # u1..u3 interact with a,b,c (all >= 2); u4 only touches d once.
    rows = [(u, i) for u in ("u1", "u2", "u3") for i in ("a", "b", "c")] + [("u4", "d")]
    return pl.DataFrame(rows, schema=["user_id", "item_id"], orient="row")


def test_every_user_and_item_meets_k():
    out = kcore_filter(_toy(), k=3)
    assert out["user_id"].n_unique() == 3
    assert out["item_id"].n_unique() == 3
    assert out.group_by("user_id").len()["len"].min() >= 3
    assert out.group_by("item_id").len()["len"].min() >= 3


def test_cascading_removal():
    # Dropping u4 (1 interaction) leaves "d" with 0; chain must still terminate cleanly.
    rows = [("u1", "a"), ("u1", "b"), ("u2", "a"), ("u2", "b"), ("u3", "b"), ("u3", "c")]
    df = pl.DataFrame(rows, schema=["user_id", "item_id"], orient="row")
    out = kcore_filter(df, k=2)
    assert set(out["item_id"]) == {"a", "b"}
    assert set(out["user_id"]) == {"u1", "u2"}


def test_reindex_is_contiguous():
    df, mapping = reindex(_toy(), "user_id", "user_idx")
    assert sorted(df["user_idx"].unique().to_list()) == list(range(4))
    assert mapping.height == 4
