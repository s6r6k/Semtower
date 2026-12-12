import polars as pl


def kcore_filter(
    df: pl.DataFrame,
    k: int = 5,
    user_col: str = "user_id",
    item_col: str = "item_id",
) -> pl.DataFrame:
    """Iteratively drop users and items with fewer than `k` interactions.

    Removing a sparse user can push an item below k (and vice versa), so repeat
    until nothing changes. Result: every user and every item has >= k rows.
    """
    while True:
        n_before = df.height
        df = df.filter(pl.len().over(user_col) >= k)
        df = df.filter(pl.len().over(item_col) >= k)
        if df.height == n_before:
            return df


def reindex(df: pl.DataFrame, col: str, new_col: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Map `col` to contiguous ints 0..N-1. Returns (df with new_col, mapping table)."""
    mapping = (
        df.select(col)
        .unique(maintain_order=True)
        .sort(col)
        .with_row_index(new_col)
        .with_columns(pl.col(new_col).cast(pl.Int64))
    )
    return df.join(mapping, on=col, how="left"), mapping
