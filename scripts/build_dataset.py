"""Raw jsonl -> 5-core interactions.parquet + items.parquet (contiguous int indices)."""

import argparse

import polars as pl

from semtower.config import ROOT, load_config, resolve
from semtower.data.kcore import kcore_filter, reindex

REVIEW_SCHEMA = {
    "user_id": pl.Utf8,
    "parent_asin": pl.Utf8,
    "rating": pl.Float64,
    "timestamp": pl.Int64,  # milliseconds since epoch
}
META_SCHEMA = {
    "parent_asin": pl.Utf8,
    "title": pl.Utf8,
    "store": pl.Utf8,
    "main_category": pl.Utf8,
    "categories": pl.List(pl.Utf8),
    "description": pl.List(pl.Utf8),
    "features": pl.List(pl.Utf8),
    "price": pl.Utf8,  # mixed str/number/null in the raw file; parsed below
}


def build_interactions(review_path, k: int) -> pl.DataFrame:
    df = (
        pl.scan_ndjson(review_path, schema=REVIEW_SCHEMA)
        .rename({"parent_asin": "item_id"})
        .drop_nulls(["user_id", "item_id", "timestamp"])
        .collect(engine="streaming")
    )
    print(f"raw interactions: {df.height:,}")
    # Keep one row per (user, item): the earliest review.
    df = df.sort("timestamp").unique(["user_id", "item_id"], keep="first", maintain_order=True)
    print(f"after dedup:      {df.height:,}")
    df = kcore_filter(df, k=k)
    print(f"after {k}-core:    {df.height:,}")
    return df


def build_items(meta_path, kept_items: pl.DataFrame) -> pl.DataFrame:
    meta = (
        pl.scan_ndjson(meta_path, schema=META_SCHEMA)
        .rename({"parent_asin": "item_id"})
        .join(kept_items.lazy(), on="item_id", how="inner")
        .collect(engine="streaming")
        .unique("item_id", keep="first")
    )
    return meta.with_columns(
        pl.col("price").str.replace_all(r"[^0-9.]", "").cast(pl.Float64, strict=False),
        pl.col("description").list.join(" ").alias("description"),
        pl.col("features").list.join(" ").alias("features"),
        pl.col("categories").list.join(" > ").alias("category_path"),
    ).drop("categories")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--review-path", default=None, help="override (e.g. a head sample for testing)")
    ap.add_argument("--meta-path", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--min-count", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    ds = cfg["dataset"]
    raw_dir = resolve(cfg, "raw_dir")
    out = ROOT / args.out_dir if args.out_dir else resolve(cfg, "processed_dir")
    out.mkdir(parents=True, exist_ok=True)
    k = args.min_count or ds["min_count"]

    inter = build_interactions(args.review_path or raw_dir / ds["review_file"], k)
    inter, user_map = reindex(inter, "user_id", "user_idx")
    inter, item_map = reindex(inter, "item_id", "item_idx")

    items = build_items(args.meta_path or raw_dir / ds["meta_file"], item_map)
    # Items with no metadata row still need a row so item_idx stays contiguous.
    items = item_map.join(items.drop("item_idx"), on="item_id", how="left").sort("item_idx")

    inter = inter.select("user_idx", "item_idx", "rating", "timestamp").sort(
        "user_idx", "timestamp", "item_idx"
    )
    inter.write_parquet(out / "interactions.parquet")
    items.write_parquet(out / "items.parquet")
    user_map.write_parquet(out / "user_map.parquet")
    print(f"users={user_map.height:,} items={items.height:,} interactions={inter.height:,}")
    print(f"items missing a title: {items['title'].null_count():,}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
