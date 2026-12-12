"""Dataset stats + long-tail plot. Writes reports/dataset_stats.md and reports/longtail.png."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from semtower.config import ROOT, load_config, resolve  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--reports-dir", default=None)
    args = ap.parse_args()

    cfg = load_config()
    data = ROOT / args.data_dir if args.data_dir else resolve(cfg, "processed_dir")
    reports = ROOT / args.reports_dir if args.reports_dir else resolve(cfg, "reports_dir")
    reports.mkdir(parents=True, exist_ok=True)

    df = pl.read_parquet(data / "interactions.parquet")
    n_users, n_items, n_inter = df["user_idx"].n_unique(), df["item_idx"].n_unique(), df.height
    per_item = df.group_by("item_idx").len()["len"].to_numpy()
    per_user = df.group_by("user_idx").len()["len"].to_numpy()
    srt = np.sort(per_item)[::-1]
    top1pct_share = srt[: max(1, len(srt) // 100)].sum() / srt.sum()
    top20pct_share = srt[: max(1, len(srt) // 5)].sum() / srt.sum()
    ts = pl.from_epoch(df["timestamp"], time_unit="ms")

    lines = [
        "# Dataset stats (Amazon Reviews 2023, Beauty & Personal Care, 5-core)",
        "",
        f"- users: {n_users:,}",
        f"- items: {n_items:,}",
        f"- interactions: {n_inter:,}",
        f"- density: {n_inter / (n_users * n_items):.6%}",
        f"- date range: {ts.min():%Y-%m-%d} to {ts.max():%Y-%m-%d}",
        f"- user history length: mean {per_user.mean():.1f}, median {np.median(per_user):.0f}, "
        f"p90 {np.percentile(per_user, 90):.0f}, max {per_user.max()}",
        f"- item popularity: mean {per_item.mean():.1f}, median {np.median(per_item):.0f}, "
        f"p90 {np.percentile(per_item, 90):.0f}, max {per_item.max()}",
        f"- top 1% of items hold {top1pct_share:.1%} of interactions; "
        f"top 20% hold {top20pct_share:.1%}",
    ]
    (reports / "dataset_stats.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].loglog(np.arange(1, len(srt) + 1), srt)
    ax[0].set(xlabel="item rank", ylabel="# interactions", title="Item popularity (log-log)")
    lengths, counts = np.unique(per_user, return_counts=True)
    ax[1].loglog(lengths, counts, ".", markersize=4)
    ax[1].set(xlabel="user history length", ylabel="# users", title="User activity")
    fig.tight_layout()
    fig.savefig(reports / "longtail.png", dpi=150)
    print(f"wrote {reports}")


if __name__ == "__main__":
    main()
