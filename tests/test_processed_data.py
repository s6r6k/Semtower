"""Sanity checks on the built dataset. Skipped until `make build` has produced it."""

import polars as pl
import pytest

from semtower.config import ROOT

DATA = ROOT / "data" / "processed"
pytestmark = pytest.mark.skipif(
    not (DATA / "interactions.parquet").exists(), reason="processed data not built"
)


@pytest.fixture(scope="module")
def inter() -> pl.DataFrame:
    return pl.read_parquet(DATA / "interactions.parquet")


@pytest.fixture(scope="module")
def items() -> pl.DataFrame:
    return pl.read_parquet(DATA / "items.parquet")


def test_five_core(inter):
    assert inter.group_by("user_idx").len()["len"].min() >= 5
    assert inter.group_by("item_idx").len()["len"].min() >= 5


def test_indices_contiguous(inter, items):
    assert inter["user_idx"].max() == inter["user_idx"].n_unique() - 1
    assert inter["item_idx"].max() == inter["item_idx"].n_unique() - 1
    assert items["item_idx"].to_list() == list(range(items.height))


def test_no_nulls_and_no_duplicates(inter):
    assert inter.null_count().sum_horizontal().item() == 0
    assert inter.select("user_idx", "item_idx").is_duplicated().sum() == 0


def test_timestamps_monotonic_per_user(inter):
    # Required by the leave-last-out split.
    bad = inter.with_columns(pl.col("timestamp").diff().over("user_idx").alias("d")).filter(
        pl.col("d") < 0
    )
    assert bad.height == 0
