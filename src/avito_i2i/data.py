"""Data loading, metadata enrichment, and leak-free temporal split builders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl


@dataclass
class TemporalSplit:
    """Represents a leak-free historical cutoff split for training or validation."""

    cutoff_us: int
    requests_df: pl.DataFrame
    gt_df: pl.DataFrame
    total_pseudo_requests: int


def load_catalog(data_dir: Path) -> pl.DataFrame:
    """Load active catalog items with compact integer types."""
    return pl.read_parquet(data_dir / "catalog.parquet").select(
        [
            pl.col("item_id").cast(pl.Int32),
            pl.col("microcat_id").cast(pl.Int32),
            pl.col("location_id").cast(pl.Int32),
            pl.col("region_id").cast(pl.Int32),
        ]
    )


def scan_history(data_dir: Path) -> pl.LazyFrame:
    """Return a lazy scan over the event history log."""
    return pl.scan_parquet(data_dir / "history.parquet")


def load_requests(path: Path) -> pl.DataFrame:
    """Load recommendation requests (`requests.parquet` or `requests_extra.parquet`)."""
    return pl.read_parquet(path).select(
        [
            pl.col("request_id").cast(pl.Utf8),
            pl.col("user_id").cast(pl.Int32),
            pl.col("anchor_item_id").cast(pl.Int32),
            pl.col("anchor_view_offset_us").cast(pl.Int64),
        ]
    )


def attach_anchor_metadata(
    requests_df: pl.DataFrame,
    catalog_df: pl.DataFrame,
    history_lf: pl.LazyFrame | None = None,
    cutoff_us: int | None = None,
) -> pl.DataFrame:
    """Attach anchor `(microcat_id, location_id, region_id)` using current catalog with safe fallback."""
    cat_meta = catalog_df.select(
        [
            pl.col("item_id").alias("anchor_item_id"),
            pl.col("microcat_id").alias("anchor_microcat"),
            pl.col("location_id").alias("anchor_location"),
            pl.col("region_id").alias("anchor_region"),
        ]
    )
    enriched = requests_df.join(cat_meta, on="anchor_item_id", how="left")

    # Fallback ONLY for rare/edge-case anchors missing from catalog (e.g. if deactivated right before cutoff).
    missing_mask = enriched["anchor_microcat"].is_null()
    if missing_mask.any() and history_lf is not None:
        missing_ids = enriched.filter(missing_mask).select("anchor_item_id").unique().lazy()
        hist_scoped = history_lf
        if cutoff_us is not None:
            hist_scoped = hist_scoped.filter(pl.col("event_time_offset_us") < cutoff_us)
        fallback = (
            hist_scoped.join(missing_ids, left_on="item_id", right_on="anchor_item_id", how="inner")
            .sort("event_time_offset_us", descending=True)
            .unique(subset=["item_id"], keep="first")
            .select(
                [
                    pl.col("item_id").alias("anchor_item_id"),
                    pl.col("microcat_id").alias("fb_mc"),
                    pl.col("location_id").alias("fb_loc"),
                    pl.col("region_id").alias("fb_reg"),
                ]
            )
            .collect()
        )
        enriched = (
            enriched.join(fallback, on="anchor_item_id", how="left")
            .with_columns(
                [
                    pl.coalesce(["anchor_microcat", "fb_mc"]).alias("anchor_microcat"),
                    pl.coalesce(["anchor_location", "fb_loc"]).alias("anchor_location"),
                    pl.coalesce(["anchor_region", "fb_reg"]).alias("anchor_region"),
                ]
            )
            .drop(["fb_mc", "fb_loc", "fb_reg"])
        )

    return enriched


def build_temporal_split(
    catalog_df: pl.DataFrame,
    history_lf: pl.LazyFrame,
    cutoff_us: int,
    request_window_us: int,
    target_window_us: int,
    max_positive_queries: int | None = None,
    seed: int = 42,
) -> TemporalSplit:
    """Build a strictly leak-free train/validation split around `cutoff_us`.

    - Pseudo-requests: unique `(user_id, active_item)` views in `[cutoff_us - request_window_us, cutoff_us)`,
      mirroring how test `requests` span the 6 hours before `t = 0`.
    - Ground truth `R_q`: active items in the same `(microcat_id, region_id)`, `!= anchor_item_id`,
      not messaged before `cutoff_us`, that received `first_text_message` in `[cutoff_us, cutoff_us + target_window_us)`.
    """
    req_start_us = cutoff_us - request_window_us
    target_end_us = cutoff_us + target_window_us

    cat_meta = catalog_df.lazy().select(["item_id", "microcat_id", "location_id", "region_id"])

    pseudo_reqs = (
        history_lf.filter(
            (pl.col("event_type") == "view")
            & (pl.col("event_time_offset_us") >= req_start_us)
            & (pl.col("event_time_offset_us") < cutoff_us)
        )
        .join(cat_meta, on="item_id", how="inner", suffix="_cat")
        .group_by(["user_id", "item_id"])
        .agg(
            [
                pl.col("event_time_offset_us").max().alias("anchor_view_offset_us"),
                pl.col("microcat_id_cat").first().alias("anchor_microcat"),
                pl.col("location_id_cat").first().alias("anchor_location"),
                pl.col("region_id_cat").first().alias("anchor_region"),
            ]
        )
        .rename({"item_id": "anchor_item_id"})
        .with_columns(
            pl.format("v_{}_{}_{}", pl.lit(cutoff_us), pl.col("user_id"), pl.col("anchor_item_id")).alias(
                "request_id"
            )
        )
        .collect()
    )
    total_pseudo = pseudo_reqs.height

    prior_msgs = (
        history_lf.filter(
            (pl.col("event_type") == "first_text_message")
            & (pl.col("event_time_offset_us") < cutoff_us)
        )
        .select(["user_id", "item_id"])
        .unique()
    )

    future_msgs = (
        history_lf.filter(
            (pl.col("event_type") == "first_text_message")
            & (pl.col("event_time_offset_us") >= cutoff_us)
            & (pl.col("event_time_offset_us") < target_end_us)
        )
        .join(cat_meta, on="item_id", how="inner", suffix="_cat")
        .join(prior_msgs, on=["user_id", "item_id"], how="anti")
        .select(
            [
                "user_id",
                pl.col("item_id").alias("target_item_id"),
                pl.col("microcat_id_cat").alias("target_microcat"),
                pl.col("region_id_cat").alias("target_region"),
            ]
        )
        .unique(subset=["user_id", "target_item_id"])
        .collect()
    )

    gt_df = (
        pseudo_reqs.join(future_msgs, on="user_id", how="inner")
        .filter(
            (pl.col("anchor_microcat") == pl.col("target_microcat"))
            & pl.col("anchor_region").eq_missing(pl.col("target_region"))
            & (pl.col("anchor_item_id") != pl.col("target_item_id"))
        )
        .group_by("request_id")
        .agg(pl.col("target_item_id").alias("gt_items"))
    )

    pos_reqs = pseudo_reqs.join(gt_df.select("request_id"), on="request_id", how="inner")

    if max_positive_queries is not None and pos_reqs.height > max_positive_queries:
        # Sample deterministically at the user level so correlated queries of a user stay intact.
        sampled_users = (
            pos_reqs.select("user_id")
            .unique()
            .sort("user_id")
            .sample(fraction=max_positive_queries / pos_reqs.height, seed=seed)
        )
        pos_reqs = pos_reqs.join(sampled_users, on="user_id", how="inner")
        gt_df = gt_df.join(pos_reqs.select("request_id"), on="request_id", how="inner")

    pos_reqs = pos_reqs.sort("request_id")
    gt_df = gt_df.sort("request_id")

    return TemporalSplit(
        cutoff_us=cutoff_us,
        requests_df=pos_reqs.select(
            [
                "request_id",
                "user_id",
                "anchor_item_id",
                "anchor_view_offset_us",
                "anchor_microcat",
                "anchor_location",
                "anchor_region",
            ]
        ),
        gt_df=gt_df,
        total_pseudo_requests=total_pseudo,
    )
