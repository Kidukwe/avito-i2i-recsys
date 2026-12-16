"""Leak-free Stage 2 feature engineering for (request, candidate) pairs."""

from __future__ import annotations

import polars as pl

from avito_i2i.candidates import CandidateBatch
from avito_i2i.config import NULL_REGION_SENTINEL, US_PER_HOUR
from avito_i2i.index import OfflineArtifacts

CATEGORICAL_FEATURES: tuple[str, ...] = ("anchor_microcat",)

FEATURE_COLUMNS: tuple[str, ...] = (
    # Categorical context
    "anchor_microcat",
    # Stage 1 retrieval & multi-source signals
    "retrieval_score",
    "retrieval_rank",
    "n_sources",
    "src_user_hist",
    "uh_score",
    "src_anchor_i2i",
    "anchor_cos",
    "anchor_trans",
    "anchor_i2i_rank",
    "anchor_i2i_blend",
    "anchor_cos_x_trans",
    "src_ctx_i2i",
    "ctx_i2i_max",
    "ctx_i2i_sum",
    "ctx_i2i_hits",
    "ctx_i2i_mean",
    "src_two_hop",
    "two_hop_score",
    "two_hop_hits",
    "src_loc_pop",
    "loc_pop_score",
    "src_loc_hot",
    "loc_hot_score",
    "src_mr_pop",
    "mr_pop_score",
    # Geo match & geo-similarity interactions
    "same_location",
    "anchor_cos_same_loc",
    "anchor_trans_same_loc",
    "ctx_max_same_loc",
    "mr_pool_size",
    "ml_pool_size",
    # User-candidate direct re-engagement features
    "u_cand_views",
    "u_cand_is_fav",
    "u_cand_events",
    "u_cand_last_age_h",
    "u_cand_first_age_h",
    "u_cand_span_h",
    "u_cand_rel_to_anchor_h",
    "u_cand_seen_after_anchor",
    # User-anchor & user-context features
    "anchor_age_to_cutoff_h",
    "u_anchor_views",
    "u_anchor_is_fav",
    "u_anchor_is_msg",
    "u_anchor_events",
    "u_total_events",
    "u_total_views",
    "u_total_favs",
    "u_total_msgs",
    "u_total_items",
    "u_total_microcats",
    "u_views_24h",
    "u_msgs_24h",
    "u_global_msg_rate",
    "u_mr_items",
    "u_mr_views",
    "u_mr_favs",
    "u_mr_msgs",
    "u_mr_msg_rate",
    "u_mr_share_of_total",
    "u_cand_loc_items",
    "u_cand_loc_favs",
    "u_cand_loc_share",
    # Candidate item quality, velocity, and conversion features
    "cand_is_warm",
    "cand_views_28d",
    "cand_favs_28d",
    "cand_msgs_28d",
    "cand_users_28d",
    "cand_views_6h",
    "cand_favs_6h",
    "cand_msgs_6h",
    "cand_views_24h",
    "cand_favs_24h",
    "cand_msgs_24h",
    "cand_users_24h",
    "cand_views_72h",
    "cand_msgs_72h",
    "cand_views_7d",
    "cand_favs_7d",
    "cand_msgs_7d",
    "cand_decayed_score",
    "cand_last_age_h",
    "cand_first_age_h",
    "cand_msg_rate_28d",
    "cand_fav_rate_28d",
    "cand_msg_rate_7d",
    "cand_msg_rate_24h",
    "cand_fav_rate_24h",
    "cand_fav_per_user",
    "cand_msg_per_user",
    "cand_trend_24h_vs_7d",
    "cand_trend_6h_vs_24h",
    "cand_recent_24h_share",
    "cand_recent_6h_share",
    # Anchor item quality & anchor-vs-candidate comparisons
    "anchor_views_28d",
    "anchor_favs_28d",
    "anchor_msgs_28d",
    "anchor_users_28d",
    "anchor_decayed_score",
    "anchor_msg_rate_28d",
    "anchor_msg_rate_7d",
    "anchor_last_age_h",
    "anchor_first_age_h",
    "cand_to_anchor_views_ratio",
    "cand_to_anchor_decayed_ratio",
    "cand_to_anchor_msg_rate_ratio",
    "cand_minus_anchor_first_age_h",
    "cand_minus_anchor_last_age_h",
    # Listwise query-normalized features
    "n_cands_in_req",
    "req_same_loc_rate",
    "anchor_cos_rel_max",
    "anchor_trans_rel_max",
    "ctx_i2i_max_rel",
    "cand_decayed_rel_max",
    "cand_msg_rate_rel_mean",
    "retrieval_score_diff_max",
)


def compute_catalog_pool_sizes(catalog_df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Precompute active catalog item counts per `(microcat, region)` and `(microcat, location)`."""
    cat_keys = catalog_df.select(
        [
            "microcat_id",
            "location_id",
            pl.col("region_id").fill_null(NULL_REGION_SENTINEL).cast(pl.Int64).alias("region_key"),
        ]
    )
    mr_sizes = cat_keys.group_by(["microcat_id", "region_key"]).len().rename({"len": "mr_pool_size"})
    ml_sizes = cat_keys.group_by(["microcat_id", "location_id"]).len().rename({"len": "ml_pool_size"})
    return mr_sizes, ml_sizes


def build_ranking_features(
    batch: CandidateBatch,
    artifacts: OfflineArtifacts,
    mr_sizes_df: pl.DataFrame | None = None,
    ml_sizes_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Assemble full leak-free feature matrix aligned with `batch.candidates_df`.

    Preserves `req_pos`, `request_id`, `user_id`, `anchor_item_id`, `item_id` plus `FEATURE_COLUMNS`.
    """
    cutoff_us = artifacts.cutoff_us
    cands = batch.candidates_df
    user_items = batch.user_items_df
    user_prof = batch.user_profile_df

    if mr_sizes_df is None or ml_sizes_df is None:
        mr_sizes_df, ml_sizes_df = compute_catalog_pool_sizes(artifacts.catalog_df)

    # 1. User's summary within each (microcat_id, region_key)
    u_mr_stats = (
        user_items.group_by(["user_id", "microcat_id", "region_key"])
        .agg(
            [
                pl.len().cast(pl.Int16).alias("u_mr_items"),
                pl.col("u_views").sum().cast(pl.Int32).alias("u_mr_views"),
                pl.col("u_is_fav").sum().cast(pl.Int16).alias("u_mr_favs"),
                pl.col("u_is_msg").sum().cast(pl.Int16).alias("u_mr_msgs"),
            ]
        )
        .with_columns(
            ((pl.col("u_mr_msgs") + 0.2) / (pl.col("u_mr_views") + 5.0)).cast(pl.Float32).alias("u_mr_msg_rate")
        )
    )

    # 2. User's geo affinity per (microcat_id, location_id)
    u_loc_stats = user_items.group_by(["user_id", "microcat_id", "location_id"]).agg(
        [
            pl.len().cast(pl.Int16).alias("u_cand_loc_items"),
            pl.col("u_is_fav").sum().cast(pl.Int16).alias("u_cand_loc_favs"),
        ]
    )

    # 3. User-candidate direct interaction summary
    u_cand_stats = user_items.select(
        [
            "user_id",
            "item_id",
            pl.col("u_views").alias("u_cand_views"),
            pl.col("u_is_fav").cast(pl.Int8).alias("u_cand_is_fav"),
            pl.col("u_events").alias("u_cand_events"),
            pl.col("u_last_t").alias("u_cand_last_t"),
            pl.col("u_first_t").alias("u_cand_first_t"),
        ]
    )

    # 4. User-anchor interaction summary
    u_anchor_stats = user_items.select(
        [
            "user_id",
            pl.col("item_id").alias("anchor_item_id"),
            pl.col("u_views").alias("u_anchor_views"),
            pl.col("u_is_fav").cast(pl.Int8).alias("u_anchor_is_fav"),
            pl.col("u_is_msg").cast(pl.Int8).alias("u_anchor_is_msg"),
            pl.col("u_events").alias("u_anchor_events"),
        ]
    )

    # 5. Prepare candidate & anchor item stats tables
    item_stats = artifacts.item_stats_df
    cand_stats = item_stats.rename(
        {c: f"cand_{c[5:]}" for c in item_stats.columns if c.startswith("item_") and c != "item_id"}
    )
    anchor_stats = item_stats.select(
        [
            pl.col("item_id").alias("anchor_item_id"),
            pl.col("item_views_28d").alias("anchor_views_28d"),
            pl.col("item_favs_28d").alias("anchor_favs_28d"),
            pl.col("item_msgs_28d").alias("anchor_msgs_28d"),
            pl.col("item_users_28d").alias("anchor_users_28d"),
            pl.col("item_decayed_score").alias("anchor_decayed_score"),
            pl.col("item_msg_rate_28d").alias("anchor_msg_rate_28d"),
            pl.col("item_msg_rate_7d").alias("anchor_msg_rate_7d"),
            pl.col("item_last_age_h").alias("anchor_last_age_h"),
            pl.col("item_first_age_h").alias("anchor_first_age_h"),
        ]
    )

    # Perform all joins lazily/eagerly in Polars
    df = (
        cands.join(user_prof, on="user_id", how="left")
        .join(
            u_mr_stats,
            left_on=["user_id", "anchor_microcat", "anchor_region_key"],
            right_on=["user_id", "microcat_id", "region_key"],
            how="left",
        )
        .join(
            u_loc_stats,
            left_on=["user_id", "cand_microcat", "cand_location"],
            right_on=["user_id", "microcat_id", "location_id"],
            how="left",
        )
        .join(u_cand_stats, on=["user_id", "item_id"], how="left")
        .join(u_anchor_stats, on=["user_id", "anchor_item_id"], how="left")
        .join(cand_stats, on="item_id", how="left")
        .join(anchor_stats, on="anchor_item_id", how="left")
        .join(
            mr_sizes_df,
            left_on=["cand_microcat", "cand_region_key"],
            right_on=["microcat_id", "region_key"],
            how="left",
        )
        .join(
            ml_sizes_df,
            left_on=["cand_microcat", "cand_location"],
            right_on=["microcat_id", "location_id"],
            how="left",
        )
    )

    # Fill missing statistics and engineer derived & query-normalized features
    df = df.with_columns(
        [
            # Stage 1 derived
            (
                pl.col("src_user_hist")
                + pl.col("src_anchor_i2i")
                + pl.col("src_ctx_i2i")
                + pl.col("src_two_hop")
                + pl.col("src_loc_pop")
                + pl.col("src_loc_hot")
                + pl.col("src_mr_pop")
            )
            .cast(pl.Int8)
            .alias("n_sources"),
            (pl.col("anchor_cos") + 0.6 * pl.col("anchor_trans")).cast(pl.Float32).alias("anchor_i2i_blend"),
            (pl.col("anchor_cos") * pl.col("anchor_trans")).cast(pl.Float32).alias("anchor_cos_x_trans"),
            (pl.col("ctx_i2i_sum") / (pl.col("ctx_i2i_hits").cast(pl.Float32) + 1e-6))
            .cast(pl.Float32)
            .alias("ctx_i2i_mean"),
            (pl.col("anchor_cos") * pl.col("same_location").cast(pl.Float32)).alias("anchor_cos_same_loc"),
            (pl.col("anchor_trans") * pl.col("same_location").cast(pl.Float32)).alias("anchor_trans_same_loc"),
            (pl.col("ctx_i2i_max") * pl.col("same_location").cast(pl.Float32)).alias("ctx_max_same_loc"),
            pl.col("mr_pool_size").fill_null(0).cast(pl.Int32),
            pl.col("ml_pool_size").fill_null(0).cast(pl.Int32),
            # User-candidate direct
            pl.col("u_cand_views").fill_null(0).cast(pl.Int16),
            pl.col("u_cand_is_fav").fill_null(0).cast(pl.Int8),
            pl.col("u_cand_events").fill_null(0).cast(pl.Int16),
            pl.when(pl.col("u_cand_last_t").is_not_null())
            .then((cutoff_us - pl.col("u_cand_last_t")).cast(pl.Float32) / US_PER_HOUR)
            .otherwise(999.0)
            .alias("u_cand_last_age_h"),
            pl.when(pl.col("u_cand_first_t").is_not_null())
            .then((cutoff_us - pl.col("u_cand_first_t")).cast(pl.Float32) / US_PER_HOUR)
            .otherwise(999.0)
            .alias("u_cand_first_age_h"),
            pl.when(pl.col("u_cand_last_t").is_not_null())
            .then((pl.col("u_cand_last_t") - pl.col("u_cand_first_t")).cast(pl.Float32) / US_PER_HOUR)
            .otherwise(-1.0)
            .alias("u_cand_span_h"),
            pl.when(pl.col("u_cand_last_t").is_not_null())
            .then((pl.col("u_cand_last_t") - pl.col("anchor_view_offset_us")).cast(pl.Float32) / US_PER_HOUR)
            .otherwise(-999.0)
            .alias("u_cand_rel_to_anchor_h"),
            pl.when(pl.col("u_cand_last_t").is_not_null() & (pl.col("u_cand_last_t") > pl.col("anchor_view_offset_us")))
            .then(1)
            .otherwise(0)
            .cast(pl.Int8)
            .alias("u_cand_seen_after_anchor"),
            # User-anchor & global user
            ((cutoff_us - pl.col("anchor_view_offset_us")).cast(pl.Float32) / US_PER_HOUR).alias(
                "anchor_age_to_cutoff_h"
            ),
            pl.col("u_anchor_views").fill_null(0).cast(pl.Int16),
            pl.col("u_anchor_is_fav").fill_null(0).cast(pl.Int8),
            pl.col("u_anchor_is_msg").fill_null(0).cast(pl.Int8),
            pl.col("u_anchor_events").fill_null(0).cast(pl.Int16),
            pl.col("u_total_events").fill_null(0).cast(pl.Int32),
            pl.col("u_total_views").fill_null(0).cast(pl.Int32),
            pl.col("u_total_favs").fill_null(0).cast(pl.Int32),
            pl.col("u_total_msgs").fill_null(0).cast(pl.Int32),
            pl.col("u_total_items").fill_null(0).cast(pl.Int32),
            pl.col("u_total_microcats").fill_null(0).cast(pl.Int16),
            pl.col("u_views_24h").fill_null(0).cast(pl.Int32),
            pl.col("u_msgs_24h").fill_null(0).cast(pl.Int32),
            pl.col("u_global_msg_rate").fill_null(0.025).cast(pl.Float32),
            pl.col("u_mr_items").fill_null(0).cast(pl.Int16),
            pl.col("u_mr_views").fill_null(0).cast(pl.Int32),
            pl.col("u_mr_favs").fill_null(0).cast(pl.Int16),
            pl.col("u_mr_msgs").fill_null(0).cast(pl.Int16),
            pl.col("u_mr_msg_rate").fill_null(0.04).cast(pl.Float32),
            pl.col("u_cand_loc_items").fill_null(0).cast(pl.Int16),
            pl.col("u_cand_loc_favs").fill_null(0).cast(pl.Int16),
            # Candidate item stats fills
            pl.col("cand_views_28d").is_not_null().cast(pl.Int8).alias("cand_is_warm"),
            pl.col("cand_views_28d").fill_null(0).cast(pl.Int32),
            pl.col("cand_favs_28d").fill_null(0).cast(pl.Int32),
            pl.col("cand_msgs_28d").fill_null(0).cast(pl.Int32),
            pl.col("cand_users_28d").fill_null(0).cast(pl.Int32),
            pl.col("cand_views_6h").fill_null(0).cast(pl.Int32),
            pl.col("cand_favs_6h").fill_null(0).cast(pl.Int32),
            pl.col("cand_msgs_6h").fill_null(0).cast(pl.Int32),
            pl.col("cand_views_24h").fill_null(0).cast(pl.Int32),
            pl.col("cand_favs_24h").fill_null(0).cast(pl.Int32),
            pl.col("cand_msgs_24h").fill_null(0).cast(pl.Int32),
            pl.col("cand_users_24h").fill_null(0).cast(pl.Int32),
            pl.col("cand_views_72h").fill_null(0).cast(pl.Int32),
            pl.col("cand_msgs_72h").fill_null(0).cast(pl.Int32),
            pl.col("cand_views_7d").fill_null(0).cast(pl.Int32),
            pl.col("cand_favs_7d").fill_null(0).cast(pl.Int32),
            pl.col("cand_msgs_7d").fill_null(0).cast(pl.Int32),
            pl.col("cand_decayed_score").fill_null(0.0).cast(pl.Float32),
            pl.col("cand_last_age_h").fill_null(999.0).cast(pl.Float32),
            pl.col("cand_first_age_h").fill_null(999.0).cast(pl.Float32),
            pl.col("cand_msg_rate_28d").fill_null(0.025).cast(pl.Float32),
            pl.col("cand_fav_rate_28d").fill_null(0.05).cast(pl.Float32),
            pl.col("cand_msg_rate_7d").fill_null(0.03).cast(pl.Float32),
            pl.col("cand_trend_24h_vs_7d").fill_null(1.0).cast(pl.Float32),
            pl.col("cand_trend_6h_vs_24h").fill_null(1.0).cast(pl.Float32),
            # Anchor item stats fills
            pl.col("anchor_views_28d").fill_null(0).cast(pl.Int32),
            pl.col("anchor_favs_28d").fill_null(0).cast(pl.Int32),
            pl.col("anchor_msgs_28d").fill_null(0).cast(pl.Int32),
            pl.col("anchor_users_28d").fill_null(0).cast(pl.Int32),
            pl.col("anchor_decayed_score").fill_null(0.0).cast(pl.Float32),
            pl.col("anchor_msg_rate_28d").fill_null(0.025).cast(pl.Float32),
            pl.col("anchor_msg_rate_7d").fill_null(0.03).cast(pl.Float32),
            pl.col("anchor_last_age_h").fill_null(999.0).cast(pl.Float32),
            pl.col("anchor_first_age_h").fill_null(999.0).cast(pl.Float32),
        ]
    ).with_columns(
        [
            # Derived ratios & shares (now safe because nulls are filled)
            (pl.col("u_mr_items").cast(pl.Float32) / (pl.col("u_total_items").cast(pl.Float32) + 1.0)).alias(
                "u_mr_share_of_total"
            ),
            (pl.col("u_cand_loc_items").cast(pl.Float32) / (pl.col("u_mr_items").cast(pl.Float32) + 1.0)).alias(
                "u_cand_loc_share"
            ),
            ((pl.col("cand_msgs_24h").cast(pl.Float32) + 0.1) / (pl.col("cand_views_24h").cast(pl.Float32) + 5.0)).alias(
                "cand_msg_rate_24h"
            ),
            ((pl.col("cand_favs_24h").cast(pl.Float32) + 0.2) / (pl.col("cand_views_24h").cast(pl.Float32) + 5.0)).alias(
                "cand_fav_rate_24h"
            ),
            ((pl.col("cand_favs_28d").cast(pl.Float32) + 0.5) / (pl.col("cand_users_28d").cast(pl.Float32) + 5.0)).alias(
                "cand_fav_per_user"
            ),
            ((pl.col("cand_msgs_28d").cast(pl.Float32) + 0.2) / (pl.col("cand_users_28d").cast(pl.Float32) + 5.0)).alias(
                "cand_msg_per_user"
            ),
            ((pl.col("cand_views_24h").cast(pl.Float32) + 0.1) / (pl.col("cand_views_28d").cast(pl.Float32) + 1.0)).alias(
                "cand_recent_24h_share"
            ),
            ((pl.col("cand_views_6h").cast(pl.Float32) + 0.05) / (pl.col("cand_views_24h").cast(pl.Float32) + 0.5)).alias(
                "cand_recent_6h_share"
            ),
            ((pl.col("cand_views_28d").cast(pl.Float32) + 1.0) / (pl.col("anchor_views_28d").cast(pl.Float32) + 1.0)).alias(
                "cand_to_anchor_views_ratio"
            ),
            ((pl.col("cand_decayed_score") + 0.5) / (pl.col("anchor_decayed_score") + 0.5)).alias(
                "cand_to_anchor_decayed_ratio"
            ),
            ((pl.col("cand_msg_rate_7d") + 0.005) / (pl.col("anchor_msg_rate_7d") + 0.005)).alias(
                "cand_to_anchor_msg_rate_ratio"
            ),
            (pl.col("cand_first_age_h") - pl.col("anchor_first_age_h")).alias("cand_minus_anchor_first_age_h"),
            (pl.col("cand_last_age_h") - pl.col("anchor_last_age_h")).alias("cand_minus_anchor_last_age_h"),
            # Listwise query-normalized features
            pl.len().over("req_pos").cast(pl.Int16).alias("n_cands_in_req"),
            pl.col("same_location").cast(pl.Float32).mean().over("req_pos").alias("req_same_loc_rate"),
            (pl.col("anchor_cos") / (pl.col("anchor_cos").max().over("req_pos") + 1e-6)).alias("anchor_cos_rel_max"),
            (pl.col("anchor_trans") / (pl.col("anchor_trans").max().over("req_pos") + 1e-6)).alias(
                "anchor_trans_rel_max"
            ),
            (pl.col("ctx_i2i_max") / (pl.col("ctx_i2i_max").max().over("req_pos") + 1e-6)).alias("ctx_i2i_max_rel"),
            (pl.col("cand_decayed_score") / (pl.col("cand_decayed_score").max().over("req_pos") + 1e-6)).alias(
                "cand_decayed_rel_max"
            ),
            (pl.col("cand_msg_rate_7d") - pl.col("cand_msg_rate_7d").mean().over("req_pos")).alias(
                "cand_msg_rate_rel_mean"
            ),
            (pl.col("retrieval_score") - pl.col("retrieval_score").max().over("req_pos")).alias(
                "retrieval_score_diff_max"
            ),
        ]
    )

    key_cols = ["req_pos", "request_id", "user_id", "anchor_item_id", "item_id"]
    return df.select([*key_cols, *FEATURE_COLUMNS])
