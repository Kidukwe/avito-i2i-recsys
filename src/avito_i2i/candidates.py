"""Stage 1 multi-source candidate generation targeting Recall@100."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from avito_i2i.config import NULL_REGION_SENTINEL, US_PER_DAY, PipelineConfig
from avito_i2i.index import I2ICSRIndex, OfflineArtifacts


@dataclass
class CandidateBatch:
    """Generated candidates along with scoped user context tables for Stage 2 features."""

    candidates_df: pl.DataFrame
    user_items_df: pl.DataFrame
    user_profile_df: pl.DataFrame


def _extract_user_scoped_history(
    requests_df: pl.DataFrame,
    history_lf: pl.LazyFrame,
    catalog_df: pl.DataFrame,
    cutoff_us: int,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Load strictly `< cutoff_us` history for request users in a single lazy pass.

    Returns:
        messaged_df: unique `(user_id, item_id)` with `first_text_message < cutoff_us` (hard-excluded).
        user_items_df: active catalog interactions `(user_id, item_id, microcat_id, location_id, region_key, ...)`.
        user_profile_df: global per-user engagement stats (`u_total_events`, `u_total_favs`, `u_total_msgs`, ...).
    """
    req_users = requests_df.select("user_id").unique().lazy()
    cat_meta = catalog_df.lazy().select(
        [
            pl.col("item_id").cast(pl.Int32),
            pl.col("microcat_id").cast(pl.Int32),
            pl.col("location_id").cast(pl.Int32),
            pl.col("region_id").fill_null(NULL_REGION_SENTINEL).cast(pl.Int64).alias("region_key"),
        ]
    )

    user_hist_lf = (
        history_lf.filter(pl.col("event_time_offset_us") < cutoff_us)
        .with_columns(
            [
                pl.col("user_id").cast(pl.Int32),
                pl.col("item_id").cast(pl.Int32),
            ]
        )
        .join(req_users, on="user_id", how="inner")
    )

    # Materialize per-batch user history once (for 45k users ~ 3-5M rows, takes <0.5s and avoids 3 scans)
    user_hist_df = user_hist_lf.collect()

    messaged_df = (
        user_hist_df.filter(pl.col("event_type") == "first_text_message")
        .select(["user_id", "item_id"])
        .unique()
    )

    user_profile_df = (
        user_hist_df.group_by("user_id")
        .agg(
            [
                pl.len().cast(pl.Int32).alias("u_total_events"),
                (pl.col("event_type") == "view").sum().cast(pl.Int32).alias("u_total_views"),
                (pl.col("event_type") == "favorite").sum().cast(pl.Int32).alias("u_total_favs"),
                (pl.col("event_type") == "first_text_message").sum().cast(pl.Int32).alias("u_total_msgs"),
                pl.col("item_id").n_unique().cast(pl.Int32).alias("u_total_items"),
                pl.col("microcat_id").n_unique().cast(pl.Int16).alias("u_total_microcats"),
                pl.col("event_time_offset_us").max().alias("u_global_last_t"),
                (
                    (pl.col("event_time_offset_us") >= cutoff_us - US_PER_DAY)
                    & (pl.col("event_type") == "view")
                ).sum().cast(pl.Int32).alias("u_views_24h"),
                (
                    (pl.col("event_time_offset_us") >= cutoff_us - US_PER_DAY)
                    & (pl.col("event_type") == "first_text_message")
                ).sum().cast(pl.Int32).alias("u_msgs_24h"),
            ]
        )
        .with_columns(
            ((pl.col("u_total_msgs") + 0.5) / (pl.col("u_total_views") + 20.0))
            .cast(pl.Float32)
            .alias("u_global_msg_rate")
        )
    )

    req_mr = (
        requests_df.select(
            [
                "user_id",
                pl.col("anchor_microcat").alias("microcat_id"),
                pl.col("anchor_region").fill_null(NULL_REGION_SENTINEL).cast(pl.Int64).alias("region_key"),
            ]
        )
        .unique()
        .lazy()
    )

    user_items_df = (
        user_hist_df.lazy()
        .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
        .join(cat_meta, on="item_id", how="inner")
        .join(req_mr, on=["user_id", "microcat_id", "region_key"], how="inner")
        .group_by(["user_id", "item_id", "microcat_id", "location_id", "region_key"])
        .agg(
            [
                (pl.col("event_type") == "view").sum().cast(pl.Int16).alias("u_views"),
                (pl.col("event_type") == "favorite").any().alias("u_is_fav"),
                (pl.col("event_type") == "first_text_message").any().alias("u_is_msg"),
                pl.col("event_time_offset_us").max().alias("u_last_t"),
                pl.col("event_time_offset_us").min().alias("u_first_t"),
                pl.len().cast(pl.Int16).alias("u_events"),
            ]
        )
        .collect()
    )
    return messaged_df.with_columns(pl.col("item_id").cast(pl.Int32)), user_items_df, user_profile_df


def _i2i_frame_for_items(
    i2i_index: I2ICSRIndex,
    seed_items: np.ndarray,
    max_per_item: int | None = None,
) -> pl.DataFrame:
    """Vectorized lookup returning `(seed_idx, item_id, sim_cos, sim_trans, rank_0)`."""
    q_pos, nbrs, cos, trans, rank = i2i_index.extract_rows(seed_items, max_per_item=max_per_item)
    return pl.DataFrame(
        {
            "seed_pos": q_pos,
            "item_id": nbrs,
            "sim_cos": cos,
            "sim_trans": trans,
            "i2i_rank": rank,
        }
    )


def generate_candidates_batch(
    requests_df: pl.DataFrame,
    artifacts: OfflineArtifacts,
    history_lf: pl.LazyFrame,
    config: PipelineConfig,
    catalog_fallback_pool: pl.DataFrame | None = None,
) -> CandidateBatch:
    """Generate up to `config.max_candidates` eligible candidates per request with source features.

    Sources combined:
      1. User's own unmessaged active history in same (microcat_id, region_id).
      2. Anchor item direct i2i neighbors (Cosine + Directed Intent Transition).
      3. User-context multi-anchor i2i neighbors (from user's top recent/engaged items in same microcat+region).
      4. 2-hop i2i expansion from anchor's top neighbors (lifts Recall@100 for sparse anchors).
      5. (microcat_id, location_id) & (microcat_id, region_id) popularity/conversion leaders (+ catalog fallback).
    """
    cutoff_us = artifacts.cutoff_us
    tau_user_us = 3.0 * US_PER_DAY

    reqs = requests_df.with_row_index("req_pos").with_columns(
        [
            pl.col("user_id").cast(pl.Int32),
            pl.col("anchor_item_id").cast(pl.Int32),
            pl.col("anchor_microcat").cast(pl.Int32),
            pl.col("anchor_location").cast(pl.Int32),
            pl.col("anchor_region").fill_null(NULL_REGION_SENTINEL).cast(pl.Int64).alias("anchor_region_key"),
        ]
    )

    messaged_df, user_items_df, user_profile_df = _extract_user_scoped_history(
        requests_df=reqs,
        history_lf=history_lf,
        catalog_df=artifacts.catalog_df,
        cutoff_us=cutoff_us,
    )

    # Personal engagement strength per (user_id, item_id) used both for Source 1 and Source 3 seeds.
    user_items_scored = user_items_df.with_columns(
        (
            (
                pl.when(pl.col("u_is_msg"))
                .then(4.0)
                .when(pl.col("u_is_fav"))
                .then(3.5)
                .otherwise(1.0 + 0.35 * pl.col("u_views").cast(pl.Float32).log1p())
            )
            * ((pl.col("u_last_t") - cutoff_us).cast(pl.Float64) / tau_user_us).exp()
        )
        .cast(pl.Float32)
        .alias("u_affinity")
    )

    # --- Source 1: User's own unmessaged active history in same (microcat, region) ---
    src_user_hist = (
        reqs.select(["req_pos", "user_id", "anchor_item_id", "anchor_microcat", "anchor_region_key", "anchor_location"])
        .join(
            user_items_scored.filter(~pl.col("u_is_msg")),
            left_on=["user_id", "anchor_microcat", "anchor_region_key"],
            right_on=["user_id", "microcat_id", "region_key"],
            how="inner",
        )
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .with_columns(
            (
                pl.col("u_affinity")
                * pl.when(pl.col("location_id") == pl.col("anchor_location")).then(1.3).otherwise(1.0)
            ).alias("uh_score")
        )
        .sort(["req_pos", "uh_score", "item_id"], descending=[False, True, False])
        .group_by("req_pos", maintain_order=True)
        .head(config.user_hist_max_items)
        .select(
            [
                "req_pos",
                "item_id",
                pl.lit(1, dtype=pl.Int8).alias("src_user_hist"),
                "uh_score",
            ]
        )
    )

    # --- Source 2: Anchor direct i2i neighbors ---
    anchor_arr = reqs["anchor_item_id"].to_numpy().astype(np.int32)
    q_pos, nbrs, cos, trans, rank = artifacts.i2i_index.extract_rows(
        anchor_arr, max_per_item=config.i2i_top_k
    )
    src_anchor_i2i = pl.DataFrame(
        {
            "req_pos": q_pos.astype(np.uint32),
            "item_id": nbrs,
            "anchor_cos": cos,
            "anchor_trans": trans,
            "anchor_i2i_rank": rank,
            "src_anchor_i2i": np.ones(len(q_pos), dtype=np.int8),
        }
    )

    # --- Source 3: User-context multi-anchor i2i ---
    # Use user's top engaged items in the same (microcat, region) (excluding anchor itself, including messaged!)
    user_seeds = (
        reqs.select(["req_pos", "user_id", "anchor_item_id", "anchor_microcat", "anchor_region_key"])
        .join(
            user_items_scored,
            left_on=["user_id", "anchor_microcat", "anchor_region_key"],
            right_on=["user_id", "microcat_id", "region_key"],
            how="inner",
        )
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .sort(["req_pos", "u_affinity", "item_id"], descending=[False, True, False])
        .group_by("req_pos", maintain_order=True)
        .head(config.user_anchor_context_items)
        .select(["req_pos", "item_id", "u_affinity"])
    )

    if user_seeds.height > 0:
        unique_seed_items = user_seeds["item_id"].unique().to_numpy().astype(np.int32)
        seed_map_df = pl.DataFrame(
            {"seed_pos": np.arange(len(unique_seed_items), dtype=np.int32), "seed_item_id": unique_seed_items}
        )
        seed_edges = (
            _i2i_frame_for_items(
                artifacts.i2i_index,
                unique_seed_items,
                max_per_item=config.user_context_i2i_per_item,
            )
            .join(seed_map_df, on="seed_pos", how="inner")
            .drop("seed_pos")
        )

        src_ctx_i2i = (
            user_seeds.join(seed_edges, left_on="item_id", right_on="seed_item_id", how="inner")
            .rename({"item_id_right": "cand_item_id"})
            .with_columns(
                (pl.col("u_affinity") * (pl.col("sim_cos") + 0.6 * pl.col("sim_trans"))).alias("weighted_sim")
            )
            .group_by(["req_pos", "cand_item_id"])
            .agg(
                [
                    pl.col("weighted_sim").max().cast(pl.Float32).alias("ctx_i2i_max"),
                    pl.col("weighted_sim").sum().cast(pl.Float32).alias("ctx_i2i_sum"),
                    pl.len().cast(pl.Int16).alias("ctx_i2i_hits"),
                    pl.lit(1, dtype=pl.Int8).alias("src_ctx_i2i"),
                ]
            )
            .rename({"cand_item_id": "item_id"})
            .sort(["req_pos", "ctx_i2i_sum", "item_id"], descending=[False, True, False])
            .group_by("req_pos", maintain_order=True)
            .head(80)
        )
    else:
        src_ctx_i2i = pl.DataFrame(
            schema={
                "req_pos": pl.UInt32,
                "item_id": pl.Int32,
                "ctx_i2i_max": pl.Float32,
                "ctx_i2i_sum": pl.Float32,
                "ctx_i2i_hits": pl.Int16,
                "src_ctx_i2i": pl.Int8,
            }
        )

    # --- Source 4: 2-hop i2i expansion from anchor's top neighbors ---
    hop1_seeds = (
        src_anchor_i2i.filter(pl.col("anchor_i2i_rank") < config.two_hop_seed_items)
        .select(
            [
                "req_pos",
                pl.col("item_id").alias("hop1_item_id"),
                (pl.col("anchor_cos") + 0.5 * pl.col("anchor_trans")).alias("hop1_w"),
            ]
        )
    )
    if hop1_seeds.height > 0:
        uniq_hop1 = hop1_seeds["hop1_item_id"].unique().to_numpy().astype(np.int32)
        hop1_map = pl.DataFrame(
            {"seed_pos": np.arange(len(uniq_hop1), dtype=np.int32), "hop1_item_id": uniq_hop1}
        )
        hop2_edges = (
            _i2i_frame_for_items(
                artifacts.i2i_index,
                uniq_hop1,
                max_per_item=config.two_hop_per_seed,
            )
            .join(hop1_map, on="seed_pos", how="inner")
            .drop("seed_pos")
        )
        src_two_hop = (
            hop1_seeds.join(hop2_edges, on="hop1_item_id", how="inner")
            .with_columns(
                (pl.col("hop1_w") * (pl.col("sim_cos") + 0.5 * pl.col("sim_trans"))).alias("hop2_w")
            )
            .group_by(["req_pos", "item_id"])
            .agg(
                [
                    pl.col("hop2_w").sum().cast(pl.Float32).alias("two_hop_score"),
                    pl.len().cast(pl.Int16).alias("two_hop_hits"),
                    pl.lit(1, dtype=pl.Int8).alias("src_two_hop"),
                ]
            )
            .sort(["req_pos", "two_hop_score", "item_id"], descending=[False, True, False])
            .group_by("req_pos", maintain_order=True)
            .head(50)
        )
    else:
        src_two_hop = pl.DataFrame(
            schema={
                "req_pos": pl.UInt32,
                "item_id": pl.Int32,
                "two_hop_score": pl.Float32,
                "two_hop_hits": pl.Int16,
                "src_two_hop": pl.Int8,
            }
        )

    # --- Source 5: Geo-category popularity & conversion leaders ---
    # Take top-60 from same (microcat, location) and top-40 from same (microcat, region).
    src_loc_pop = (
        reqs.select(["req_pos", "anchor_microcat", "anchor_location"])
        .join(
            artifacts.loc_top_df.sort(["microcat_id", "location_id", "pop_score", "item_id"], descending=[False, False, True, False])
            .group_by(["microcat_id", "location_id"], maintain_order=True)
            .head(60),
            left_on=["anchor_microcat", "anchor_location"],
            right_on=["microcat_id", "location_id"],
            how="inner",
        )
        .select(
            [
                "req_pos",
                "item_id",
                pl.col("pop_score").cast(pl.Float32).alias("loc_pop_score"),
                pl.lit(1, dtype=pl.Int8).alias("src_loc_pop"),
            ]
        )
    )

    src_loc_hot = (
        reqs.select(["req_pos", "anchor_microcat", "anchor_location"])
        .join(
            artifacts.loc_hot_df.sort(["microcat_id", "location_id", "hot_24h_score", "item_id"], descending=[False, False, True, False])
            .group_by(["microcat_id", "location_id"], maintain_order=True)
            .head(20),
            left_on=["anchor_microcat", "anchor_location"],
            right_on=["microcat_id", "location_id"],
            how="inner",
        )
        .select(
            [
                "req_pos",
                "item_id",
                pl.col("hot_24h_score").cast(pl.Float32).alias("loc_hot_score"),
                pl.lit(1, dtype=pl.Int8).alias("src_loc_hot"),
            ]
        )
    )

    src_mr_pop = (
        reqs.select(["req_pos", "anchor_microcat", "anchor_region_key"])
        .join(
            artifacts.mr_top_df.sort(["microcat_id", "region_key", "pop_score", "item_id"], descending=[False, False, True, False])
            .group_by(["microcat_id", "region_key"], maintain_order=True)
            .head(40),
            left_on=["anchor_microcat", "anchor_region_key"],
            right_on=["microcat_id", "region_key"],
            how="inner",
        )
        .select(
            [
                "req_pos",
                "item_id",
                pl.col("pop_score").cast(pl.Float32).alias("mr_pop_score"),
                pl.lit(1, dtype=pl.Int8).alias("src_mr_pop"),
            ]
        )
    )

    # --- Merge all candidate sources cleanly ---
    # Union keys first, then attach per-source features via left joins.
    def _keys(df: pl.DataFrame) -> pl.DataFrame:
        return df.select([pl.col("req_pos").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32)])

    all_keys = pl.concat(
        [
            _keys(src_user_hist),
            _keys(src_anchor_i2i),
            _keys(src_ctx_i2i),
            _keys(src_two_hop),
            _keys(src_loc_pop),
            _keys(src_loc_hot),
            _keys(src_mr_pop),
        ]
    ).unique(subset=["req_pos", "item_id"])

    # Filter hard constraints: != anchor_item_id, active in catalog + same (microcat, region), not messaged
    cat_check = artifacts.catalog_df.select(
        [
            pl.col("item_id").cast(pl.Int32),
            pl.col("microcat_id").cast(pl.Int32).alias("cand_microcat"),
            pl.col("location_id").cast(pl.Int32).alias("cand_location"),
            pl.col("region_id").fill_null(NULL_REGION_SENTINEL).cast(pl.Int64).alias("cand_region_key"),
        ]
    )

    candidates = (
        all_keys.join(
            reqs.select(
                [
                    "req_pos",
                    "request_id",
                    "user_id",
                    "anchor_item_id",
                    "anchor_view_offset_us",
                    "anchor_microcat",
                    "anchor_location",
                    "anchor_region_key",
                ]
            ),
            on="req_pos",
            how="inner",
        )
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(cat_check, on="item_id", how="inner")
        .filter(
            (pl.col("cand_microcat") == pl.col("anchor_microcat"))
            & (pl.col("cand_region_key") == pl.col("anchor_region_key"))
        )
        .join(messaged_df, on=["user_id", "item_id"], how="anti")
    )

    # Attach source scores (null -> 0)
    candidates = (
        candidates.join(src_user_hist, on=["req_pos", "item_id"], how="left")
        .join(src_anchor_i2i, on=["req_pos", "item_id"], how="left")
        .join(src_ctx_i2i, on=["req_pos", "item_id"], how="left")
        .join(src_two_hop, on=["req_pos", "item_id"], how="left")
        .join(src_loc_pop, on=["req_pos", "item_id"], how="left")
        .join(src_loc_hot, on=["req_pos", "item_id"], how="left")
        .join(src_mr_pop, on=["req_pos", "item_id"], how="left")
        .with_columns(
            [
                pl.col("src_user_hist").fill_null(0),
                pl.col("uh_score").fill_null(0.0),
                pl.col("src_anchor_i2i").fill_null(0),
                pl.col("anchor_cos").fill_null(0.0),
                pl.col("anchor_trans").fill_null(0.0),
                pl.col("anchor_i2i_rank").fill_null(999),
                pl.col("src_ctx_i2i").fill_null(0),
                pl.col("ctx_i2i_max").fill_null(0.0),
                pl.col("ctx_i2i_sum").fill_null(0.0),
                pl.col("ctx_i2i_hits").fill_null(0),
                pl.col("src_two_hop").fill_null(0),
                pl.col("two_hop_score").fill_null(0.0),
                pl.col("two_hop_hits").fill_null(0),
                pl.col("src_loc_pop").fill_null(0),
                pl.col("loc_pop_score").fill_null(0.0),
                pl.col("src_loc_hot").fill_null(0),
                pl.col("loc_hot_score").fill_null(0.0),
                pl.col("src_mr_pop").fill_null(0),
                pl.col("mr_pop_score").fill_null(0.0),
                (pl.col("cand_location") == pl.col("anchor_location")).cast(pl.Int8).alias("same_location"),
            ]
        )
    )

    # Compute fast, leak-free Stage 1 retrieval blend score to prune to <= max_candidates.
    # Avoid letting global/location popularity drown out personalized i2i & re-engagement signals.
    candidates = (
        candidates.with_columns(
            (
                2.5 * pl.col("uh_score").log1p()
                + 5.0 * pl.col("anchor_cos")
                + 3.5 * pl.col("anchor_trans")
                + 2.0 * pl.col("ctx_i2i_max")
                + 0.6 * pl.col("ctx_i2i_sum").log1p()
                + 2.2 * pl.col("two_hop_score")
                + 0.35 * pl.col("same_location").cast(pl.Float32) * (1.0 - 0.8 * ((pl.col("src_loc_pop") == 1) | (pl.col("src_loc_hot") == 1)).cast(pl.Float32) * (pl.col("src_anchor_i2i") == 0).cast(pl.Float32) * (pl.col("src_ctx_i2i") == 0).cast(pl.Float32))
                + 0.04 * pl.col("loc_pop_score").log1p()
                + 0.008 * pl.col("loc_hot_score").log1p()
                + 0.015 * pl.col("mr_pop_score").log1p()
            )
            .cast(pl.Float32)
            .alias("retrieval_score")
        )
        .sort(["req_pos", "retrieval_score", "item_id"], descending=[False, True, False])
        .group_by("req_pos", maintain_order=True)
        .head(config.max_candidates)
        .with_columns(
            pl.int_range(pl.len(), dtype=pl.Int16).over("req_pos").alias("retrieval_rank")
        )
    )

    # Rare fallback: if any request got < 10 candidates (e.g. cold tiny category), top up from catalog_fallback_pool.
    if catalog_fallback_pool is not None:
        fb_pool = catalog_fallback_pool.select(
            [
                pl.col("microcat_id").cast(pl.Int32),
                pl.col("region_key").cast(pl.Int64),
                pl.col("location_id").cast(pl.Int32),
                pl.col("item_id").cast(pl.Int32),
            ]
        )
        counts = candidates.group_by("req_pos").len().rename({"len": "n_cands"})
        sparse_reqs = (
            reqs.select(["req_pos", "request_id", "user_id", "anchor_item_id", "anchor_view_offset_us",
                         "anchor_microcat", "anchor_location", "anchor_region_key"])
            .join(counts, on="req_pos", how="left")
            .filter(pl.col("n_cands").fill_null(0) < config.top_k_output)
        )
        if sparse_reqs.height > 0:
            extra = (
                sparse_reqs.join(
                    fb_pool,
                    left_on=["anchor_microcat", "anchor_region_key"],
                    right_on=["microcat_id", "region_key"],
                    how="inner",
                )
                .filter(pl.col("item_id") != pl.col("anchor_item_id"))
                .join(messaged_df, on=["user_id", "item_id"], how="anti")
                .join(candidates.select(["req_pos", "item_id"]), on=["req_pos", "item_id"], how="anti")
                .sort(["req_pos", "item_id"])
                .group_by("req_pos", maintain_order=True)
                .head(config.top_k_output)
                .with_columns(
                    [
                        pl.col("anchor_microcat").alias("cand_microcat"),
                        pl.col("location_id").alias("cand_location"),
                        pl.col("anchor_region_key").alias("cand_region_key"),
                        pl.lit(0, dtype=pl.Int8).alias("src_user_hist"),
                        pl.lit(0.0, dtype=pl.Float32).alias("uh_score"),
                        pl.lit(0, dtype=pl.Int8).alias("src_anchor_i2i"),
                        pl.lit(0.0, dtype=pl.Float32).alias("anchor_cos"),
                        pl.lit(0.0, dtype=pl.Float32).alias("anchor_trans"),
                        pl.lit(999, dtype=pl.Int16).alias("anchor_i2i_rank"),
                        pl.lit(0, dtype=pl.Int8).alias("src_ctx_i2i"),
                        pl.lit(0.0, dtype=pl.Float32).alias("ctx_i2i_max"),
                        pl.lit(0.0, dtype=pl.Float32).alias("ctx_i2i_sum"),
                        pl.lit(0, dtype=pl.Int16).alias("ctx_i2i_hits"),
                        pl.lit(0, dtype=pl.Int8).alias("src_two_hop"),
                        pl.lit(0.0, dtype=pl.Float32).alias("two_hop_score"),
                        pl.lit(0, dtype=pl.Int16).alias("two_hop_hits"),
                        pl.lit(0, dtype=pl.Int8).alias("src_loc_pop"),
                        pl.lit(0.0, dtype=pl.Float32).alias("loc_pop_score"),
                        pl.lit(0, dtype=pl.Int8).alias("src_loc_hot"),
                        pl.lit(0.0, dtype=pl.Float32).alias("loc_hot_score"),
                        pl.lit(0, dtype=pl.Int8).alias("src_mr_pop"),
                        pl.lit(0.0, dtype=pl.Float32).alias("mr_pop_score"),
                        (pl.col("location_id") == pl.col("anchor_location")).cast(pl.Int8).alias("same_location"),
                        pl.lit(-1.0, dtype=pl.Float32).alias("retrieval_score"),
                        pl.lit(999, dtype=pl.Int16).alias("retrieval_rank"),
                    ]
                )
                .select(candidates.columns)
            )
            if extra.height > 0:
                candidates = (
                    pl.concat([candidates, extra])
                    .sort(["req_pos", "retrieval_score", "item_id"], descending=[False, True, False])
                    .with_columns(
                        pl.int_range(pl.len(), dtype=pl.Int16).over("req_pos").alias("retrieval_rank")
                    )
                )

    return CandidateBatch(
        candidates_df=candidates,
        user_items_df=user_items_df,
        user_profile_df=user_profile_df,
    )
