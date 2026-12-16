"""Offline precomputable leak-free artifacts: item stats, geo-category pools, and sparse i2i graph."""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from avito_i2i.config import NULL_REGION_SENTINEL, US_PER_DAY, US_PER_HOUR, PipelineConfig

logger = logging.getLogger(__name__)


@dataclass
class I2ICSRIndex:
    """Compact CSR representation of precomputed item-to-item neighbors.

    Sorted `item_ids` allows O(log N) vectorized lookup via `np.searchsorted`,
    matching how a production Redis/RocksDB KV store serves `anchor_item_id -> neighbors`.
    """

    item_ids: np.ndarray        # int32, sorted ascending, shape (N_indexed,)
    indptr: np.ndarray          # int64, shape (N_indexed + 1,)
    nbr_ids: np.ndarray         # int32, shape (N_edges,)
    sim_cos: np.ndarray         # float32, shape (N_edges,)
    sim_trans: np.ndarray       # float32, shape (N_edges,)

    def lookup_batch(self, query_items: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (positions, valid_mask) in `self.item_ids` for each item in `query_items`."""
        n = len(self.item_ids)
        if n == 0 or len(query_items) == 0:
            empty = np.zeros(len(query_items), dtype=np.int64)
            return empty, np.zeros(len(query_items), dtype=bool)
        pos = np.searchsorted(self.item_ids, query_items)
        pos_clipped = np.minimum(pos, n - 1)
        valid = (pos < n) & (self.item_ids[pos_clipped] == query_items)
        return pos_clipped, valid

    def extract_rows(
        self,
        query_items: np.ndarray,
        max_per_item: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized slice extraction for `query_items`.

        Returns aligned 1D arrays `(query_pos, nbr_ids, sim_cos, sim_trans, rank_0based)`
        where `query_pos` indexes into `query_items`.
        """
        pos_clipped, valid = self.lookup_batch(query_items)
        if not valid.any():
            return (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.int16),
            )

        valid_q_idx = np.flatnonzero(valid).astype(np.int32)
        item_pos = pos_clipped[valid_q_idx]
        starts = self.indptr[item_pos]
        ends = self.indptr[item_pos + 1]
        lengths = ends - starts
        if max_per_item is not None:
            lengths = np.minimum(lengths, max_per_item)

        keep = lengths > 0
        if not keep.any():
            return (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.int16),
            )

        valid_q_idx = valid_q_idx[keep]
        starts = starts[keep]
        lengths = lengths[keep]
        total_edges = int(lengths.sum())

        # Vectorized segmented arange: compute flat CSR indices without a Python loop over all queries
        # if max_per_item is small, or use fast concatenated slice indices.
        q_out = np.repeat(valid_q_idx, lengths)
        # Intra-segment offsets 0..len-1 via cumsum reset trick
        cum_len = np.cumsum(lengths)
        group_starts_in_out = cum_len - lengths
        offsets_in_group = np.arange(total_edges, dtype=np.int64) - np.repeat(group_starts_in_out, lengths)
        flat_csr_idx = np.repeat(starts, lengths) + offsets_in_group

        return (
            q_out,
            self.nbr_ids[flat_csr_idx],
            self.sim_cos[flat_csr_idx],
            self.sim_trans[flat_csr_idx],
            offsets_in_group.astype(np.int16),
        )


@dataclass
class OfflineArtifacts:
    """All artifacts strictly precomputed from `history < cutoff_us` and `catalog`."""

    cutoff_us: int
    catalog_df: pl.DataFrame
    item_stats_df: pl.DataFrame
    loc_top_df: pl.DataFrame
    loc_hot_df: pl.DataFrame
    mr_top_df: pl.DataFrame
    i2i_index: I2ICSRIndex


def build_item_stats_and_pools(
    catalog_df: pl.DataFrame,
    history_lf: pl.LazyFrame,
    cutoff_us: int,
    geo_top_k: int = 100,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Compute leak-free multi-window item engagement stats and top geo-category fallback pools."""
    t0 = time.perf_counter()
    t_6h = cutoff_us - 6 * US_PER_HOUR
    t_24h = cutoff_us - US_PER_DAY
    t_72h = cutoff_us - 3 * US_PER_DAY
    t_7d = cutoff_us - 7 * US_PER_DAY
    tau_us = 3.0 * US_PER_DAY

    cat_keys = catalog_df.lazy().select(
        [
            pl.col("item_id").cast(pl.Int32),
            pl.col("microcat_id").cast(pl.Int32),
            pl.col("location_id").cast(pl.Int32),
            pl.col("region_id").cast(pl.Int32),
        ]
    )

    # Compute decayed score + multi-window engagement strictly before cutoff_us.
    # Project only needed history columns so catalog's current microcat/location/region take precedence.
    item_agg = (
        history_lf.filter(pl.col("event_time_offset_us") < cutoff_us)
        .select(
            [
                pl.col("user_id").cast(pl.Int32),
                pl.col("item_id").cast(pl.Int32),
                pl.col("event_type"),
                pl.col("event_time_offset_us"),
            ]
        )
        .join(cat_keys, on="item_id", how="inner")
        .with_columns(
            [
                (
                    pl.when(pl.col("event_type") == "view")
                    .then(1.0)
                    .when(pl.col("event_type") == "favorite")
                    .then(3.0)
                    .otherwise(6.0)
                    * ((pl.col("event_time_offset_us") - cutoff_us).cast(pl.Float64) / tau_us).exp()
                ).alias("decayed_w"),
                (pl.col("event_time_offset_us") >= t_6h).alias("is_6h"),
                (pl.col("event_time_offset_us") >= t_24h).alias("is_24h"),
                (pl.col("event_time_offset_us") >= t_72h).alias("is_72h"),
                (pl.col("event_time_offset_us") >= t_7d).alias("is_7d"),
            ]
        )
        .group_by("item_id")
        .agg(
            [
                pl.col("microcat_id").first().alias("microcat_id"),
                pl.col("location_id").first().alias("location_id"),
                pl.col("region_id").first().alias("region_id"),
                (pl.col("event_type") == "view").sum().cast(pl.Int32).alias("item_views_28d"),
                (pl.col("event_type") == "favorite").sum().cast(pl.Int32).alias("item_favs_28d"),
                (pl.col("event_type") == "first_text_message").sum().cast(pl.Int32).alias("item_msgs_28d"),
                pl.col("user_id").n_unique().cast(pl.Int32).alias("item_users_28d"),
                ((pl.col("event_type") == "view") & pl.col("is_6h")).sum().cast(pl.Int32).alias("item_views_6h"),
                ((pl.col("event_type") == "favorite") & pl.col("is_6h")).sum().cast(pl.Int32).alias("item_favs_6h"),
                ((pl.col("event_type") == "first_text_message") & pl.col("is_6h")).sum().cast(pl.Int32).alias("item_msgs_6h"),
                ((pl.col("event_type") == "view") & pl.col("is_24h")).sum().cast(pl.Int32).alias("item_views_24h"),
                ((pl.col("event_type") == "favorite") & pl.col("is_24h")).sum().cast(pl.Int32).alias("item_favs_24h"),
                ((pl.col("event_type") == "first_text_message") & pl.col("is_24h")).sum().cast(pl.Int32).alias("item_msgs_24h"),
                pl.col("user_id").filter(pl.col("is_24h")).n_unique().cast(pl.Int32).alias("item_users_24h"),
                ((pl.col("event_type") == "view") & pl.col("is_72h")).sum().cast(pl.Int32).alias("item_views_72h"),
                ((pl.col("event_type") == "first_text_message") & pl.col("is_72h")).sum().cast(pl.Int32).alias("item_msgs_72h"),
                ((pl.col("event_type") == "view") & pl.col("is_7d")).sum().cast(pl.Int32).alias("item_views_7d"),
                ((pl.col("event_type") == "favorite") & pl.col("is_7d")).sum().cast(pl.Int32).alias("item_favs_7d"),
                ((pl.col("event_type") == "first_text_message") & pl.col("is_7d")).sum().cast(pl.Int32).alias("item_msgs_7d"),
                pl.col("decayed_w").sum().cast(pl.Float32).alias("item_decayed_score"),
                ((cutoff_us - pl.col("event_time_offset_us").max()).cast(pl.Float32) / US_PER_HOUR).alias("item_last_age_h"),
                ((cutoff_us - pl.col("event_time_offset_us").min()).cast(pl.Float32) / US_PER_HOUR).alias("item_first_age_h"),
            ]
        )
        .with_columns(
            [
                ((pl.col("item_msgs_28d") + 0.5) / (pl.col("item_views_28d") + 20.0)).cast(pl.Float32).alias("item_msg_rate_28d"),
                ((pl.col("item_favs_28d") + 1.0) / (pl.col("item_views_28d") + 20.0)).cast(pl.Float32).alias("item_fav_rate_28d"),
                ((pl.col("item_msgs_7d") + 0.3) / (pl.col("item_views_7d") + 10.0)).cast(pl.Float32).alias("item_msg_rate_7d"),
                (
                    (pl.col("item_views_24h") + 1.0) / ((pl.col("item_views_7d").cast(pl.Float32) / 7.0) + 1.0)
                ).cast(pl.Float32).alias("item_trend_24h_vs_7d"),
                (
                    (pl.col("item_views_6h") + 0.5) / ((pl.col("item_views_24h").cast(pl.Float32) / 4.0) + 0.5)
                ).cast(pl.Float32).alias("item_trend_6h_vs_24h"),
            ]
        )
        .collect()
    )

    # Geo-category popularity score blends recent decayed engagement with message conversion quality.
    scored_items = item_agg.with_columns(
        [
            (
                pl.col("item_decayed_score")
                * (1.0 + 3.0 * pl.col("item_msg_rate_7d"))
                + 2.0 * pl.col("item_msgs_24h").cast(pl.Float32)
            ).alias("pop_score"),
            (
                (pl.col("item_views_24h").cast(pl.Float32) + 3.0 * pl.col("item_favs_24h").cast(pl.Float32) + 6.0 * pl.col("item_msgs_24h").cast(pl.Float32))
                * (1.0 + 0.5 * pl.col("item_views_6h").cast(pl.Float32).log1p())
            ).alias("hot_24h_score"),
            pl.col("region_id").fill_null(NULL_REGION_SENTINEL).cast(pl.Int64).alias("region_key"),
        ]
    )

    loc_top_df = (
        scored_items.sort(["microcat_id", "location_id", "pop_score", "item_id"], descending=[False, False, True, False])
        .group_by(["microcat_id", "location_id"], maintain_order=True)
        .head(geo_top_k)
        .select(["microcat_id", "location_id", "item_id", "pop_score"])
    )

    loc_hot_df = (
        scored_items.filter(pl.col("item_views_24h") > 0)
        .sort(["microcat_id", "location_id", "hot_24h_score", "item_id"], descending=[False, False, True, False])
        .group_by(["microcat_id", "location_id"], maintain_order=True)
        .head(30)
        .select(["microcat_id", "location_id", "item_id", "hot_24h_score"])
    )

    mr_top_df = (
        scored_items.sort(["microcat_id", "region_key", "pop_score", "item_id"], descending=[False, False, True, False])
        .group_by(["microcat_id", "region_key"], maintain_order=True)
        .head(geo_top_k)
        .select(["microcat_id", "region_key", "item_id", "pop_score"])
    )

    # Drop duplicate metadata columns from item_stats_df so joins don't collide later
    item_stats_df = item_agg.drop(["microcat_id", "location_id", "region_id"])
    logger.info(
        "Built item_stats (%d active seen items) + geo pools in %.2fs",
        item_stats_df.height,
        time.perf_counter() - t0,
    )
    return item_stats_df, loc_top_df, loc_hot_df, mr_top_df


def _extract_top_k_from_chunk(
    s_cos: sp.csr_matrix,
    s_trans: sp.csr_matrix,
    row_to_item: np.ndarray,
    col_to_item: np.ndarray,
    row_to_loc: np.ndarray,
    col_to_loc: np.ndarray,
    top_k: int,
    trans_blend: float = 0.6,
    same_loc_bonus: float = 0.25,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Extract top-K neighbors per anchor row from sparse similarity chunk."""
    if not s_trans.has_sorted_indices:
        s_trans.sort_indices()

    cos_indptr = s_cos.indptr
    cos_indices = s_cos.indices
    cos_data = s_cos.data

    tr_indptr = s_trans.indptr
    tr_indices = s_trans.indices
    tr_data = s_trans.data

    out_nbrs: list[np.ndarray] = []
    out_cos: list[np.ndarray] = []
    out_trans: list[np.ndarray] = []

    for r in range(s_cos.shape[0]):
        anchor_id = row_to_item[r]
        anchor_loc = row_to_loc[r]
        c_start, c_end = cos_indptr[r], cos_indptr[r + 1]
        if c_start == c_end:
            out_nbrs.append(np.empty(0, dtype=np.int32))
            out_cos.append(np.empty(0, dtype=np.float32))
            out_trans.append(np.empty(0, dtype=np.float32))
            continue

        cols = cos_indices[c_start:c_end]
        cos_vals = cos_data[c_start:c_end]
        nbr_ids = col_to_item[cols]

        # Exclude self-edge
        mask = nbr_ids != anchor_id
        if not mask.all():
            cols = cols[mask]
            cos_vals = cos_vals[mask]
            nbr_ids = nbr_ids[mask]

        if len(nbr_ids) == 0:
            out_nbrs.append(np.empty(0, dtype=np.int32))
            out_cos.append(np.empty(0, dtype=np.float32))
            out_trans.append(np.empty(0, dtype=np.float32))
            continue

        t_start, t_end = tr_indptr[r], tr_indptr[r + 1]
        if t_start < t_end:
            t_cols = tr_indices[t_start:t_end]
            t_vals = tr_data[t_start:t_end]
            pos = np.searchsorted(t_cols, cols)
            pos_clipped = np.minimum(pos, len(t_cols) - 1)
            matched = (pos < len(t_cols)) & (t_cols[pos_clipped] == cols)
            trans_vals = np.where(matched, t_vals[pos_clipped], 0.0).astype(np.float32)
        else:
            trans_vals = np.zeros(len(nbr_ids), dtype=np.float32)

        same_loc = (col_to_loc[cols] == anchor_loc).astype(np.float32)
        # Prioritize same-location edges so cross-city popular items don't crowd out local substitutes
        blend_score = cos_vals + trans_blend * trans_vals + same_loc_bonus * same_loc * (cos_vals + 0.05)

        if len(blend_score) > top_k:
            idx = np.argpartition(blend_score, -top_k)[-top_k:]
            blend_sub = blend_score[idx]
            order = idx[np.argsort(-blend_sub, kind="stable")]
        else:
            order = np.argsort(-blend_score, kind="stable")

        out_nbrs.append(nbr_ids[order].astype(np.int32))
        out_cos.append(cos_vals[order].astype(np.float32))
        out_trans.append(trans_vals[order].astype(np.float32))

    return out_nbrs, out_cos, out_trans


def build_i2i_index(
    catalog_df: pl.DataFrame,
    history_lf: pl.LazyFrame,
    cutoff_us: int,
    config: PipelineConfig,
) -> I2ICSRIndex:
    """Build sparse multi-signal i2i index partitioned by microcategory & region via `(user, region)` columns.

    Two complementary similarity signals are computed in one pass per microcategory:
    1. `sim_cos`: IUF-weighted, time-decayed symmetric co-visitation cosine (with degree shrinkage).
    2. `sim_trans`: Directed transition affinity to high-intent actions (favorites and messages).
    """
    t0 = time.perf_counter()
    tau_us = (config.i2i_recency_halflife_days / math.log(2.0)) * US_PER_DAY

    cat_keys = catalog_df.lazy().select(
        [
            pl.col("item_id").cast(pl.Int32),
            pl.col("microcat_id").cast(pl.Int32),
            pl.col("location_id").cast(pl.Int32),
            pl.col("region_id").fill_null(NULL_REGION_SENTINEL).cast(pl.Int64).alias("region_key"),
        ]
    )

    # Collapse (user_id, item_id) into a single engagement record strictly before cutoff_us.
    # This avoids counting repeated clicks on the same item by the same user as extra users.
    iuf_pow = float(config.i2i_iuf_power)
    ui_df = (
        history_lf.filter(pl.col("event_time_offset_us") < cutoff_us)
        .select(
            [
                pl.col("user_id").cast(pl.Int32),
                pl.col("item_id").cast(pl.Int32),
                pl.col("event_type"),
                pl.col("event_time_offset_us"),
            ]
        )
        .join(cat_keys, on="item_id", how="inner")
        .group_by(["microcat_id", "region_key", "location_id", "user_id", "item_id"])
        .agg(
            [
                pl.col("event_time_offset_us").max().alias("last_t"),
                (pl.col("event_type") == "favorite").any().alias("has_fav"),
                (pl.col("event_type") == "first_text_message").any().alias("has_msg"),
            ]
        )
        .with_columns(
            [
                (
                    pl.when(pl.col("has_msg"))
                    .then(4.0)
                    .when(pl.col("has_fav"))
                    .then(2.5)
                    .otherwise(1.0)
                    * ((pl.col("last_t") - cutoff_us).cast(pl.Float64) / tau_us).exp()
                )
                .cast(pl.Float32)
                .alias("w_all"),
                (
                    pl.when(pl.col("has_msg"))
                    .then(2.5)
                    .when(pl.col("has_fav"))
                    .then(1.0)
                    .otherwise(0.0)
                    * ((pl.col("last_t") - cutoff_us).cast(pl.Float64) / tau_us).exp()
                )
                .cast(pl.Float32)
                .alias("w_intent"),
            ]
        )
        # Count distinct items interacted by user inside (microcat, region) to apply IUF & drop scrapers
        .with_columns(pl.len().over(["microcat_id", "region_key", "user_id"]).alias("u_mr_deg"))
        .filter(pl.col("u_mr_deg") >= 2)
        .filter(pl.col("u_mr_deg") <= config.i2i_max_user_items_in_mr)
        .with_columns(
            [
                (pl.col("w_all") / (1.0 + pl.col("u_mr_deg").cast(pl.Float32)).pow(iuf_pow)).alias("w_all_iuf"),
                (pl.col("w_intent") / (1.0 + pl.col("u_mr_deg").cast(pl.Float32)).pow(iuf_pow)).alias("w_int_iuf"),
                # Keep only items with >=2 users in co-visitation graph (single-user items cannot bridge to others)
                pl.len().over("item_id").alias("item_user_deg"),
            ]
        )
        .filter(pl.col("item_user_deg") >= 2)
        .select(["microcat_id", "region_key", "location_id", "user_id", "item_id", "w_all_iuf", "w_int_iuf"])
        .sort(["microcat_id", "region_key", "user_id", "item_id"])
        .collect()
    )

    logger.info("Collapsed UI pairs for i2i graph: %d edges in %.2fs", ui_df.height, time.perf_counter() - t0)

    # Process each microcategory independently using compact local indices.
    partitions = ui_df.partition_by("microcat_id", maintain_order=True)
    del ui_df

    all_item_ids: list[np.ndarray] = []
    all_nbrs: list[np.ndarray] = []
    all_cos: list[np.ndarray] = []
    all_trans: list[np.ndarray] = []

    chunk_size = 6000
    for part in partitions:
        if part.height == 0:
            continue

        # Map (region_key, user_id) -> unique column/row id so cross-region edges are impossible.
        part_idx = part.with_columns(
            [
                pl.struct(["region_key", "user_id"]).rank("dense").sub(1).cast(pl.Int32).alias("u_idx"),
                pl.col("item_id").rank("dense").sub(1).cast(pl.Int32).alias("i_idx"),
            ]
        )

        item_map_df = (
            part_idx.select(["i_idx", "item_id", "location_id"])
            .unique(subset=["i_idx"])
            .sort("i_idx")
        )
        local_item_ids = item_map_df["item_id"].to_numpy().astype(np.int32)
        local_item_locs = item_map_df["location_id"].to_numpy().astype(np.int32)
        n_items = len(local_item_ids)
        if n_items < 2:
            continue

        u_idx = part_idx["u_idx"].to_numpy()
        i_idx = part_idx["i_idx"].to_numpy()
        n_users = int(u_idx.max()) + 1

        w_all = part_idx["w_all_iuf"].to_numpy().astype(np.float32)
        w_int = part_idx["w_int_iuf"].to_numpy().astype(np.float32)

        # Build sparse user x item matrices
        mat_all = sp.csr_matrix((w_all, (u_idx, i_idx)), shape=(n_users, n_items), dtype=np.float32)
        mat_all_csc = mat_all.tocsc()

        # L2-normalize columns with shrinkage so low-degree items don't get spurious cos=1.0
        col_sq_all = np.asarray(mat_all_csc.power(2).sum(axis=0)).ravel().astype(np.float32)
        inv_norm_all = 1.0 / np.sqrt(col_sq_all + float(config.i2i_cosine_shrinkage))
        mat_all_norm = mat_all_csc @ sp.diags(inv_norm_all, format="csc")

        # Intent matrix for directed View -> Fav/Msg transition
        nz_int = w_int > 0
        if nz_int.any():
            mat_int = sp.csr_matrix(
                (w_int[nz_int], (u_idx[nz_int], i_idx[nz_int])),
                shape=(n_users, n_items),
                dtype=np.float32,
            ).tocsc()
            col_sq_int = np.asarray(mat_int.power(2).sum(axis=0)).ravel().astype(np.float32)
            inv_norm_int = np.where(
                col_sq_int > 0,
                1.0 / np.sqrt(col_sq_int + float(config.i2i_trans_shrinkage)),
                0.0,
            ).astype(np.float32)
            mat_int_norm = mat_int @ sp.diags(inv_norm_int, format="csc")
        else:
            mat_int_norm = None

        mat_all_norm_t = mat_all_norm.T.tocsr()

        part_nbrs: list[np.ndarray] = []
        part_cos: list[np.ndarray] = []
        part_trans: list[np.ndarray] = []

        for start in range(0, n_items, chunk_size):
            end = min(start + chunk_size, n_items)
            left_t = mat_all_norm_t[start:end]
            s_cos = (left_t @ mat_all_norm).tocsr()
            if mat_int_norm is not None:
                s_trans = (left_t @ mat_int_norm).tocsr()
            else:
                s_trans = sp.csr_matrix(s_cos.shape, dtype=np.float32)

            c_nbrs, c_cos, c_trans = _extract_top_k_from_chunk(
                s_cos=s_cos,
                s_trans=s_trans,
                row_to_item=local_item_ids[start:end],
                col_to_item=local_item_ids,
                row_to_loc=local_item_locs[start:end],
                col_to_loc=local_item_locs,
                top_k=config.i2i_top_k,
                same_loc_bonus=config.i2i_same_loc_bonus,
            )
            part_nbrs.extend(c_nbrs)
            part_cos.extend(c_cos)
            part_trans.extend(c_trans)

        all_item_ids.append(local_item_ids)
        all_nbrs.extend(part_nbrs)
        all_cos.extend(part_cos)
        all_trans.extend(part_trans)

    if not all_item_ids:
        return I2ICSRIndex(
            item_ids=np.empty(0, dtype=np.int32),
            indptr=np.zeros(1, dtype=np.int64),
            nbr_ids=np.empty(0, dtype=np.int32),
            sim_cos=np.empty(0, dtype=np.float32),
            sim_trans=np.empty(0, dtype=np.float32),
        )

    concat_items = np.concatenate(all_item_ids)
    sort_order = np.argsort(concat_items)
    sorted_items = concat_items[sort_order]

    # Reorder lists according to sorted_items for O(log N) searchsorted lookup
    lengths = np.array([len(all_nbrs[i]) for i in sort_order], dtype=np.int64)
    indptr = np.zeros(len(sorted_items) + 1, dtype=np.int64)
    np.cumsum(lengths, out=indptr[1:])

    nbr_arr = np.concatenate([all_nbrs[i] for i in sort_order]) if indptr[-1] > 0 else np.empty(0, dtype=np.int32)
    cos_arr = np.concatenate([all_cos[i] for i in sort_order]) if indptr[-1] > 0 else np.empty(0, dtype=np.float32)
    trans_arr = np.concatenate([all_trans[i] for i in sort_order]) if indptr[-1] > 0 else np.empty(0, dtype=np.float32)

    logger.info(
        "Built sparse i2i CSR index: %d items, %d edges in %.2fs",
        len(sorted_items),
        len(nbr_arr),
        time.perf_counter() - t0,
    )
    return I2ICSRIndex(
        item_ids=sorted_items,
        indptr=indptr,
        nbr_ids=nbr_arr,
        sim_cos=cos_arr,
        sim_trans=trans_arr,
    )


def build_offline_artifacts(
    catalog_df: pl.DataFrame,
    history_lf: pl.LazyFrame,
    cutoff_us: int,
    config: PipelineConfig,
) -> OfflineArtifacts:
    """Build all leak-free offline artifacts strictly from history < cutoff_us."""
    item_stats_df, loc_top_df, loc_hot_df, mr_top_df = build_item_stats_and_pools(
        catalog_df=catalog_df,
        history_lf=history_lf,
        cutoff_us=cutoff_us,
        geo_top_k=config.geo_pop_top_k,
    )
    i2i_index = build_i2i_index(
        catalog_df=catalog_df,
        history_lf=history_lf,
        cutoff_us=cutoff_us,
        config=config,
    )
    return OfflineArtifacts(
        cutoff_us=cutoff_us,
        catalog_df=catalog_df,
        item_stats_df=item_stats_df,
        loc_top_df=loc_top_df,
        loc_hot_df=loc_hot_df,
        mr_top_df=mr_top_df,
        i2i_index=i2i_index,
    )


def save_offline_artifacts(artifacts: OfflineArtifacts, directory: Path) -> None:
    """Persist precomputed offline index & stats for fast, reproducible inference."""
    directory.mkdir(parents=True, exist_ok=True)
    artifacts.item_stats_df.write_parquet(directory / "item_stats.parquet")
    artifacts.loc_top_df.write_parquet(directory / "loc_top.parquet")
    artifacts.loc_hot_df.write_parquet(directory / "loc_hot.parquet")
    artifacts.mr_top_df.write_parquet(directory / "mr_top.parquet")
    np.save(directory / "i2i_item_ids.npy", artifacts.i2i_index.item_ids)
    np.save(directory / "i2i_indptr.npy", artifacts.i2i_index.indptr)
    np.save(directory / "i2i_nbr_ids.npy", artifacts.i2i_index.nbr_ids)
    np.save(directory / "i2i_sim_cos.npy", artifacts.i2i_index.sim_cos)
    np.save(directory / "i2i_sim_trans.npy", artifacts.i2i_index.sim_trans)
    (directory / "meta.json").write_text(json.dumps({"cutoff_us": artifacts.cutoff_us}))


def load_offline_artifacts(directory: Path, catalog_df: pl.DataFrame) -> OfflineArtifacts:
    """Load precomputed offline index & stats from disk."""
    meta = json.loads((directory / "meta.json").read_text())
    i2i_index = I2ICSRIndex(
        item_ids=np.load(directory / "i2i_item_ids.npy"),
        indptr=np.load(directory / "i2i_indptr.npy"),
        nbr_ids=np.load(directory / "i2i_nbr_ids.npy"),
        sim_cos=np.load(directory / "i2i_sim_cos.npy"),
        sim_trans=np.load(directory / "i2i_sim_trans.npy"),
    )
    return OfflineArtifacts(
        cutoff_us=int(meta["cutoff_us"]),
        catalog_df=catalog_df,
        item_stats_df=pl.read_parquet(directory / "item_stats.parquet"),
        loc_top_df=pl.read_parquet(directory / "loc_top.parquet"),
        loc_hot_df=pl.read_parquet(directory / "loc_hot.parquet"),
        mr_top_df=pl.read_parquet(directory / "mr_top.parquet"),
        i2i_index=i2i_index,
    )
