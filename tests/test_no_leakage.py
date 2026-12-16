"""Unit tests ensuring temporal split builder enforces strict leak-free boundaries."""

import polars as pl

from avito_i2i.config import US_PER_DAY, US_PER_HOUR
from avito_i2i.data import attach_anchor_metadata, build_temporal_split


def test_temporal_split_excludes_prior_messages_and_out_of_window_targets() -> None:
    catalog = pl.DataFrame(
        {
            "item_id": [1, 2, 3, 4, 5],
            "microcat_id": [10, 10, 10, 10, 20],
            "location_id": [100, 100, 100, 100, 100],
            "region_id": [50, 50, 50, 50, 50],
        }
    )
    cutoff = -US_PER_DAY
    history = pl.DataFrame(
        {
            "user_id": [1, 1, 1, 1, 1, 1],
            "item_id": [1, 2, 2, 3, 4, 5],
            "event_type": [
                "view",                 # anchor view in [cutoff - 6h, cutoff)
                "first_text_message",   # messaged BEFORE cutoff -> must be excluded from R_q
                "first_text_message",   # duplicate after cutoff -> still excluded
                "first_text_message",   # eligible target in [cutoff, cutoff + 24h)
                "first_text_message",   # AFTER target window -> excluded
                "first_text_message",   # wrong microcat -> excluded
            ],
            "event_time_offset_us": [
                cutoff - 2 * US_PER_HOUR,
                cutoff - 5 * US_PER_HOUR,
                cutoff + 1 * US_PER_HOUR,
                cutoff + 3 * US_PER_HOUR,
                cutoff + 25 * US_PER_HOUR,
                cutoff + 2 * US_PER_HOUR,
            ],
            "microcat_id": [10, 10, 10, 10, 10, 20],
            "location_id": [100, 100, 100, 100, 100, 100],
            "region_id": [50, 50, 50, 50, 50, 50],
        }
    ).lazy()

    split = build_temporal_split(
        catalog_df=catalog,
        history_lf=history,
        cutoff_us=cutoff,
        request_window_us=6 * US_PER_HOUR,
        target_window_us=US_PER_DAY,
    )
    assert split.requests_df.height == 1
    assert split.gt_df.height == 1
    assert split.gt_df["gt_items"].to_list()[0] == [3]


def test_attach_anchor_metadata_uses_catalog_with_history_fallback() -> None:
    catalog = pl.DataFrame(
        {
            "item_id": [1],
            "microcat_id": [10],
            "location_id": [100],
            "region_id": [50],
        }
    )
    history = pl.DataFrame(
        {
            "user_id": [9],
            "item_id": [2],
            "event_type": ["view"],
            "event_time_offset_us": [-10_000_000],
            "microcat_id": [77],
            "location_id": [88],
            "region_id": [99],
        }
    ).lazy()
    requests = pl.DataFrame(
        {
            "request_id": ["r_1", "r_2"],
            "user_id": [9, 9],
            "anchor_item_id": [1, 2],
            "anchor_view_offset_us": [-5_000_000, -4_000_000],
        }
    )

    out = attach_anchor_metadata(requests, catalog, history_lf=history, cutoff_us=0)
    assert out.filter(pl.col("request_id") == "r_1")["anchor_microcat"].item() == 10
    assert out.filter(pl.col("request_id") == "r_2")["anchor_microcat"].item() == 77
