"""Unit tests for sparse i2i index building and Stage 1 candidate generation."""

import polars as pl

from avito_i2i.candidates import generate_candidates_batch
from avito_i2i.config import NULL_REGION_SENTINEL, US_PER_HOUR, PipelineConfig
from avito_i2i.index import build_offline_artifacts


def test_i2i_index_and_candidate_generation_respects_all_constraints() -> None:
    # Items: 1, 2, 3, 4 in microcat 10, region 50 (items 1,2,3 in loc 100; item 4 in loc 101)
    # Item 5 in microcat 10, region 60 (must NEVER appear for region 50)
    # Item 6 in microcat 20, region 50 (must NEVER appear for microcat 10)
    catalog = pl.DataFrame(
        {
            "item_id": [1, 2, 3, 4, 5, 6],
            "microcat_id": [10, 10, 10, 10, 10, 20],
            "location_id": [100, 100, 100, 101, 200, 100],
            "region_id": [50, 50, 50, 50, 60, 50],
        }
    )

    # Other users co-view (1, 2), (1, 3), and convert on 3; target user u=99 viewed 1 and messaged 2
    history = pl.DataFrame(
        {
            "user_id": [10, 10, 11, 11, 11, 12, 12, 99, 99, 99],
            "item_id": [1, 3, 1, 3, 4, 1, 2, 1, 2, 4],
            "event_type": [
                "view",
                "first_text_message",
                "view",
                "favorite",
                "view",
                "view",
                "view",
                "view",
                "first_text_message",  # u=99 messaged item 2 -> MUST BE EXCLUDED!
                "view",                # u=99 viewed item 4 -> CAN BE RECOMMENDED!
            ],
            "event_time_offset_us": [
                -5 * US_PER_HOUR,
                -4 * US_PER_HOUR,
                -6 * US_PER_HOUR,
                -5 * US_PER_HOUR,
                -4 * US_PER_HOUR,
                -7 * US_PER_HOUR,
                -6 * US_PER_HOUR,
                -1 * US_PER_HOUR,
                -3 * US_PER_HOUR,
                -2 * US_PER_HOUR,
            ],
            "microcat_id": [10] * 10,
            "location_id": [100, 100, 100, 100, 101, 100, 100, 100, 100, 101],
            "region_id": [50] * 10,
        }
    ).lazy()

    cfg = PipelineConfig(max_candidates=20, i2i_top_k=20)
    artifacts = build_offline_artifacts(catalog, history, cutoff_us=0, config=cfg)

    requests = pl.DataFrame(
        {
            "request_id": ["r_99_1"],
            "user_id": [99],
            "anchor_item_id": [1],
            "anchor_view_offset_us": [-1 * US_PER_HOUR],
            "anchor_microcat": [10],
            "anchor_location": [100],
            "anchor_region": [50],
        }
    )

    cat_fallback = catalog.select(
        [
            "microcat_id",
            pl.col("region_id").fill_null(NULL_REGION_SENTINEL).cast(pl.Int64).alias("region_key"),
            "location_id",
            "item_id",
        ]
    )
    batch = generate_candidates_batch(requests, artifacts, history, cfg, catalog_fallback_pool=cat_fallback)
    cand_ids = set(batch.candidates_df["item_id"].to_list())

    # Only items 3 and 4 are eligible (1 is anchor, 2 is messaged, 5 wrong region, 6 wrong microcat)
    assert cand_ids == {3, 4}
    # Item 3 must appear via anchor_i2i (users 10 and 11 co-interacted with 1 and 3)
    row3 = batch.candidates_df.filter(pl.col("item_id") == 3)
    assert row3["src_anchor_i2i"].item() == 1
    assert row3["anchor_cos"].item() > 0.0
    assert row3["anchor_trans"].item() > 0.0


def test_edited_listing_location_in_history_does_not_duplicate_candidates() -> None:
    """When a seller edits an item's location_id in history, catalog's snapshot must win cleanly."""
    catalog = pl.DataFrame(
        {
            "item_id": [1, 2],
            "microcat_id": [10, 10],
            "location_id": [101, 102],
            "region_id": [50, 50],
        }
    )
    history = pl.DataFrame(
        {
            "user_id": [7, 7, 7],
            "item_id": [1, 2, 2],
            "event_type": ["view", "view", "view"],
            "event_time_offset_us": [-3 * US_PER_HOUR, -2 * US_PER_HOUR, -1 * US_PER_HOUR],
            "microcat_id": [10, 10, 10],
            "location_id": [101, 999, 102],  # seller edited item 2's location from 999 -> 102
            "region_id": [50, 50, 50],
        }
    ).lazy()
    cfg = PipelineConfig(max_candidates=20, i2i_top_k=20)
    artifacts = build_offline_artifacts(catalog, history, cutoff_us=0, config=cfg)
    requests = pl.DataFrame(
        {
            "request_id": ["r_7_1"],
            "user_id": [7],
            "anchor_item_id": [1],
            "anchor_view_offset_us": [-3 * US_PER_HOUR],
            "anchor_microcat": [10],
            "anchor_location": [101],
            "anchor_region": [50],
        }
    )
    batch = generate_candidates_batch(requests, artifacts, history, cfg)
    assert batch.user_items_df.filter(pl.col("item_id") == 2).height == 1
    assert batch.candidates_df.filter(pl.col("item_id") == 2).height == 1
