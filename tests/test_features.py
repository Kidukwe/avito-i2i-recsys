"""End-to-end unit test for Stage 2 feature generation and CatBoostRanker pipeline."""

import polars as pl

from avito_i2i.candidates import generate_candidates_batch
from avito_i2i.config import NULL_REGION_SENTINEL, US_PER_HOUR, PipelineConfig
from avito_i2i.features import FEATURE_COLUMNS, build_ranking_features, compute_catalog_pool_sizes
from avito_i2i.index import build_offline_artifacts
from avito_i2i.ranker import (
    RankerEnsemble,
    prepare_training_frame,
    select_top_k_predictions,
    train_catboost_ranker,
)


def test_feature_pipeline_and_ranker_smoke() -> None:
    catalog = pl.DataFrame(
        {
            "item_id": [1, 2, 3, 4, 5],
            "microcat_id": [10, 10, 10, 10, 10],
            "location_id": [100, 100, 100, 101, 100],
            "region_id": [50, 50, 50, 50, 50],
        }
    )
    history = pl.DataFrame(
        {
            "user_id": [1, 1, 2, 2, 3, 3, 10, 10, 11, 11],
            "item_id": [1, 3, 1, 3, 1, 4, 1, 2, 1, 5],
            "event_type": [
                "view", "first_text_message",
                "view", "favorite",
                "view", "view",
                "view", "view",
                "view", "favorite",
            ],
            "event_time_offset_us": [-i * US_PER_HOUR for i in range(10, 0, -1)],
            "microcat_id": [10] * 10,
            "location_id": [100, 100, 100, 100, 100, 101, 100, 100, 100, 100],
            "region_id": [50] * 10,
        }
    ).lazy()

    cfg = PipelineConfig(max_candidates=20, i2i_top_k=20)
    artifacts = build_offline_artifacts(catalog, history, cutoff_us=0, config=cfg)
    mr_sizes, ml_sizes = compute_catalog_pool_sizes(catalog)

    requests = pl.DataFrame(
        {
            "request_id": ["r_10_1", "r_11_1"],
            "user_id": [10, 11],
            "anchor_item_id": [1, 1],
            "anchor_view_offset_us": [-2 * US_PER_HOUR, -1 * US_PER_HOUR],
            "anchor_microcat": [10, 10],
            "anchor_location": [100, 100],
            "anchor_region": [50, 50],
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
    feats = build_ranking_features(batch, artifacts, mr_sizes, ml_sizes)

    # Every feature must exist with zero nulls
    for col in FEATURE_COLUMNS:
        assert col in feats.columns
        assert feats[col].null_count() == 0, f"Nulls found in {col}"

    gt_df = pl.DataFrame({"request_id": ["r_10_1", "r_11_1"], "gt_items": [[3], [3]]})
    train_df = prepare_training_frame(feats, gt_df, neg_per_query_cap=10, seed=42)
    assert train_df["label"].sum() == 2

    model = train_catboost_ranker(
        train_df,
        loss_function="QuerySoftMax",
        iterations=20,
        depth=3,
        verbose=0,
    )
    ens = RankerEnsemble([model], [1.0])
    scores = ens.predict_scores(feats)
    assert len(scores) == feats.height

    preds_df, sub_df = select_top_k_predictions(feats, scores, requests, top_k=10)
    assert preds_df.height == 2
    assert sub_df.height == 2
    assert sub_df["request_id"].to_list() == ["r_10_1", "r_11_1"]
    assert all(len(s.split()) <= 10 for s in sub_df["item_ids"].to_list())
