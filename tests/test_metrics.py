"""Unit tests for NDCG@k, Recall@k, and submission constraint validation."""

import math

import polars as pl
import pytest

from avito_i2i.metrics import ndcg_and_recall_at_k, validate_submission_rules


def test_ndcg_and_recall_exact_formula() -> None:
    preds = [
        [10, 20, 30, 40],  # hits at pos 1 (10) and pos 3 (30), |R_q| = 3
        [99, 88],          # no hits, shorter than k=4
        [],                # empty prediction
    ]
    gts = [
        {10, 30, 50},
        {1},
        {2, 3},
    ]
    res = ndcg_and_recall_at_k(preds, gts, k=4)

    dcg_0 = 1.0 / math.log2(2) + 1.0 / math.log2(4)
    idcg_0 = 1.0 / math.log2(2) + 1.0 / math.log2(3) + 1.0 / math.log2(4)
    expected_ndcg = (dcg_0 / idcg_0 + 0.0 + 0.0) / 3.0
    expected_recall = (2.0 / 3.0 + 0.0 + 0.0) / 3.0

    assert res["n_queries"] == 3
    assert res["ndcg@4"] == pytest.approx(expected_ndcg, rel=1e-9)
    assert res["recall@4"] == pytest.approx(expected_recall, rel=1e-9)


def test_ndcg_deduplicates_repeated_predictions() -> None:
    res = ndcg_and_recall_at_k([[10, 10, 20]], [{10, 20}], k=3)
    # pos 0 (10) counts once, duplicate pos 1 (10) contributes 0, pos 2 (20) counts at rank 3
    dcg = 1.0 / math.log2(2) + 1.0 / math.log2(4)
    idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert res["ndcg@3"] == pytest.approx(dcg / idcg, rel=1e-9)
    assert res["recall@3"] == pytest.approx(1.0, rel=1e-9)


def test_validate_submission_rules_accepts_valid_and_null_region() -> None:
    catalog = pl.DataFrame(
        {
            "item_id": [1, 2, 3, 4],
            "microcat_id": [10, 10, 10, 20],
            "location_id": [100, 101, 100, 100],
            "region_id": pl.Series([None, None, 500, None], dtype=pl.Int32),
        }
    )
    requests = pl.DataFrame(
        {
            "request_id": ["r_1_1"],
            "user_id": [7],
            "anchor_item_id": [1],
            "anchor_view_offset_us": [-100],
        }
    )
    prior_msgs = pl.DataFrame({"user_id": [7], "item_id": [99]})
    sub = pl.DataFrame({"request_id": ["r_1_1"], "item_ids": ["2"]})

    stats = validate_submission_rules(sub, requests, catalog, prior_msgs)
    assert stats["n_requests"] == 1
    assert stats["n_recommended_items"] == 1


def test_validate_submission_rules_rejects_messaged_and_self_and_inactive() -> None:
    catalog = pl.DataFrame(
        {
            "item_id": [1, 2, 3],
            "microcat_id": [10, 10, 10],
            "location_id": [100, 100, 100],
            "region_id": [5, 5, 5],
        }
    )
    requests = pl.DataFrame(
        {
            "request_id": ["r_1_1"],
            "user_id": [7],
            "anchor_item_id": [1],
            "anchor_view_offset_us": [-100],
        }
    )
    prior_msgs = pl.DataFrame({"user_id": [7], "item_id": [2]})

    with pytest.raises(ValueError, match="anchor_item_id"):
        validate_submission_rules(
            pl.DataFrame({"request_id": ["r_1_1"], "item_ids": ["1"]}),
            requests,
            catalog,
            prior_msgs,
        )

    with pytest.raises(ValueError, match="already messaged"):
        validate_submission_rules(
            pl.DataFrame({"request_id": ["r_1_1"], "item_ids": ["2"]}),
            requests,
            catalog,
            prior_msgs,
        )

    with pytest.raises(ValueError, match="inactive"):
        validate_submission_rules(
            pl.DataFrame({"request_id": ["r_1_1"], "item_ids": ["999"]}),
            requests,
            catalog,
            prior_msgs,
        )
