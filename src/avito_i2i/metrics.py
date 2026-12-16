"""Evaluation metrics and submission validation matching Stepik task definitions."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import polars as pl


def _dcg_discounts(k: int) -> np.ndarray:
    """Return 1 / log2(rank + 1) discounts for 1-indexed positions 1..k."""
    ranks = np.arange(1, k + 1, dtype=np.float64)
    return 1.0 / np.log2(ranks + 1.0)


def ndcg_and_recall_at_k(
    predictions: Sequence[Sequence[int]],
    ground_truths: Sequence[set[int] | Iterable[int]],
    k: int = 10,
) -> dict[str, float]:
    """Compute mean NDCG@k and Recall@k over queries with |R_q| > 0.

    Matches the exact task specification:
    - Binary relevance rel_{q, i} in {0, 1}.
    - IDCG@k(q) = sum_{i=1}^{min(k, |R_q|)} 1 / log2(i + 1).
    - Empty positions beyond len(pred) contribute 0.
    """
    if len(predictions) != len(ground_truths):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs {len(ground_truths)} ground truths"
        )
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")

    discounts = _dcg_discounts(k)
    cum_discounts = np.cumsum(discounts)

    ndcg_sum = 0.0
    recall_sum = 0.0
    n_valid = 0

    for pred, gt_raw in zip(predictions, ground_truths):
        gt = gt_raw if isinstance(gt_raw, set) else set(gt_raw)
        n_rel = len(gt)
        if n_rel == 0:
            continue

        n_valid += 1
        idcg = float(cum_discounts[min(k, n_rel) - 1])
        dcg = 0.0
        hits = 0

        # Deduplicate safeguard: only unique items up to k contribute.
        seen: set[int] = set()
        for pos, item_id in enumerate(pred[:k]):
            if item_id in seen:
                continue
            seen.add(item_id)
            if item_id in gt:
                dcg += float(discounts[pos])
                hits += 1

        ndcg_sum += dcg / idcg
        recall_sum += hits / n_rel

    if n_valid == 0:
        return {f"ndcg@{k}": 0.0, f"recall@{k}": 0.0, "n_queries": 0}

    return {
        f"ndcg@{k}": ndcg_sum / n_valid,
        f"recall@{k}": recall_sum / n_valid,
        "n_queries": n_valid,
    }


def evaluate_predictions_frame(
    preds_df: pl.DataFrame,
    gt_df: pl.DataFrame,
    ks: tuple[int, ...] = (10, 100),
    item_col: str = "pred_items",
    gt_col: str = "gt_items",
) -> dict[str, float]:
    """Evaluate a Polars prediction table (`request_id`, `pred_items`) against `gt_df`."""
    joined = gt_df.select(["request_id", gt_col]).join(
        preds_df.select(["request_id", item_col]),
        on="request_id",
        how="left",
    )
    preds_list = [items if items is not None else [] for items in joined[item_col].to_list()]
    gt_list = joined[gt_col].to_list()

    metrics: dict[str, float] = {}
    for k in ks:
        res = ndcg_and_recall_at_k(preds_list, gt_list, k=k)
        metrics[f"ndcg@{k}"] = res[f"ndcg@{k}"]
        metrics[f"recall@{k}"] = res[f"recall@{k}"]
        metrics["n_queries"] = float(res["n_queries"])
    return metrics


def validate_submission_rules(
    submission_df: pl.DataFrame,
    requests_df: pl.DataFrame,
    catalog_df: pl.DataFrame,
    prior_messages_df: pl.DataFrame,
    max_items: int = 10,
) -> dict[str, int]:
    """Verify all hard task constraints on a formatted prediction dataframe (`request_id`, `item_ids`)."""
    if submission_df.columns != ["request_id", "item_ids"]:
        raise ValueError(f"Invalid columns: {submission_df.columns}")
    if submission_df.height != requests_df.height:
        raise ValueError(
            f"Row count mismatch: submission={submission_df.height}, requests={requests_df.height}"
        )
    if submission_df["request_id"].n_unique() != requests_df.height:
        raise ValueError("Duplicate request_id found in submission")

    # Explode space-separated predictions to validate item-level constraints vectorially.
    parsed = (
        submission_df.join(
            requests_df.select(["request_id", "user_id", "anchor_item_id"]),
            on="request_id",
            how="inner",
        )
        .with_columns(
            pl.when(pl.col("item_ids").fill_null("") == "")
            .then(pl.lit([], dtype=pl.List(pl.Utf8)))
            .otherwise(pl.col("item_ids").str.split(" "))
            .alias("tokens")
        )
    )
    max_len = parsed["tokens"].list.len().max() or 0
    if max_len > max_items:
        raise ValueError(f"Found row with {max_len} items > {max_items}")

    unique_check = parsed.select(
        has_dups=(parsed["tokens"].list.len() != parsed["tokens"].list.unique().list.len()).sum()
    ).item()
    if unique_check > 0:
        raise ValueError(f"Found {unique_check} requests with duplicate item_ids")

    exploded = (
        parsed.select(["request_id", "user_id", "anchor_item_id", "tokens"])
        .explode("tokens")
        .filter(pl.col("tokens").is_not_null() & (pl.col("tokens") != ""))
        .with_columns(pl.col("tokens").cast(pl.Int32).alias("item_id"))
    )
    if exploded.height == 0:
        return {"n_requests": submission_df.height, "n_recommended_items": 0}

    n_self = exploded.filter(pl.col("item_id") == pl.col("anchor_item_id")).height
    if n_self > 0:
        raise ValueError(f"Found {n_self} recommendations equal to anchor_item_id")

    cat_meta = catalog_df.select(["item_id", "microcat_id", "region_id"])
    check_cat = (
        exploded.join(
            cat_meta.rename({"item_id": "anchor_item_id", "microcat_id": "a_mc", "region_id": "a_reg"}),
            on="anchor_item_id",
            how="left",
        )
        .join(
            cat_meta.rename({"microcat_id": "c_mc", "region_id": "c_reg"}),
            on="item_id",
            how="left",
        )
    )
    n_inactive = check_cat.filter(pl.col("c_mc").is_null()).height
    if n_inactive > 0:
        raise ValueError(f"Found {n_inactive} inactive items not present in catalog")

    n_meta_mismatch = check_cat.filter(
        (pl.col("a_mc") != pl.col("c_mc")) | (~pl.col("a_reg").eq_missing(pl.col("c_reg")))
    ).height
    if n_meta_mismatch > 0:
        raise ValueError(f"Found {n_meta_mismatch} items with microcat/region mismatch vs anchor")

    n_already_messaged = exploded.join(
        prior_messages_df.select(["user_id", "item_id"]).unique(),
        on=["user_id", "item_id"],
        how="inner",
    ).height
    if n_already_messaged > 0:
        raise ValueError(f"Found {n_already_messaged} items already messaged by the user")

    mean_len = float(parsed["tokens"].list.len().mean() or 0.0)
    return {
        "n_requests": submission_df.height,
        "n_recommended_items": exploded.height,
        "mean_recs_per_request": round(mean_len, 4),
        "empty_requests": int((parsed["tokens"].list.len() == 0).sum()),
    }
