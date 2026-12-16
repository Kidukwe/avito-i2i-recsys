"""Rank candidates from both the standard and expanded retrieval pools."""

from dataclasses import replace

import numpy as np
import polars as pl
from catboost import CatBoostClassifier

from avito_i2i.config import PipelineConfig
from avito_i2i.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS
from avito_i2i.ranker import RankerEnsemble, _group_zscore

STANDARD_POOL_WEIGHTS = {"wide-hybrid-35": 0.35, "wide-hybrid-65": 0.65}


def expanded_retrieval_config(config: PipelineConfig) -> PipelineConfig:
    return replace(
        config,
        max_candidates=190,
        user_anchor_context_items=18,
        user_context_i2i_per_item=50,
        two_hop_seed_items=15,
        two_hop_per_seed=40,
    )


def score_pool(ensemble: RankerEnsemble, features: pl.DataFrame) -> np.ndarray:
    if not features.height:
        return np.empty(0, dtype=np.float32)

    frame = features.select(FEATURE_COLUMNS).to_pandas()
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype(np.int32)

    groups = features["req_pos"].to_numpy()
    scores = []
    for model in ensemble.models:
        if isinstance(model, CatBoostClassifier):
            raw = model.predict(frame, prediction_type="RawFormulaVal", thread_count=8)
        else:
            raw = model.predict(frame, thread_count=8)
        scores.append(_group_zscore(raw.astype(np.float32), groups).astype(np.float32))
    yeti, logloss = scores
    return 0.85 * yeti + 0.15 * logloss


def combine_pool_scores(
    expanded: pl.DataFrame,
    expanded_scores: np.ndarray,
    standard: pl.DataFrame,
    standard_weight: float,
) -> np.ndarray:
    """Blend scores for shared candidates and penalize candidates new to the expanded pool."""
    joined = (
        expanded.select("req_pos", "item_id")
        .with_columns(pl.Series("expanded_score", expanded_scores))
        .join(standard, on=["req_pos", "item_id"], how="left", maintain_order="left")
    )
    return joined.select(
        pl.when(pl.col("standard_score").is_null())
        .then(pl.col("expanded_score") - 0.15)
        .otherwise(
            (1 - standard_weight) * pl.col("expanded_score")
            + standard_weight * pl.col("standard_score")
        )
    ).to_series().to_numpy()
