"""Stage 2 GBDT Ranker (`CatBoostRanker`) training, calibration, and top-K inference."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from avito_i2i.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS

logger = logging.getLogger(__name__)


def _to_catboost_df(df: pl.DataFrame) -> pd.DataFrame:
    """Convert Polars feature frame to compact pandas DataFrame for CatBoost Pool."""
    pdf = df.select(list(FEATURE_COLUMNS)).to_pandas()
    for col in pdf.columns:
        if col in CATEGORICAL_FEATURES:
            pdf[col] = pdf[col].astype(np.int32)
        else:
            pdf[col] = pdf[col].astype(np.float32)
    return pdf


def prepare_training_frame(
    features_df: pl.DataFrame,
    gt_df: pl.DataFrame,
    neg_per_query_cap: int = 0,
    seed: int = 42,
) -> pl.DataFrame:
    """Attach binary labels (`first_text_message` in target window) without rank-selection bias.

    Only queries with >=1 positive inside Stage 1 candidates are retained because listwise/pairwise
    ranking objectives produce zero gradient on all-negative groups.
    When `neg_per_query_cap > 0`, negatives are sampled uniformly at random (never conditioned on rank)
    to avoid distorting `P(label=1 | retrieval_rank)`.
    """
    gt_pairs = (
        gt_df.select(["request_id", "gt_items"])
        .explode("gt_items")
        .rename({"gt_items": "item_id"})
        .with_columns(
            [
                pl.col("item_id").cast(pl.Int32),
                pl.lit(1, dtype=pl.Int8).alias("label"),
            ]
        )
    )

    labeled = (
        features_df.join(gt_pairs, on=["request_id", "item_id"], how="left")
        .with_columns(pl.col("label").fill_null(0).cast(pl.Int8))
    )

    pos_req_ids = labeled.filter(pl.col("label") == 1).select("request_id").unique()
    labeled = labeled.join(pos_req_ids, on="request_id", how="inner")

    positives = labeled.filter(pl.col("label") == 1)
    negatives = labeled.filter(pl.col("label") == 0)

    if neg_per_query_cap > 0 and negatives.height > 0:
        negatives = (
            negatives.with_columns(
                pl.struct(["request_id", "item_id"]).hash(seed=seed).alias("_neg_hash")
            )
            .sort(["request_id", "_neg_hash", "item_id"])
            .group_by("request_id", maintain_order=True)
            .head(neg_per_query_cap)
            .drop("_neg_hash")
        )

    # CatBoost requires contiguous groups sorted by group_id
    train_df = pl.concat([positives, negatives.select(positives.columns)]).sort(["request_id", "item_id"])
    return train_df


@dataclass
class RankerEnsemble:
    """One or more trained CatBoost ranker/classifier models with blending weights."""

    models: list[CatBoostRanker | CatBoostClassifier]
    weights: list[float]

    def _predict_single(self, model: CatBoostRanker | CatBoostClassifier, pool: Pool) -> np.ndarray:
        if isinstance(model, CatBoostClassifier):
            # Log-odds (logit) preserves tail resolution better than raw probabilities for blending
            p = np.clip(model.predict_proba(pool)[:, 1], 1e-6, 1.0 - 1e-6)
            return np.log(p / (1.0 - p)).astype(np.float64)
        return model.predict(pool).astype(np.float64)

    def predict_scores(self, features_df: pl.DataFrame) -> np.ndarray:
        """Predict blended per-row ranking scores (z-normalized per query when blending)."""
        if features_df.height == 0:
            return np.empty(0, dtype=np.float32)

        x_pdf = _to_catboost_df(features_df)
        group_ids = features_df["request_id"].to_numpy()
        pool = Pool(
            data=x_pdf,
            group_id=group_ids,
            cat_features=list(CATEGORICAL_FEATURES),
        )

        if len(self.models) == 1:
            return self._predict_single(self.models[0], pool).astype(np.float32)

        # When blending multiple losses (e.g. YetiRank + Logloss), normalize within each query
        # so arbitrary score scales match cleanly.
        req_codes = features_df["req_pos"].to_numpy()
        blended = np.zeros(features_df.height, dtype=np.float64)
        for model, w in zip(self.models, self.weights):
            raw = self._predict_single(model, pool)
            z = _group_zscore(raw, req_codes)
            blended += float(w) * z
        return blended.astype(np.float32)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        model_types = [
            "classifier" if isinstance(m, CatBoostClassifier) else "ranker" for m in self.models
        ]
        meta = pl.DataFrame(
            {"idx": list(range(len(self.models))), "weight": self.weights, "model_type": model_types}
        )
        meta.write_parquet(directory / "ensemble_meta.parquet")
        for idx, model in enumerate(self.models):
            model.save_model(str(directory / f"ranker_{idx}.cbm"))

    @classmethod
    def load(cls, directory: Path) -> RankerEnsemble:
        meta = pl.read_parquet(directory / "ensemble_meta.parquet")
        models: list[CatBoostRanker | CatBoostClassifier] = []
        weights: list[float] = []
        for row in meta.iter_rows(named=True):
            m_type = row.get("model_type", "ranker")
            model: CatBoostRanker | CatBoostClassifier = (
                CatBoostClassifier() if m_type == "classifier" else CatBoostRanker()
            )
            model.load_model(str(directory / f"ranker_{row['idx']}.cbm"))
            models.append(model)
            weights.append(float(row["weight"]))
        return cls(models=models, weights=weights)


def _group_zscore(scores: np.ndarray, group_codes: np.ndarray) -> np.ndarray:
    """Vectorized per-query z-score normalization."""
    df = pl.DataFrame({"g": group_codes, "s": scores})
    normed = df.with_columns(
        (
            (pl.col("s") - pl.col("s").mean().over("g"))
            / (pl.col("s").std().over("g").fill_null(1.0) + 1e-6)
        ).alias("z")
    )
    return normed["z"].to_numpy()


def train_catboost_ranker(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame | None = None,
    loss_function: str = "YetiRank",
    iterations: int = 500,
    learning_rate: float = 0.05,
    depth: int = 6,
    l2_leaf_reg: float = 6.0,
    border_count: int = 128,
    one_hot_max_size: int = 32,
    rsm: float = 0.8,
    metric_period: int = 100,
    early_stopping_rounds: int | None = None,
    seed: int = 42,
    verbose: int = 100,
) -> CatBoostRanker | CatBoostClassifier:
    """Train a CatBoostRanker (or CatBoostClassifier for Logloss) with deterministic group ordering."""
    t0 = time.perf_counter()
    train_sorted = train_df.sort(["request_id", "item_id"])
    train_pool = Pool(
        data=_to_catboost_df(train_sorted),
        label=train_sorted["label"].to_numpy().astype(np.float32),
        group_id=train_sorted["request_id"].to_numpy(),
        cat_features=list(CATEGORICAL_FEATURES),
    )

    eval_pool = None
    if val_df is not None:
        val_sorted = val_df.sort(["request_id", "item_id"])
        eval_pool = Pool(
            data=_to_catboost_df(val_sorted),
            label=val_sorted["label"].to_numpy().astype(np.float32),
            group_id=val_sorted["request_id"].to_numpy(),
            cat_features=list(CATEGORICAL_FEATURES),
        )

    is_classifier = loss_function == "Logloss"
    params: dict[str, object] = {
        "loss_function": loss_function,
        "eval_metric": "AUC" if is_classifier else "NDCG:top=10",
        "iterations": iterations,
        "learning_rate": learning_rate,
        "depth": depth,
        "l2_leaf_reg": l2_leaf_reg,
        "border_count": border_count,
        "one_hot_max_size": one_hot_max_size,
        "rsm": rsm,
        "metric_period": metric_period,
        "random_seed": seed,
        "thread_count": -1,
        "verbose": verbose,
    }
    use_best = False
    if eval_pool is not None and early_stopping_rounds is not None:
        params["early_stopping_rounds"] = early_stopping_rounds
        use_best = True

    model: CatBoostRanker | CatBoostClassifier = (
        CatBoostClassifier(**params) if is_classifier else CatBoostRanker(**params)
    )
    model.fit(train_pool, eval_set=eval_pool, use_best_model=use_best)
    logger.info(
        "Trained CatBoost(%s) in %.2fs (best_iter=%s)",
        loss_function,
        time.perf_counter() - t0,
        model.get_best_iteration() if use_best else iterations,
    )
    return model


def select_top_k_predictions(
    features_df: pl.DataFrame,
    scores: np.ndarray,
    requests_df: pl.DataFrame,
    top_k: int = 10,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Select top-K unique items per request ordered by descending score.

    Returns:
        preds_list_df: `(request_id, pred_items)` for metric evaluation.
        submission_df: `(request_id, item_ids)` aligned with `requests_df` order.
    """
    scored = (
        features_df.select(["request_id", "item_id"])
        .with_columns(pl.Series("score", scores))
        .sort(["request_id", "score", "item_id"], descending=[False, True, False])
        .unique(subset=["request_id", "item_id"], keep="first", maintain_order=True)
        .group_by("request_id", maintain_order=True)
        .head(top_k)
    )

    preds_list_df = scored.group_by("request_id", maintain_order=True).agg(
        pl.col("item_id").alias("pred_items")
    )

    # Preserve exact request_id order from input `requests_df`; empty string if 0 candidates.
    submission_df = (
        requests_df.select("request_id")
        .join(
            preds_list_df.with_columns(
                pl.col("pred_items").cast(pl.List(pl.Utf8)).list.join(" ").alias("item_ids")
            ).select(["request_id", "item_ids"]),
            on="request_id",
            how="left",
        )
        .with_columns(pl.col("item_ids").fill_null(""))
    )
    return preds_list_df, submission_df
