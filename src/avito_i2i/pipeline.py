"""Reproducible CLI pipeline for validation, training, and chunked production inference."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import polars as pl
from tqdm import tqdm

from avito_i2i.candidates import generate_candidates_batch
from avito_i2i.config import NULL_REGION_SENTINEL, PipelineConfig
from avito_i2i.data import (
    attach_anchor_metadata,
    build_temporal_split,
    load_catalog,
    load_requests,
    scan_history,
)
from avito_i2i.features import build_ranking_features, compute_catalog_pool_sizes
from avito_i2i.hybrid import (
    STANDARD_POOL_WEIGHTS,
    combine_pool_scores,
    expanded_retrieval_config,
    score_pool,
)
from avito_i2i.index import (
    OfflineArtifacts,
    build_offline_artifacts,
    load_offline_artifacts,
    save_offline_artifacts,
)
from avito_i2i.metrics import evaluate_predictions_frame, validate_submission_rules
from avito_i2i.ranker import (
    RankerEnsemble,
    prepare_training_frame,
    select_top_k_predictions,
    train_catboost_ranker,
)

logger = logging.getLogger(__name__)


def _build_catalog_fallback_pool(catalog_df: pl.DataFrame, max_per_bucket: int = 20) -> pl.DataFrame:
    """Deterministic fallback pool of active catalog items per `(microcat, region)`."""
    return (
        catalog_df.select(
            [
                "microcat_id",
                pl.col("region_id").fill_null(NULL_REGION_SENTINEL).cast(pl.Int64).alias("region_key"),
                "location_id",
                "item_id",
            ]
        )
        .sort(["microcat_id", "region_key", "item_id"])
        .group_by(["microcat_id", "region_key"], maintain_order=True)
        .head(max_per_bucket)
    )


def _build_training_frame_for_cutoffs(
    catalog_df: pl.DataFrame,
    history_lf: pl.LazyFrame,
    cutoffs_us: tuple[int, ...],
    config: PipelineConfig,
    mr_sizes_df: pl.DataFrame,
    ml_sizes_df: pl.DataFrame,
) -> pl.DataFrame:
    """Build concatenated unbiased training frames across historical cutoffs."""
    frames: list[pl.DataFrame] = []
    for cutoff_us in cutoffs_us:
        split = build_temporal_split(
            catalog_df=catalog_df,
            history_lf=history_lf,
            cutoff_us=cutoff_us,
            request_window_us=config.request_window_us,
            target_window_us=config.target_window_us,
            max_positive_queries=config.max_train_positive_queries_per_cutoff,
            seed=config.seed,
        )
        artifacts = build_offline_artifacts(catalog_df, history_lf, cutoff_us, config)
        batch = generate_candidates_batch(split.requests_df, artifacts, history_lf, config)
        feats = build_ranking_features(batch, artifacts, mr_sizes_df, ml_sizes_df)
        tf = prepare_training_frame(
            feats,
            split.gt_df,
            neg_per_query_cap=config.train_neg_per_query_cap,
            seed=config.seed,
        )
        logger.info(
            "Cutoff %d: train_rows=%d, queries=%d, positives=%d",
            cutoff_us,
            tf.height,
            tf["request_id"].n_unique(),
            int(tf["label"].sum()),
        )
        frames.append(tf)
        del artifacts, batch, feats

    return pl.concat(frames)


def _fit_ensemble(train_df: pl.DataFrame, config: PipelineConfig) -> RankerEnsemble:
    """Train the YetiRank + Logloss CatBoost ensemble on prepared training frame."""
    cb_params = config.catboost_params
    m_yeti = train_catboost_ranker(
        train_df=train_df,
        val_df=None,
        loss_function="YetiRank",
        iterations=config.yeti_iterations,
        learning_rate=config.ranker_learning_rate,
        depth=int(cb_params.get("depth", 6)),
        l2_leaf_reg=float(cb_params.get("l2_leaf_reg", 6.0)),
        border_count=int(cb_params.get("border_count", 128)),
        one_hot_max_size=int(cb_params.get("one_hot_max_size", 32)),
        rsm=float(cb_params.get("rsm", 0.8)),
        metric_period=int(cb_params.get("metric_period", 100)),
        seed=config.seed,
    )
    m_logloss = train_catboost_ranker(
        train_df=train_df,
        val_df=None,
        loss_function="Logloss",
        iterations=config.logloss_iterations,
        learning_rate=config.ranker_learning_rate,
        depth=int(cb_params.get("depth", 6)),
        l2_leaf_reg=float(cb_params.get("l2_leaf_reg", 6.0)),
        border_count=int(cb_params.get("border_count", 128)),
        one_hot_max_size=int(cb_params.get("one_hot_max_size", 32)),
        rsm=float(cb_params.get("rsm", 0.8)),
        metric_period=int(cb_params.get("metric_period", 100)),
        seed=config.seed,
    )
    return RankerEnsemble(
        models=[m_yeti, m_logloss],
        weights=list(config.ensemble_weights),
    )


def run_validate(config: PipelineConfig) -> dict[str, object]:
    """Run leak-free temporal validation: train on (-48h, -72h), evaluate on untouched -24h."""
    t0 = time.perf_counter()
    catalog_df = load_catalog(config.data_dir)
    history_lf = scan_history(config.data_dir)
    mr_sizes_df, ml_sizes_df = compute_catalog_pool_sizes(catalog_df)

    train_df = _build_training_frame_for_cutoffs(
        catalog_df=catalog_df,
        history_lf=history_lf,
        cutoffs_us=config.train_cutoffs_us,
        config=config,
        mr_sizes_df=mr_sizes_df,
        ml_sizes_df=ml_sizes_df,
    )
    ensemble = _fit_ensemble(train_df, config)
    del train_df

    val_split = build_temporal_split(
        catalog_df=catalog_df,
        history_lf=history_lf,
        cutoff_us=config.val_cutoff_us,
        request_window_us=config.request_window_us,
        target_window_us=config.target_window_us,
    )
    val_artifacts = build_offline_artifacts(catalog_df, history_lf, config.val_cutoff_us, config)
    val_batch = generate_candidates_batch(val_split.requests_df, val_artifacts, history_lf, config)
    val_feats = build_ranking_features(val_batch, val_artifacts, mr_sizes_df, ml_sizes_df)

    warm_items = val_artifacts.item_stats_df.select("item_id")
    gt_warm = (
        val_split.gt_df.explode("gt_items")
        .join(warm_items, left_on="gt_items", right_on="item_id", how="inner")
        .group_by("request_id")
        .agg(pl.col("gt_items"))
    )

    s1_preds, _ = select_top_k_predictions(
        val_feats, val_feats["retrieval_score"].to_numpy(), val_split.requests_df, top_k=config.max_candidates
    )
    stage1_all = evaluate_predictions_frame(s1_preds, val_split.gt_df, ks=(10, 100, config.max_candidates))
    stage1_warm = evaluate_predictions_frame(s1_preds, gt_warm, ks=(10, 100, config.max_candidates))

    ens_scores = ensemble.predict_scores(val_feats)
    s2_preds, _ = select_top_k_predictions(val_feats, ens_scores, val_split.requests_df, top_k=config.top_k_output)
    stage2_all = evaluate_predictions_frame(s2_preds, val_split.gt_df, ks=(10,))
    stage2_warm = evaluate_predictions_frame(s2_preds, gt_warm, ks=(10,))

    yeti_scores = RankerEnsemble([ensemble.models[0]], [1.0]).predict_scores(val_feats)
    yeti_preds, _ = select_top_k_predictions(val_feats, yeti_scores, val_split.requests_df, top_k=config.top_k_output)
    yeti_all = evaluate_predictions_frame(yeti_preds, val_split.gt_df, ks=(10,))
    yeti_warm = evaluate_predictions_frame(yeti_preds, gt_warm, ks=(10,))

    ll_scores = RankerEnsemble([ensemble.models[1]], [1.0]).predict_scores(val_feats)
    ll_preds, _ = select_top_k_predictions(val_feats, ll_scores, val_split.requests_df, top_k=config.top_k_output)
    ll_all = evaluate_predictions_frame(ll_preds, val_split.gt_df, ks=(10,))
    ll_warm = evaluate_predictions_frame(ll_preds, gt_warm, ks=(10,))

    report: dict[str, object] = {
        "val_cutoff_us": config.val_cutoff_us,
        "train_cutoffs_us": list(config.train_cutoffs_us),
        "total_pseudo_requests": val_split.total_pseudo_requests,
        "positive_val_queries_all": val_split.requests_df.height,
        "positive_val_queries_warm": gt_warm.height,
        "stage1_all": stage1_all,
        "stage1_warm": stage1_warm,
        "yeti_all": yeti_all,
        "yeti_warm": yeti_warm,
        "logloss_all": ll_all,
        "logloss_warm": ll_warm,
        "ensemble_all": stage2_all,
        "ensemble_warm": stage2_warm,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    (config.artifacts_dir / "validation_metrics.json").write_text(json.dumps(report, indent=2))
    logger.info("Validation report saved to %s", config.artifacts_dir / "validation_metrics.json")
    return report


def run_train(config: PipelineConfig) -> Path:
    """Train final ensemble on freshest leak-free cutoffs `(-24h, -48h)` and save to `artifacts/model`."""
    t0 = time.perf_counter()
    catalog_df = load_catalog(config.data_dir)
    history_lf = scan_history(config.data_dir)
    mr_sizes_df, ml_sizes_df = compute_catalog_pool_sizes(catalog_df)

    train_df = _build_training_frame_for_cutoffs(
        catalog_df=catalog_df,
        history_lf=history_lf,
        cutoffs_us=config.final_train_cutoffs_us,
        config=config,
        mr_sizes_df=mr_sizes_df,
        ml_sizes_df=ml_sizes_df,
    )
    ensemble = _fit_ensemble(train_df, config)
    model_dir = config.artifacts_dir / "model"
    ensemble.save(model_dir)
    logger.info("Saved final RankerEnsemble to %s in %.2fs", model_dir, time.perf_counter() - t0)
    return model_dir


def _predict_chunked(
    requests_df: pl.DataFrame,
    artifacts: OfflineArtifacts,
    history_lf: pl.LazyFrame,
    ensemble: RankerEnsemble,
    config: PipelineConfig,
    mr_sizes_df: pl.DataFrame,
    ml_sizes_df: pl.DataFrame,
    fallback_pool: pl.DataFrame,
    ranking_profile: str = "standard",
) -> pl.DataFrame:
    """Run deterministic chunked candidate generation, feature extraction, and ranking."""
    req_enriched = attach_anchor_metadata(
        requests_df=requests_df,
        catalog_df=artifacts.catalog_df,
        history_lf=history_lf,
        cutoff_us=artifacts.cutoff_us,
    )

    chunk_size = config.inference_chunk_size
    n_total = req_enriched.height
    sub_parts: list[pl.DataFrame] = []
    expanded_config = (
        None if ranking_profile == "standard" else expanded_retrieval_config(config)
    )

    for start in tqdm(range(0, n_total, chunk_size), desc="Predicting chunks"):
        end = min(start + chunk_size, n_total)
        req_chunk = req_enriched.slice(start, end - start)
        batch = generate_candidates_batch(
            requests_df=req_chunk,
            artifacts=artifacts,
            history_lf=history_lf,
            config=config,
            catalog_fallback_pool=fallback_pool,
        )
        feats = build_ranking_features(batch, artifacts, mr_sizes_df, ml_sizes_df)
        del batch
        if expanded_config is None:
            scores = ensemble.predict_scores(feats)
        else:
            standard = feats.select("req_pos", "item_id").with_columns(
                pl.Series("standard_score", score_pool(ensemble, feats))
            )
            del feats
            expanded = generate_candidates_batch(
                req_chunk, artifacts, history_lf, expanded_config, fallback_pool
            )
            feats = build_ranking_features(expanded, artifacts, mr_sizes_df, ml_sizes_df)
            del expanded
            scores = combine_pool_scores(
                feats, score_pool(ensemble, feats), standard, STANDARD_POOL_WEIGHTS[ranking_profile]
            )
        _, sub_chunk = select_top_k_predictions(feats, scores, req_chunk, top_k=config.top_k_output)
        sub_parts.append(sub_chunk)

    return pl.concat(sub_parts)


def run_predict(
    config: PipelineConfig,
    only_requests: bool = False,
    reuse_index: bool = True,
    ranking_profile: str = "standard",
    extra_ranking_profile: str | None = None,
) -> dict[str, object]:
    """Generate `answer.csv` (and `answer_extra.csv` if available/requested) with strict constraint checks."""
    t0 = time.perf_counter()
    catalog_df = load_catalog(config.data_dir)
    history_lf = scan_history(config.data_dir)
    mr_sizes_df, ml_sizes_df = compute_catalog_pool_sizes(catalog_df)
    fallback_pool = _build_catalog_fallback_pool(catalog_df)

    model_dir = config.artifacts_dir / "model"
    ensemble = RankerEnsemble.load(model_dir)

    index_dir = config.artifacts_dir / "index_t0"
    if reuse_index and (index_dir / "meta.json").exists():
        logger.info("Loading cached offline artifacts from %s", index_dir)
        artifacts = load_offline_artifacts(index_dir, catalog_df)
    else:
        artifacts = build_offline_artifacts(catalog_df, history_lf, cutoff_us=0, config=config)
        save_offline_artifacts(artifacts, index_dir)

    req_path = config.data_dir / "requests.parquet"
    req_extra_path = config.data_dir / "requests_extra.parquet"
    requests_df = load_requests(req_path)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    answer_path = config.output_dir / "answer.csv"
    answer_extra_path = config.output_dir / "answer_extra.csv"

    summary: dict[str, object] = {}

    if not only_requests and req_extra_path.exists():
        req_extra_df = load_requests(req_extra_path)
        extra_profile = extra_ranking_profile or ranking_profile
        sub_extra = _predict_chunked(
            requests_df=req_extra_df,
            artifacts=artifacts,
            history_lf=history_lf,
            ensemble=ensemble,
            config=config,
            mr_sizes_df=mr_sizes_df,
            ml_sizes_df=ml_sizes_df,
            fallback_pool=fallback_pool,
            ranking_profile=extra_profile,
        )

        if extra_profile == ranking_profile:
            sub_main = requests_df.select("request_id").join(
                sub_extra, on="request_id", how="left", maintain_order="left"
            ).with_columns(pl.col("item_ids").fill_null(""))
        else:
            sub_main = _predict_chunked(
                requests_df=requests_df,
                artifacts=artifacts,
                history_lf=history_lf,
                ensemble=ensemble,
                config=config,
                mr_sizes_df=mr_sizes_df,
                ml_sizes_df=ml_sizes_df,
                fallback_pool=fallback_pool,
                ranking_profile=ranking_profile,
            )
            # Use exactly the submitted recommendations wherever the request sets overlap.
            sub_extra = sub_extra.join(
                sub_main.rename({"item_ids": "main_item_ids"}),
                on="request_id",
                how="left",
                maintain_order="left",
                validate="1:1",
            ).select("request_id", pl.coalesce("main_item_ids", "item_ids").alias("item_ids"))

        sub_extra.write_csv(answer_extra_path)
        sub_main.write_csv(answer_path)

        extra_users = req_extra_df.select("user_id").unique().lazy()
        prior_msgs_extra = (
            history_lf.filter(pl.col("event_type") == "first_text_message")
            .join(extra_users, on="user_id", how="inner")
            .select(["user_id", "item_id"])
            .unique()
            .collect()
        )
        summary["extra_validation"] = validate_submission_rules(sub_extra, req_extra_df, catalog_df, prior_msgs_extra)
        summary["answer_extra_bytes"] = answer_extra_path.stat().st_size
    else:
        sub_main = _predict_chunked(
            requests_df=requests_df,
            artifacts=artifacts,
            history_lf=history_lf,
            ensemble=ensemble,
            config=config,
            mr_sizes_df=mr_sizes_df,
            ml_sizes_df=ml_sizes_df,
            fallback_pool=fallback_pool,
            ranking_profile=ranking_profile,
        )
        sub_main.write_csv(answer_path)

    req_users = requests_df.select("user_id").unique().lazy()
    prior_msgs_main = (
        history_lf.filter(pl.col("event_type") == "first_text_message")
        .join(req_users, on="user_id", how="inner")
        .select(["user_id", "item_id"])
        .unique()
        .collect()
    )
    summary["main_validation"] = validate_submission_rules(sub_main, requests_df, catalog_df, prior_msgs_main)
    summary["answer_bytes"] = answer_path.stat().st_size
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    (config.artifacts_dir / "predict_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Prediction complete in %.2fs: %s", summary["elapsed_sec"], summary)
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Avito i2i RecSys pipeline")
    parser.add_argument(
        "command",
        choices=["validate", "train", "predict", "run-all"],
        help="Pipeline stage to execute",
    )
    parser.add_argument("--data-dir", type=Path, default=PipelineConfig.data_dir)
    parser.add_argument("--artifacts-dir", type=Path, default=PipelineConfig.artifacts_dir)
    parser.add_argument("--output-dir", type=Path, default=PipelineConfig.output_dir)
    parser.add_argument("--only-requests", action="store_true", help="Predict only requests.parquet -> answer.csv")
    parser.add_argument("--rebuild-index", action="store_true", help="Force rebuilding t=0 offline artifacts")
    parser.add_argument(
        "--ranking-profile",
        choices=("standard", *STANDARD_POOL_WEIGHTS),
        default="wide-hybrid-65",
        help="Candidate pools and scoring used at inference",
    )
    parser.add_argument(
        "--extra-ranking-profile",
        choices=("standard", *STANDARD_POOL_WEIGHTS),
        default="standard",
        help="Ranking profile for requests found only in requests_extra.parquet",
    )
    args = parser.parse_args()

    cfg = PipelineConfig(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        output_dir=args.output_dir,
    )

    if args.command == "validate":
        res = run_validate(cfg)
        print(json.dumps(res, indent=2))
    elif args.command == "train":
        run_train(cfg)
    elif args.command == "predict":
        res = run_predict(
            cfg,
            args.only_requests,
            not args.rebuild_index,
            ranking_profile=args.ranking_profile,
            extra_ranking_profile=args.extra_ranking_profile,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "run-all":
        val_res = run_validate(cfg)
        print("Validation:", json.dumps(val_res, indent=2))
        run_train(cfg)
        pred_res = run_predict(
            cfg,
            args.only_requests,
            not args.rebuild_index,
            ranking_profile=args.ranking_profile,
            extra_ranking_profile=args.extra_ranking_profile,
        )
        print("Prediction:", json.dumps(pred_res, indent=2))


if __name__ == "__main__":
    main()
