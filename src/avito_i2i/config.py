"""Configuration constants and default hyperparameters."""

from dataclasses import dataclass, field
from pathlib import Path

US_PER_SECOND = 1_000_000
US_PER_MINUTE = 60 * US_PER_SECOND
US_PER_HOUR = 3_600 * US_PER_SECOND
US_PER_DAY = 24 * US_PER_HOUR

# Sentinel for null region_id during integer hashing / sparse indexing.
# Safe because region_id is Int32 (real values fit in [-2**31, 2**31 - 1]).
NULL_REGION_SENTINEL = -(1 << 40)

EVENT_WEIGHTS: dict[str, float] = {
    "view": 1.0,
    "favorite": 3.0,
    "first_text_message": 5.0,
}


@dataclass(frozen=True)
class PipelineConfig:
    """Centralized configuration for reproducible training, validation, and inference."""

    data_dir: Path = Path("data/bootcamp_w1_2027/public_dataset")
    artifacts_dir: Path = Path("artifacts")
    output_dir: Path = Path(".")
    seed: int = 42

    # Temporal split boundaries (in microseconds relative to dataset cutoff t=0)
    val_cutoff_us: int = -US_PER_DAY
    train_cutoffs_us: tuple[int, ...] = (-2 * US_PER_DAY, -3 * US_PER_DAY)
    request_window_us: int = 6 * US_PER_HOUR
    target_window_us: int = US_PER_DAY

    # Stage 1 candidate generation budgets
    max_candidates: int = 120
    i2i_top_k: int = 140
    user_hist_max_items: int = 60
    user_anchor_context_items: int = 12
    user_context_i2i_per_item: int = 35
    two_hop_seed_items: int = 10
    two_hop_per_seed: int = 25
    geo_pop_top_k: int = 100

    # Sparse i2i graph parameters
    i2i_recency_halflife_days: float = 4.0
    i2i_iuf_power: float = 0.70
    i2i_same_loc_bonus: float = 0.25
    i2i_max_user_items_in_mr: int = 400
    i2i_cosine_shrinkage: float = 3.0
    i2i_trans_shrinkage: float = 2.0

    # Training sampling & ranker settings
    max_train_positive_queries_per_cutoff: int = 35_000
    train_neg_per_query_cap: int = 60
    inference_chunk_size: int = 45_000
    top_k_output: int = 10

    catboost_params: dict[str, object] = field(
        default_factory=lambda: {
            "loss_function": "YetiRank",
            "eval_metric": "NDCG:top=10",
            "iterations": 1600,
            "learning_rate": 0.06,
            "depth": 7,
            "l2_leaf_reg": 6.0,
            "random_seed": 42,
            "thread_count": -1,
            "verbose": 200,
        }
    )
