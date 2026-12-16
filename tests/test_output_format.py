"""End-to-end reproducibility, serialization, and output format tests."""

from dataclasses import replace
from pathlib import Path

import polars as pl

from avito_i2i.config import US_PER_DAY, US_PER_HOUR, PipelineConfig
from avito_i2i.pipeline import run_predict, run_train


def test_end_to_end_train_predict_is_reproducible_and_valid(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    # Build a small synthetic dataset spanning 4 days [-4d, 0) with active catalog and requests
    catalog = pl.DataFrame(
        {
            "item_id": pl.Series([1, 2, 3, 4, 5, 6, 7], dtype=pl.Int32),
            "microcat_id": pl.Series([10, 10, 10, 10, 10, 10, 20], dtype=pl.Int32),
            "location_id": pl.Series([100, 100, 100, 101, 100, 101, 100], dtype=pl.Int32),
            "region_id": pl.Series([50, 50, 50, 50, 50, 50, 50], dtype=pl.Int32),
        }
    )
    catalog.write_parquet(data_dir / "catalog.parquet")

    # Events across days -3, -2, -1 so (-24h, -48h) training cutoffs each have positive examples
    rows = []
    for idx, day_offset in enumerate([-3, -2, -1]):
        t_cut = day_offset * US_PER_DAY
        buyer_id = 101 + idx
        # Distinct buyer views item 1 before t_cut and messages item 3 after t_cut
        rows.append((buyer_id, 1, "view", t_cut - 2 * US_PER_HOUR, 10, 100, 50))
        rows.append((buyer_id, 3, "first_text_message", t_cut + 2 * US_PER_HOUR, 10, 100, 50))
        # Users 201..203 co-interact with items 1, 2, 3, 4 before t_cut
        rows.append((201, 1, "view", t_cut - 5 * US_PER_HOUR, 10, 100, 50))
        rows.append((201, 3, "favorite", t_cut - 4 * US_PER_HOUR, 10, 100, 50))
        rows.append((202, 1, "view", t_cut - 6 * US_PER_HOUR, 10, 100, 50))
        rows.append((202, 4, "view", t_cut - 5 * US_PER_HOUR, 10, 101, 50))
        rows.append((203, 2, "view", t_cut - 3 * US_PER_HOUR, 10, 100, 50))
        rows.append((203, 5, "first_text_message", t_cut - 2 * US_PER_HOUR, 10, 100, 50))

    # User 999 has view on 1 and prior message on 2 (2 must be excluded from predictions)
    rows.append((999, 1, "view", -2 * US_PER_HOUR, 10, 100, 50))
    rows.append((999, 2, "first_text_message", -5 * US_PER_HOUR, 10, 100, 50))

    history = pl.DataFrame(
        rows,
        schema={
            "user_id": pl.Int32,
            "item_id": pl.Int32,
            "event_type": pl.Utf8,
            "event_time_offset_us": pl.Int64,
            "microcat_id": pl.Int32,
            "location_id": pl.Int32,
            "region_id": pl.Int32,
        },
        orient="row",
    )
    history.write_parquet(data_dir / "history.parquet")

    requests = pl.DataFrame(
        {
            "request_id": pl.Series(["r_999_1"], dtype=pl.Utf8),
            "user_id": pl.Series([999], dtype=pl.Int32),
            "anchor_item_id": pl.Series([1], dtype=pl.Int32),
            "anchor_view_offset_us": pl.Series([-2 * US_PER_HOUR], dtype=pl.Int64),
        }
    )
    requests.write_parquet(data_dir / "requests.parquet")

    requests_extra = pl.DataFrame(
        {
            "request_id": pl.Series(["r_999_1", "r_101_1"], dtype=pl.Utf8),
            "user_id": pl.Series([999, 101], dtype=pl.Int32),
            "anchor_item_id": pl.Series([1, 1], dtype=pl.Int32),
            "anchor_view_offset_us": pl.Series([-2 * US_PER_HOUR, -1 * US_PER_HOUR], dtype=pl.Int64),
        }
    )
    requests_extra.write_parquet(data_dir / "requests_extra.parquet")

    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    art_dir = tmp_path / "artifacts"

    cfg1 = PipelineConfig(
        data_dir=data_dir,
        artifacts_dir=art_dir,
        output_dir=out1,
        yeti_iterations=15,
        logloss_iterations=15,
        inference_chunk_size=1,
    )
    run_train(cfg1)
    summary1 = run_predict(cfg1, only_requests=False, reuse_index=False)

    cfg2 = PipelineConfig(
        data_dir=data_dir,
        artifacts_dir=art_dir,
        output_dir=out2,
        yeti_iterations=15,
        logloss_iterations=15,
        inference_chunk_size=1,
    )
    run_predict(cfg2, only_requests=True, reuse_index=True)

    ans1 = (out1 / "answer.csv").read_text(encoding="utf-8")
    ans2 = (out2 / "answer.csv").read_text(encoding="utf-8")
    assert ans1 == ans2
    assert summary1["main_validation"]["n_requests"] == 1
    assert summary1["extra_validation"]["n_requests"] == 2

    # Ensure item 2 (messaged by 999), item 1 (anchor), and item 7 (wrong microcat) never appear for r_999_1
    rec_tokens = ans1.strip().splitlines()[1].split(",")[1].split()
    assert set(rec_tokens).issubset({"3", "4", "5", "6"})
    assert len(rec_tokens) == len(set(rec_tokens))

    mixed = replace(cfg2, output_dir=tmp_path / "mixed")
    run_predict(mixed, ranking_profile="wide-hybrid-65", extra_ranking_profile="standard")
    standard_extra = dict(pl.read_csv(out1 / "answer_extra.csv").iter_rows())
    mixed_main = dict(pl.read_csv(mixed.output_dir / "answer.csv").iter_rows())
    mixed_extra = dict(pl.read_csv(mixed.output_dir / "answer_extra.csv").iter_rows())
    assert mixed_extra == {**standard_extra, **mixed_main}
