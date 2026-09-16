"""The memory arithmetic, which is the whole argument for a shared base."""

import pytest

from layouts.economics import GpuRate, always_on_monthly, breakeven_variants, startup_share
from layouts.memory import (
    ModelSpec,
    comparison_rows,
    kv_cache_headroom_gb,
    marginal_cost_gb,
    merged_footprint_gb,
    shared_footprint_gb,
    variants_per_gpu,
)
from layouts.techniques import ALL_TECHNIQUES, by_key, workers_needed


def test_merged_footprint_grows_with_every_variant():
    spec = ModelSpec()
    assert merged_footprint_gb(spec, 1) == pytest.approx(15.2)
    assert merged_footprint_gb(spec, 3) == pytest.approx(45.6)
    assert merged_footprint_gb(spec, 100) == pytest.approx(1520.0)


def test_shared_footprint_is_one_base_plus_adapters():
    spec = ModelSpec()
    one = shared_footprint_gb(spec, 1)
    hundred = shared_footprint_gb(spec, 100)
    assert one == pytest.approx(15.2 + 40.0 / 1024.0)
    assert hundred == pytest.approx(15.2 + 100 * 40.0 / 1024.0)
    # A hundred variants on a shared base stay far below a single terabyte.
    assert hundred < 20.0
    assert merged_footprint_gb(spec, 100) / hundred > 75


def test_zero_variants_occupy_nothing():
    spec = ModelSpec()
    assert shared_footprint_gb(spec, 0) == 0.0
    assert merged_footprint_gb(spec, 0) == 0.0


def test_negative_variant_counts_are_rejected():
    spec = ModelSpec()
    with pytest.raises(ValueError):
        shared_footprint_gb(spec, -1)
    with pytest.raises(ValueError):
        merged_footprint_gb(spec, -1)


def test_shared_base_leaves_room_for_kv_cache():
    spec = ModelSpec()
    headroom = kv_cache_headroom_gb(spec, 3)
    assert 60.0 < headroom < 65.0
    assert kv_cache_headroom_gb(spec, 3, merged=True) < headroom


def test_a_hundred_merged_variants_do_not_fit_on_one_card():
    spec = ModelSpec()
    assert kv_cache_headroom_gb(spec, 100, merged=True) < 0
    assert kv_cache_headroom_gb(spec, 100) > 0


def test_marginal_cost_is_the_headline_difference():
    spec = ModelSpec()
    assert marginal_cost_gb(spec, merged=True) == pytest.approx(15.2)
    assert marginal_cost_gb(spec) == pytest.approx(40.0 / 1024.0)
    assert marginal_cost_gb(spec, merged=True) > 300 * marginal_cost_gb(spec)


def test_variants_per_gpu_respects_the_kv_reserve():
    spec = ModelSpec()
    assert variants_per_gpu(spec, reserve_gb=20.0, merged=True) == 3
    assert variants_per_gpu(spec, reserve_gb=20.0) > 1000
    assert variants_per_gpu(spec, reserve_gb=100.0) == 0


def test_comparison_rows_cover_every_requested_count():
    spec = ModelSpec()
    rows = comparison_rows(spec, counts=(1, 5))
    assert [row[0] for row in rows] == [1, 5]
    assert all(len(row) == 4 for row in rows)


def test_breakeven_matches_the_variants_per_gpu_calculation():
    spec = ModelSpec()
    assert breakeven_variants(spec.base_gb, spec.adapter_mb, spec.gpu_gb) == \
        variants_per_gpu(spec)


def test_gpu_rate_bills_by_the_hour():
    rate = GpuRate(usd_per_hour=3.6)
    assert rate.cost(3600.0) == pytest.approx(3.6)
    assert rate.cost(0.0) == 0.0
    with pytest.raises(ValueError):
        rate.cost(-1.0)


def test_warm_floor_scales_with_endpoint_count():
    rate = GpuRate(usd_per_hour=1.0)
    assert always_on_monthly(rate, 3) == pytest.approx(3 * always_on_monthly(rate, 1))


def test_startup_share_is_bounded():
    assert startup_share(1000.0, 2, 245.0) == pytest.approx(0.49)
    assert startup_share(100.0, 10, 245.0) == 1.0
    assert startup_share(0.0, 3, 245.0) == 0.0


def test_only_the_merged_layout_duplicates_the_base_model():
    assert by_key("merged").shares_base_model is False
    assert by_key("startup").shares_base_model is True
    assert by_key("on-demand").shares_base_model is True
    assert "complete copy" in by_key("merged").marginal_unit()
    assert by_key("startup").marginal_unit() == "one adapter"


def test_unknown_technique_keys_are_rejected():
    with pytest.raises(KeyError):
        by_key("does-not-exist")


def test_request_time_loading_is_the_one_with_a_slow_first_request():
    penalised = {t.key for t in ALL_TECHNIQUES if t.first_request_penalty}
    assert "on-demand" in penalised
    assert "startup" not in penalised


def test_separate_endpoints_need_a_warm_worker_each():
    merged = by_key("merged")
    shared = by_key("startup")
    assert workers_needed(merged, variants=100, concurrent_requests=4) == 100
    assert workers_needed(shared, variants=100, concurrent_requests=4) == 4
    assert workers_needed(shared, variants=0, concurrent_requests=4) == 0
