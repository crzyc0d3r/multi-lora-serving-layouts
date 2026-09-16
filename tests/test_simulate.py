"""Worker-pool behaviour: the part that decides both latency and the bill."""

import pytest

from layouts.simulate import (
    DEFAULT_ADAPTERS,
    EndpointConfig,
    build_stream,
    compare,
    format_results,
    separate_layout,
    shared_layout,
)
from layouts.workers import (
    Endpoint,
    Layout,
    Request,
    bursty_stream,
    percentile,
    run_layout,
    steady_stream,
)

WARM = EndpointConfig(cold_start_seconds=0.0, execution_seconds=0.5, idle_seconds=5.0,
                      max_workers=3)


def test_steady_stream_has_one_request_per_interval():
    requests = steady_stream(("a", "b"), duration_seconds=10.0, interval_seconds=1.0)
    assert len(requests) == 10
    assert requests[0].arrived_at == 0.0
    assert requests[-1].arrived_at == pytest.approx(9.0)
    assert [r.adapter for r in requests[:4]] == ["a", "b", "a", "b"]


def test_streams_reject_nonsense_settings():
    with pytest.raises(ValueError):
        steady_stream(("a",), duration_seconds=10.0, interval_seconds=0.0)
    with pytest.raises(ValueError):
        steady_stream((), duration_seconds=10.0)
    with pytest.raises(ValueError):
        build_stream("sideways", ("a",))


def test_bursty_stream_leaves_gaps_longer_than_the_idle_timeout():
    requests = bursty_stream(("a",), bursts=3, burst_requests=4, interval_seconds=1.0,
                             gap_seconds=400.0)
    assert len(requests) == 12
    gaps = [requests[i + 1].arrived_at - requests[i].arrived_at
            for i in range(len(requests) - 1)]
    assert max(gaps) >= 400.0


def test_percentile_handles_edges():
    assert percentile([], 0.95) == 0.0
    assert percentile([5.0], 0.95) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 1.0) == 4.0


def test_a_warm_pool_adds_no_delay():
    layout = shared_layout(("a",), WARM)
    requests = steady_stream(("a",), duration_seconds=10.0, interval_seconds=1.0)
    result = run_layout(layout, requests)
    assert result.median_delay == 0.0
    assert result.p95_delay == 0.0
    assert result.median_execution == pytest.approx(0.5)
    assert result.completed_count == len(requests)


def test_the_first_request_to_a_cold_endpoint_waits_for_the_worker():
    config = EndpointConfig(cold_start_seconds=100.0, execution_seconds=0.5, idle_seconds=5.0,
                            max_workers=1)
    layout = shared_layout(("a",), config)
    result = run_layout(layout, [Request(index=0, arrived_at=0.0, adapter="a")])
    completion = result.completions[0]
    assert completion.cold_start is True
    assert completion.delay_seconds == pytest.approx(100.0)
    assert completion.execution_seconds == pytest.approx(0.5)
    assert result.cold_starts == 1


def test_a_pool_never_exceeds_its_worker_ceiling():
    config = EndpointConfig(cold_start_seconds=50.0, execution_seconds=1.0, idle_seconds=5.0,
                            max_workers=2)
    layout = shared_layout(("a", "b"), config)
    requests = steady_stream(("a", "b"), duration_seconds=30.0, interval_seconds=1.0)
    result = run_layout(layout, requests)
    assert result.peak_workers <= 2
    assert result.cold_starts <= 2


def test_requests_are_never_lost():
    layout = shared_layout(DEFAULT_ADAPTERS, WARM)
    requests = steady_stream(DEFAULT_ADAPTERS, duration_seconds=20.0, interval_seconds=1.0)
    result = run_layout(layout, requests)
    assert len(result.completions) == len(requests)
    assert all(c.finished_at > c.started_at for c in result.completions)
    assert all(c.delay_seconds >= 0 for c in result.completions)


def test_separate_endpoints_pay_startup_once_per_variant():
    results = compare(pattern="steady", adapters=DEFAULT_ADAPTERS, duration_seconds=300.0)
    shared, separate = results
    assert shared.layout == "shared endpoint"
    assert separate.layout == "separate endpoints"
    # One pool wakes up once; three pools wake up three times over.
    assert separate.cold_starts > shared.cold_starts
    assert separate.billed_seconds > shared.billed_seconds


def test_the_gap_widens_when_the_pool_scales_to_zero_between_bursts():
    results = compare(pattern="bursty", adapters=DEFAULT_ADAPTERS)
    shared, separate = results
    assert separate.cold_starts >= 3 * shared.cold_starts / 3
    assert separate.cold_starts > shared.cold_starts
    assert separate.median_delay >= shared.median_delay


def test_one_variant_makes_the_two_layouts_identical():
    requests = steady_stream(("only",), duration_seconds=30.0, interval_seconds=1.0)
    config = EndpointConfig(cold_start_seconds=20.0, execution_seconds=0.5, idle_seconds=5.0,
                            max_workers=2)
    shared = run_layout(shared_layout(("only",), config), requests)
    separate = run_layout(separate_layout(("only",), config), requests)
    assert shared.cold_starts == separate.cold_starts
    assert shared.billed_seconds == pytest.approx(separate.billed_seconds)
    assert shared.median_delay == pytest.approx(separate.median_delay)


def test_waiting_dominates_when_the_cold_start_is_long():
    results = compare(pattern="steady", adapters=DEFAULT_ADAPTERS, duration_seconds=120.0)
    for result in results:
        assert 0.0 <= result.delay_share <= 1.0
    # Half a second of generation against minutes of startup.
    assert results[1].delay_share > 0.9


def test_routing_rejects_an_adapter_no_endpoint_serves():
    layout = Layout(name="tiny", endpoints=[Endpoint(name="one", adapters=("a",))])
    with pytest.raises(KeyError):
        layout.endpoint_for("b")


def test_results_table_names_both_layouts():
    results = compare(pattern="steady", adapters=DEFAULT_ADAPTERS, duration_seconds=30.0)
    table = format_results(results, len(results[0].completions))
    assert "shared endpoint" in table
    assert "separate endpoints" in table
    assert "cold starts" in table
