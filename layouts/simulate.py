"""The head-to-head experiment: one shared endpoint against one endpoint per variant.

Both layouts receive exactly the same requests. The question is how long those
requests wait, how many workers start, and how much GPU time each setup burns.

Two traffic shapes are worth running, because they answer different questions:

``steady``
    A constant stream, rotating through the variants. Each layout pays its
    startup cost once, and the comparison is mostly about whether a warm worker
    can help a request for a different variant.

``bursty``
    Short bursts separated by gaps longer than the idle timeout, so the pool
    scales to zero in between. This is where the layouts separate, because
    startup is paid once per endpoint: the shared layout wakes one pool per
    burst while the separate layout wakes one per variant.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from .workers import (
    Endpoint,
    Layout,
    LayoutResult,
    Request,
    bursty_stream,
    run_layout,
    steady_stream,
)

DEFAULT_ADAPTERS = ("extract", "sql", "route")


@dataclass(frozen=True)
class EndpointConfig:
    """Settings held identical across both layouts, so only the layout differs."""

    cold_start_seconds: float = 245.0
    execution_seconds: float = 0.5
    idle_seconds: float = 5.0
    max_workers: int = 3


def shared_layout(adapters: Sequence[str] = DEFAULT_ADAPTERS,
                  config: EndpointConfig = EndpointConfig()) -> Layout:
    """One endpoint that loads the base model and every adapter."""
    return Layout(
        name="shared endpoint",
        endpoints=[Endpoint(
            name="shared",
            adapters=tuple(adapters),
            cold_start_seconds=config.cold_start_seconds,
            execution_seconds=config.execution_seconds,
            idle_seconds=config.idle_seconds,
            max_workers=config.max_workers,
        )],
    )


def separate_layout(adapters: Sequence[str] = DEFAULT_ADAPTERS,
                    config: EndpointConfig = EndpointConfig()) -> Layout:
    """One endpoint per adapter, each loading the base model and one adapter."""
    return Layout(
        name="separate endpoints",
        endpoints=[Endpoint(
            name=adapter,
            adapters=(adapter,),
            cold_start_seconds=config.cold_start_seconds,
            execution_seconds=config.execution_seconds,
            idle_seconds=config.idle_seconds,
            max_workers=config.max_workers,
        ) for adapter in adapters],
    )


def build_stream(pattern: str, adapters: Sequence[str], duration_seconds: float = 300.0,
                 interval_seconds: float = 1.0) -> List[Request]:
    if pattern == "steady":
        return steady_stream(adapters, duration_seconds, interval_seconds)
    if pattern == "bursty":
        return bursty_stream(adapters, interval_seconds=interval_seconds)
    raise ValueError(f"unknown traffic pattern {pattern!r}; expected 'steady' or 'bursty'")


def compare(pattern: str = "steady", adapters: Sequence[str] = DEFAULT_ADAPTERS,
            config: EndpointConfig = EndpointConfig(), duration_seconds: float = 300.0,
            interval_seconds: float = 1.0) -> List[LayoutResult]:
    """Run both layouts against one identical request stream."""
    requests = build_stream(pattern, adapters, duration_seconds, interval_seconds)
    arrival_end = max(r.arrived_at for r in requests)
    horizon = arrival_end + config.execution_seconds
    return [
        run_layout(shared_layout(adapters, config), requests, horizon=horizon),
        run_layout(separate_layout(adapters, config), requests, horizon=horizon),
    ]


def format_results(results: Sequence[LayoutResult], total_requests: int) -> str:
    header = ["layout", "requests", "done", "median wait", "p95 wait",
              "workers", "cold starts", "billed s"]
    rows = [header]
    for result in results:
        rows.append([
            result.layout,
            str(total_requests),
            str(result.completed_count),
            f"{result.median_delay:.1f}s",
            f"{result.p95_delay:.1f}s",
            str(result.peak_workers),
            str(result.cold_starts),
            f"{result.billed_seconds:.0f}",
        ])
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines = []
    for index, row in enumerate(rows):
        lines.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())
        if index == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)
