"""A serverless worker pool, reduced to the behaviour that decides the bill.

Serverless GPU platforms report whether workers are running, starting,
throttled, or waiting for capacity, and that distinction is the whole point of
measuring here: a model that answers in half a second still feels slow if the
endpoint has to pull an image and download weights every time it wakes up.

So every request is scored on two separate clocks:

``delay``
    Everything before a worker picks the job up, including worker startup and
    any wait for capacity.

``execution``
    The model actually generating tokens.

The scheduling policy is deliberately simple and deterministic:

1. If a warm worker is free right now, use it. No delay.
2. Otherwise, if the endpoint is below its worker ceiling, boot one. The request
   waits out the cold start.
3. Otherwise, queue behind whichever existing worker frees up first.

A worker shuts down once it has been idle for the endpoint's idle timeout, and
billing covers its whole life: startup, execution, and idle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import median
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Request:
    index: int
    arrived_at: float
    adapter: str


@dataclass(frozen=True)
class Completion:
    request: Request
    endpoint: str
    worker_id: int
    started_at: float
    finished_at: float
    cold_start: bool

    @property
    def delay_seconds(self) -> float:
        return self.started_at - self.request.arrived_at

    @property
    def execution_seconds(self) -> float:
        return self.finished_at - self.started_at


@dataclass
class Endpoint:
    """One API and scaling configuration, which may start several workers."""

    name: str
    adapters: Tuple[str, ...]
    cold_start_seconds: float = 245.0
    execution_seconds: float = 0.5
    idle_seconds: float = 5.0
    max_workers: int = 3

    def serves(self, adapter: str) -> bool:
        return adapter in self.adapters


@dataclass
class _Worker:
    worker_id: int
    started_at: float
    ready_at: float
    free_at: float

    def alive_until(self, idle_seconds: float) -> float:
        return self.free_at + idle_seconds


@dataclass
class EndpointSimulator:
    """Tracks the worker pool behind one endpoint."""

    endpoint: Endpoint
    workers: List[_Worker] = field(default_factory=list)
    peak_workers: int = 0
    cold_starts: int = 0

    def _alive(self, now: float) -> List[_Worker]:
        idle = self.endpoint.idle_seconds
        return [w for w in self.workers if now <= w.alive_until(idle)]

    def _boot(self, now: float) -> _Worker:
        worker = _Worker(
            worker_id=len(self.workers) + 1,
            started_at=now,
            ready_at=now + self.endpoint.cold_start_seconds,
            free_at=now + self.endpoint.cold_start_seconds,
        )
        self.workers.append(worker)
        self.cold_starts += 1
        return worker

    def submit(self, request: Request) -> Completion:
        now = request.arrived_at
        alive = self._alive(now)
        free_now = [w for w in alive if max(w.ready_at, w.free_at) <= now]
        if free_now:
            worker = min(free_now, key=lambda w: w.free_at)
            started_at = now
            cold = False
        elif len(alive) < self.endpoint.max_workers:
            worker = self._boot(now)
            started_at = worker.ready_at
            cold = True
            alive = alive + [worker]
        else:
            worker = min(alive, key=lambda w: max(w.ready_at, w.free_at))
            started_at = max(worker.ready_at, worker.free_at)
            cold = False
        finished_at = started_at + self.endpoint.execution_seconds
        worker.free_at = finished_at
        self.peak_workers = max(self.peak_workers, len(alive))
        return Completion(
            request=request,
            endpoint=self.endpoint.name,
            worker_id=worker.worker_id,
            started_at=started_at,
            finished_at=finished_at,
            cold_start=cold,
        )

    def billed_seconds(self, horizon: float) -> float:
        """Startup plus execution plus idle, for every worker this pool started."""
        total = 0.0
        for worker in self.workers:
            end = min(horizon, worker.alive_until(self.endpoint.idle_seconds))
            total += max(0.0, end - worker.started_at)
        return total


@dataclass
class Layout:
    """A complete deployment: one endpoint, or one endpoint per variant."""

    name: str
    endpoints: List[Endpoint]

    def endpoint_for(self, adapter: str) -> Endpoint:
        for endpoint in self.endpoints:
            if endpoint.serves(adapter):
                return endpoint
        raise KeyError(f"no endpoint in layout {self.name!r} serves adapter {adapter!r}")


@dataclass
class LayoutResult:
    """Everything worth comparing between two layouts."""

    layout: str
    completions: List[Completion]
    billed_seconds: float
    peak_workers: int
    cold_starts: int
    horizon: float

    @property
    def completed(self) -> List[Completion]:
        return [c for c in self.completions if c.finished_at <= self.horizon]

    @property
    def completed_count(self) -> int:
        return len(self.completed)

    @property
    def median_delay(self) -> float:
        delays = [c.delay_seconds for c in self.completions]
        return median(delays) if delays else 0.0

    @property
    def p95_delay(self) -> float:
        return percentile([c.delay_seconds for c in self.completions], 0.95)

    @property
    def median_execution(self) -> float:
        times = [c.execution_seconds for c in self.completions]
        return median(times) if times else 0.0

    @property
    def delay_share(self) -> float:
        """Share of total time spent waiting rather than generating."""
        waiting = sum(c.delay_seconds for c in self.completions)
        running = sum(c.execution_seconds for c in self.completions)
        total = waiting + running
        return (waiting / total) if total > 0 else 0.0


def percentile(values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile, which needs no interpolation policy."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, min(len(ordered), math.ceil(fraction * len(ordered))))
    return ordered[rank - 1]


def steady_stream(adapters: Sequence[str], duration_seconds: float,
                  interval_seconds: float = 1.0) -> List[Request]:
    """One request every ``interval_seconds``, rotating through the adapters."""
    if interval_seconds <= 0:
        raise ValueError("interval must be positive")
    if not adapters:
        raise ValueError("at least one adapter is required")
    requests: List[Request] = []
    now = 0.0
    index = 0
    while now < duration_seconds:
        requests.append(Request(index=index, arrived_at=now, adapter=adapters[index % len(adapters)]))
        index += 1
        now += interval_seconds
    return requests


def bursty_stream(adapters: Sequence[str], bursts: int = 4, burst_requests: int = 12,
                  interval_seconds: float = 1.0, gap_seconds: float = 400.0) -> List[Request]:
    """Short bursts separated by gaps long enough for the pool to scale to zero.

    This is the traffic shape where the layouts really diverge. Startup is paid
    once per endpoint, so when every endpoint has to wake up again after each
    quiet period, the separate layout pays that bill once per variant.
    """
    requests: List[Request] = []
    now = 0.0
    index = 0
    for _ in range(max(1, bursts)):
        for _ in range(max(1, burst_requests)):
            requests.append(
                Request(index=index, arrived_at=now, adapter=adapters[index % len(adapters)])
            )
            index += 1
            now += interval_seconds
        now += gap_seconds
    return requests


def run_layout(layout: Layout, requests: Sequence[Request],
               horizon: Optional[float] = None) -> LayoutResult:
    """Replay one request stream against one layout."""
    simulators: Dict[str, EndpointSimulator] = {
        endpoint.name: EndpointSimulator(endpoint) for endpoint in layout.endpoints
    }
    completions: List[Completion] = []
    for request in sorted(requests, key=lambda r: r.arrived_at):
        endpoint = layout.endpoint_for(request.adapter)
        completions.append(simulators[endpoint.name].submit(request))
    if horizon is None:
        arrival_end = max((r.arrived_at for r in requests), default=0.0)
        finish_end = max((c.finished_at for c in completions), default=0.0)
        horizon = max(arrival_end, finish_end)
    return LayoutResult(
        layout=layout.name,
        completions=completions,
        billed_seconds=sum(sim.billed_seconds(horizon) for sim in simulators.values()),
        peak_workers=sum(sim.peak_workers for sim in simulators.values()),
        cold_starts=sum(sim.cold_starts for sim in simulators.values()),
        horizon=horizon,
    )
