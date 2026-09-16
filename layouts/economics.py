"""What the layouts cost, in the only terms the invoice uses.

    GPU rate x (request execution hours + startup hours + idle hours)

Request execution should be similar in both layouts, because the models generate
the same tokens. Startup and idle time are what diverge: they are paid once per
endpoint, so three separate endpoints can pay that overhead three times during
the same traffic cycle.

Use your own current GPU rate rather than any number hard-coded here. Rates
depend on GPU type and worker mode, and a stale rate makes the whole comparison
meaningless.
"""

from __future__ import annotations

from dataclasses import dataclass

SECONDS_PER_HOUR = 3600.0
HOURS_PER_MONTH = 730.0


@dataclass(frozen=True)
class GpuRate:
    """Price of one worker-hour. Replace the default with your own."""

    usd_per_hour: float = 0.69
    label: str = "replace with your current rate"

    def cost(self, worker_seconds: float) -> float:
        if worker_seconds < 0:
            raise ValueError("worker seconds must not be negative")
        return self.usd_per_hour * (worker_seconds / SECONDS_PER_HOUR)


def always_on_monthly(rate: GpuRate, endpoints: int, workers_per_endpoint: int = 1) -> float:
    """Cost of keeping a warm floor so every variant answers immediately.

    One shared endpoint needs one warm floor. Separate endpoints need one each if
    every variant has to respond without a cold start.
    """
    if endpoints < 0 or workers_per_endpoint < 0:
        raise ValueError("counts must not be negative")
    return rate.usd_per_hour * HOURS_PER_MONTH * endpoints * workers_per_endpoint


def startup_share(billed_seconds: float, cold_starts: int, cold_start_seconds: float) -> float:
    """Fraction of the bill that went to waking workers up rather than serving."""
    if billed_seconds <= 0:
        return 0.0
    return min(1.0, (cold_starts * cold_start_seconds) / billed_seconds)


def breakeven_variants(base_gb: float, adapter_mb: float, gpu_gb: float) -> int:
    """How many variants a shared base fits where a merged layout fits one.

    Not a cost number, but the one that explains the cost: the merged layout runs
    out of card long before the shared one does.
    """
    if base_gb <= 0 or gpu_gb <= 0:
        raise ValueError("sizes must be positive")
    if gpu_gb <= base_gb:
        return 0
    adapter_gb = adapter_mb / 1024.0
    if adapter_gb <= 0:
        raise ValueError("adapter size must be positive")
    return int((gpu_gb - base_gb) // adapter_gb)
