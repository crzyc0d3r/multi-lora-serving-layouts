"""What each serving layout actually puts into GPU memory.

A LoRA fine-tune is small until you merge it. The adapter is a few tens of
megabytes of task-specific weights; merging folds those updates into the base
model and produces another complete copy of it. That single decision is the
difference between a catalogue that fits on one card and one that does not.

The numbers below default to a 7B model at bf16, which is the example this
project is built around, but every function takes a :class:`ModelSpec` so the
same arithmetic works for whatever you serve.
"""

from __future__ import annotations

from dataclasses import dataclass

MB_PER_GB = 1024.0


@dataclass(frozen=True)
class ModelSpec:
    """Sizes for one model family and the GPU it is served on."""

    name: str = "7B bf16"
    base_gb: float = 15.2
    """One complete copy of the base model."""

    adapter_mb: float = 40.0
    """One LoRA adapter. Rank and target-module count drive this number."""

    gpu_gb: float = 80.0
    """Total memory on the card."""

    def adapter_gb(self) -> float:
        return self.adapter_mb / MB_PER_GB


def merged_footprint_gb(spec: ModelSpec, variants: int) -> float:
    """Merged layout: every variant is a complete model."""
    if variants < 0:
        raise ValueError("variants must not be negative")
    return variants * spec.base_gb


def shared_footprint_gb(spec: ModelSpec, variants: int) -> float:
    """Shared-base layout: one base model plus a stack of adapters."""
    if variants < 0:
        raise ValueError("variants must not be negative")
    if variants == 0:
        return 0.0
    return spec.base_gb + variants * spec.adapter_gb()


def kv_cache_headroom_gb(spec: ModelSpec, variants: int, merged: bool = False) -> float:
    """Memory left for KV cache once the weights are resident.

    A negative result means the catalogue does not fit on one card at all.
    """
    used = merged_footprint_gb(spec, variants) if merged else shared_footprint_gb(spec, variants)
    return spec.gpu_gb - used


def variants_per_gpu(spec: ModelSpec, reserve_gb: float = 0.0, merged: bool = False) -> int:
    """How many variants fit on one card, keeping ``reserve_gb`` for KV cache."""
    budget = spec.gpu_gb - reserve_gb
    if budget <= 0:
        return 0
    if merged:
        return int(budget // spec.base_gb)
    if budget <= spec.base_gb:
        return 0
    return int((budget - spec.base_gb) // spec.adapter_gb())


def marginal_cost_gb(spec: ModelSpec, merged: bool = False) -> float:
    """What adding one more fine-tune costs in memory.

    This is the whole argument in one number: another complete model, or another
    adapter.
    """
    return spec.base_gb if merged else spec.adapter_gb()


def comparison_rows(spec: ModelSpec, counts=(1, 3, 10, 50, 100)):
    """Rows of ``(variants, merged_gb, shared_gb, shared_headroom_gb)``."""
    rows = []
    for n in counts:
        rows.append((
            n,
            merged_footprint_gb(spec, n),
            shared_footprint_gb(spec, n),
            kv_cache_headroom_gb(spec, n),
        ))
    return rows
