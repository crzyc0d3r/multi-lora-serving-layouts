"""The four ways to put a catalogue of fine-tunes behind an API.

They differ on four axes, and picking between them is mostly a question of how
big and how volatile the catalogue is:

1. **Merged, one endpoint per variant.** The adapter becomes part of a complete
   copy of the base model. Simple, and the right answer when variants need
   different base models, different GPUs, or complete isolation. Otherwise it
   duplicates both memory and workers.
2. **Unmerged, registered at startup.** One base model is shared and every
   adapter loads when the worker starts. Works when the catalogue is small and
   rarely changes.
3. **Unmerged, resolved at request time.** The engine fetches an adapter the
   first time a request needs it. This is what a catalogue of hundreds of
   customer adapters needs, where only a few are active at any moment. The cost
   is a slower first request per adapter.
4. **Hosted per tenant.** A provider stores the adapters and serves them behind
   an API, usually priced per token rather than per GPU hour. Nothing to deploy,
   but the provider controls the layout and limits what you can measure or tune.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class Technique:
    """One serving layout and its operational consequences."""

    key: str
    title: str
    shares_base_model: bool
    loads_adapters_at_startup: bool
    worker_pool_is_shared: bool
    first_request_penalty: bool
    self_hosted: bool
    good_when: str
    watch_out_for: str

    def marginal_unit(self) -> str:
        """What adding one more fine-tune costs."""
        if not self.self_hosted:
            return "another entry in the provider's catalogue"
        if self.shares_base_model:
            return "one adapter"
        return "another complete copy of the base model, plus its own worker pool"


MERGED_PER_ENDPOINT = Technique(
    key="merged",
    title="Merged, one endpoint per variant",
    shares_base_model=False,
    loads_adapters_at_startup=False,
    worker_pool_is_shared=False,
    first_request_penalty=False,
    self_hosted=True,
    good_when="variants need different base models, different GPUs, or complete isolation",
    watch_out_for="memory and workers are duplicated once per fine-tune",
)

SHARED_STARTUP = Technique(
    key="startup",
    title="Unmerged, registered at startup",
    shares_base_model=True,
    loads_adapters_at_startup=True,
    worker_pool_is_shared=True,
    first_request_penalty=False,
    self_hosted=True,
    good_when="the catalogue is small and rarely changes",
    watch_out_for="every adapter must come from the same base model and all of them "
                  "occupy GPU memory whether or not they are used",
)

SHARED_ON_DEMAND = Technique(
    key="on-demand",
    title="Unmerged, resolved at request time",
    shares_base_model=True,
    loads_adapters_at_startup=False,
    worker_pool_is_shared=True,
    first_request_penalty=True,
    self_hosted=True,
    good_when="the catalogue is large or changes often, and only a few adapters are hot",
    watch_out_for="the first request for an unloaded adapter waits for it to be fetched",
)

HOSTED = Technique(
    key="hosted",
    title="Hosted per tenant",
    shares_base_model=True,
    loads_adapters_at_startup=False,
    worker_pool_is_shared=True,
    first_request_penalty=True,
    self_hosted=False,
    good_when="you do not want to run GPUs at all",
    watch_out_for="the provider controls the layout, so most of this repository "
                  "does not apply",
)

ALL_TECHNIQUES: List[Technique] = [
    MERGED_PER_ENDPOINT,
    SHARED_STARTUP,
    SHARED_ON_DEMAND,
    HOSTED,
]


def by_key(key: str) -> Technique:
    for technique in ALL_TECHNIQUES:
        if technique.key == key:
            return technique
    raise KeyError(f"unknown technique {key!r}; expected one of "
                   f"{[t.key for t in ALL_TECHNIQUES]}")


def workers_needed(technique: Technique, variants: int, concurrent_requests: int) -> int:
    """Minimum warm workers to answer traffic immediately.

    With separate endpoints an idle worker holding one variant cannot help a
    request for another, so the floor grows with the catalogue. With a shared
    pool it grows with traffic instead.
    """
    if variants <= 0:
        return 0
    if technique.worker_pool_is_shared:
        return max(1, concurrent_requests)
    return variants * max(1, concurrent_requests // max(1, variants))
