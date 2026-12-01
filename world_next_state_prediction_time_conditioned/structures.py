"""Shared observation and state containers, independent of data loading."""
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple
import math

from torch import Tensor


@dataclass(frozen=True)
class Observation:
    """One real measurement. Times are hours from the trajectory origin."""
    value: Tensor
    collected_at: float
    available_at: float
    uid: str
    valid: Optional[Tensor] = None
    feature_valid: Optional[Tensor] = None

    def to(self, device, non_blocking=False):
        value = self.value.to(device, non_blocking=non_blocking)
        valid = None if self.valid is None else self.valid.to(device, non_blocking=non_blocking)
        feature_valid = (None if self.feature_valid is None else
                         self.feature_valid.to(device, non_blocking=non_blocking))
        if value is self.value and valid is self.valid and feature_valid is self.feature_valid:
            return self
        return replace(self, value=value, valid=valid, feature_valid=feature_valid)

    def pin_memory(self):
        return replace(self, value=self.value.pin_memory(),
                       valid=None if self.valid is None else self.valid.pin_memory(),
                       feature_valid=None if self.feature_valid is None else self.feature_valid.pin_memory())


@dataclass(frozen=True)
class Event:
    time: float
    observations: Dict[str, Tuple[Observation, ...]] = field(default_factory=dict)

    def subset(self, modalities):
        return Event(self.time, {m: self.observations[m] for m in modalities if m in self.observations})

    def to(self, device, non_blocking=False):
        observations = {m: tuple(o.to(device, non_blocking=non_blocking) for o in obs)
                        for m, obs in self.observations.items()}
        if all(a is b for m, obs in observations.items() for a, b in zip(obs, self.observations[m])):
            return self
        return Event(self.time, observations)

    def pin_memory(self):
        return Event(self.time, {m: tuple(o.pin_memory() for o in obs) for m, obs in self.observations.items()})


@dataclass(frozen=True)
class Trajectory:
    patient_id: str
    stay_id: str
    events: Tuple[Event, ...]
    label: Optional[float] = None
    cutoff: Optional[float] = None
    label_time: Optional[float] = None  # Hours from the last observation to the label.

    def __post_init__(self):
        times = [e.time for e in self.events]
        if not times or any(not math.isfinite(t) for t in times) or any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("Events must be nonempty, grouped and strictly ordered by availability")
        if times[0] < 0 or (self.cutoff is not None and
                           (not math.isfinite(self.cutoff) or times[-1] > self.cutoff + 1e-6)):
            raise ValueError("Event outside trajectory window")
        # The IHM readout is defined at cutoff, including manually constructed
        # trajectories that did not come through the schema-2 adapter.
        if self.cutoff is not None and times[-1] < self.cutoff:
            object.__setattr__(self, "events", (*self.events, Event(self.cutoff)))

    def to(self, device, non_blocking=False):
        return replace(self, events=tuple(e.to(device, non_blocking=non_blocking) for e in self.events))

    def pin_memory(self):
        return replace(self, events=tuple(e.pin_memory() for e in self.events))


@dataclass(frozen=True)
class WorldState:
    """One patient's belief and separate real-evidence provenance; tensors [1,K,D]."""
    patient: Tensor
    modalities: Dict[str, Tensor]
    time: float
    last_real: Dict[str, Optional[Tensor]]
    last_collected: Dict[str, Optional[float]]
    last_available: Dict[str, Optional[float]]
    seen_ids: frozenset = frozenset()
    last_arrival: Dict[str, Optional[float]] = field(default_factory=dict)
    observed_now: frozenset = frozenset()
    belief_source: Dict[str, str] = field(default_factory=dict)

    def detach(self):
        return replace(self, patient=self.patient.detach(),
                       modalities={m: z.detach() for m, z in self.modalities.items()},
                       last_real={m: None if z is None else z.detach() for m, z in self.last_real.items()})


@dataclass
class StepOutput:
    prior: WorldState
    posterior: WorldState
    encoded: Dict[str, Tensor]
    auxiliary: List[dict]
