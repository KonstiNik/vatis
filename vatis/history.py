"""Offline history configuration for Analyzer. See docs/SPEC.md."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vatis.core.history import (
    HistoryMeasurements,
    HistoryResult,
    Measurement,
    Probe,
    Schedule,
    coverage,
)
from vatis.core.update_response import DecayProducts

if TYPE_CHECKING:
    from vatis.models.hf import ModelBundle
    from vatis.models.local_bundle import LocalBundleCheckpoint, LocalBundleSource

__all__ = [
    "DecayProducts",
    "HistoryKernel",
    "HistoryMeasurements",
    "HistoryResult",
    "Measurement",
    "Probe",
    "Schedule",
]

DECAY_OBSERVABLES = (
    "decay_size",
    "decay_size_ratio",
    "history_energy_wd",
    "history_pos_self_wd",
    "decay_response",
    "decay_pos_cross",
    "history_response_wd",
    "history_pos_cross_wd",
)

HISTORY_OBSERVABLES = (
    "history_energy",
    "history_response",
    "history_gain",
    "history_loss_size",
    "history_net_size_P",
    "history_pos_self",
    "history_pos_cross",
    "history_grad_sq_P",
    "history_coherence",
)


@dataclass(frozen=True)
class HistoryKernel:
    """Choose one history normalization and optionally collect extra fresh batches.

    For full or partial history, pass the target's LocalBundleSource as source.
    Previous counts earlier checkpoints, capped at the start of the run. For
    current or partial history select tail='repeat' or 'unclipped'. Partial
    history repeats lag zero only over the omitted mass. Partial
    history can also use tail='frozen'. Fresh batches follow eval_batches'
    format but play no role in the target step or cross pairs.

    include_weight_decay adds a single decoupled decay row to the virtual
    batch after the momentum update. Data-only measurements stay available.
    """

    method: str
    source: LocalBundleSource | None = None
    previous: int | None = None
    tail: str | None = None
    fresh_batches: dict[str, Any] = field(default_factory=dict)
    coherence: bool = False
    verify_clip_rtol: float | None = None
    include_weight_decay: bool = False

    def __post_init__(self) -> None:
        coverage(self.method, self.previous, self.tail, 0)
        if self.verify_clip_rtol is not None and not 0 <= self.verify_clip_rtol < 1:
            raise ValueError("verify_clip_rtol must be in [0, 1)")
        if any(not isinstance(k, str) or not k for k in self.fresh_batches):
            raise ValueError("fresh batches need non-empty string IDs")

    @property
    def label(self) -> str:
        """Policy key for rows and scalar logging sinks."""
        if self.method == "partial":
            return f"partial[{self.previous}]:{self.tail}"
        if self.method == "current":
            return f"current:{self.tail}"
        return self.method

    def preflight(
        self,
        schedule: Schedule,
        target: LocalBundleCheckpoint,
        bundle: ModelBundle,
        *,
        clipping: bool,
    ) -> tuple[float | None, list[tuple[LocalBundleCheckpoint, float | None]]]:
        """Validate files and metadata up front. Handles have no lag tensors yet."""
        assert self.source is not None
        previous = coverage(self.method, self.previous, self.tail, schedule.last_lag)
        recorded = self.source.validate_history_step(
            target, momentum=schedule.momentum, clipping=clipping, model=bundle
        )
        lags = []
        for lag in range(1, previous + 1):
            checkpoint = self.source.history_lag(schedule.step - lag)
            factor = self.source.validate_history_step(
                checkpoint, momentum=schedule.momentum, clipping=clipping
            )
            lags.append((checkpoint, factor))
        return recorded, lags

    def check_clip(self, step: int, recorded: float | None, replayed: float | None) -> None:
        """Always retain both measurements. Strict verification is opt-in."""
        if recorded is None or replayed is None:
            return
        tolerance = self.verify_clip_rtol
        if not math.isclose(recorded, replayed, rel_tol=1e-4 if tolerance is None else tolerance):
            message = f"recorded clip_factor {recorded} disagrees with gradient replay {replayed} at step {step}"
            if tolerance is not None:
                raise ValueError(message)
            warnings.warn(message, UserWarning, stacklevel=3)
