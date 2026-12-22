"""Scalar reduction for the virtual batch of a momentum update.

All traces and gradient products are measured under a single target P.
No sample-count normalization is applied to individual self factors here.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

from vatis.core.update_response import (
    ADAM_FAMILY,
    SGD_FAMILY,
    AdamHyper,
    DecayProducts,
    OptimizerUpdate,
    SGDHyper,
)


@dataclass(frozen=True)
class Schedule:
    """Constant coefficient and pre-step index, with a zero initial buffer."""

    family: str
    step: int
    momentum: float

    def __post_init__(self) -> None:
        if self.family not in (ADAM_FAMILY, SGD_FAMILY):
            raise ValueError("history requires Adam or SGD")
        if type(self.step) is not int or self.step < 0:
            raise ValueError("history requires a nonnegative integer pre-step index")
        if not 0 <= self.momentum <= 1 or (self.family == ADAM_FAMILY and self.momentum == 1):
            raise ValueError("expected SGD momentum in [0, 1] or Adam beta1 in [0, 1)")

    @classmethod
    def from_update(
        cls, update: OptimizerUpdate, *, include_weight_decay: bool = False
    ) -> Schedule:
        update.step_descriptor()
        if include_weight_decay and any(h.weight_decay < 0 for h in update.hypers):
            raise ValueError("history requires nonnegative weight decay")
        t = update.checkpoint_step
        if update.family == ADAM_FAMILY:
            if t is not None and t != update.step:
                raise ValueError("history requires aligned Adam and checkpoint steps")
            t = update.step
        if t is None:
            raise ValueError("history requires checkpoint_step for SGD")
        coeffs = set()
        for h in update.hypers:
            if isinstance(h, SGDHyper) and (h.nesterov or h.dampening):
                raise ValueError("history excludes dampening and Nesterov momentum")
            coeffs.add(h.beta1 if isinstance(h, AdamHyper) else h.momentum)
        if len(coeffs) != 1:
            raise ValueError("history requires one shared first-moment coefficient")
        schedule = cls(update.family, t, coeffs.pop())
        first = update.first_moment
        if schedule.momentum:
            if t > 0 and (first is None or any(x is None for x in first)):
                raise ValueError("missing momentum buffers after initialization")
            if t == 0:
                for moment in (first, update.second_moment):
                    if moment is not None and any(
                        x is not None and bool(x.count_nonzero()) for x in moment
                    ):
                        raise ValueError("history requires zero initial moments")
        return schedule

    @property
    def last_lag(self) -> int:
        return self.step if self.momentum else 0

    def _series(self, count: int) -> float:
        if self.momentum == 1:
            return float(count)
        if not self.momentum:
            return float(count > 0)
        return -math.expm1(count * math.log(self.momentum)) / (1 - self.momentum)

    @property
    def w0(self) -> float:
        return 1 / self._series(self.step + 1) if self.family == ADAM_FAMILY else 1.0

    def mass(self, start: int, count: int) -> float:
        """Base mass in a contiguous lag range, stable even for tiny missing tails."""
        return self.w0 * self.momentum**start * self._series(count)


def coverage(method: str, previous: int | None, tail: str | None, last_lag: int) -> int:
    """Return the number of earlier states needed, excluding the target."""
    if method not in ("full", "partial", "current", "frozen"):
        raise ValueError(f"unknown history method {method!r}")
    if method == "partial":
        if type(previous) is not int or previous < 0:
            raise ValueError("partial history requires previous >= 0")
    elif previous is not None:
        raise ValueError("only partial history takes previous")
    if method in ("partial", "current"):
        options = (
            ("repeat", "unclipped", "frozen") if method == "partial" else ("repeat", "unclipped")
        )
        if tail not in options:
            raise ValueError(f"{method} history needs an explicit tail in {options}")
    elif tail is not None:
        raise ValueError(f"{method} history takes no tail policy")
    return last_lag if method == "full" else min(previous or 0, last_lag)


@dataclass(frozen=True)
class Measurement:
    """Self factors for one source batch, measured under the target metric."""

    step: int | None  # None only for fresh batches
    batch: str
    n_valid: int
    clip: float
    loss_size: float
    net_size_P: float
    grad_sq_P: float | None = None
    trace_stderr: float | None = None
    seed: int | None = None
    clip_source: str | None = None
    recorded_clip: float | None = None
    replayed_clip: float | None = None

    def __post_init__(self) -> None:
        if self.step is not None and (type(self.step) is not int or self.step < 0):
            raise ValueError("invalid source step")
        if not self.batch or type(self.n_valid) is not int or self.n_valid < 1:
            raise ValueError("a named batch with valid outputs is required")
        for clip in (self.clip, self.recorded_clip, self.replayed_clip):
            if clip is not None and not 0 < clip <= 1:
                raise ValueError("clip must be in (0, 1]")
        for x in (self.loss_size, self.net_size_P, self.grad_sq_P, self.trace_stderr):
            if x is not None and (x < 0 or not math.isfinite(x)):
                raise ValueError("expected finite nonnegative self factors")


@dataclass(frozen=True)
class Probe:
    """A target evaluation batch. Its gradient enters D without clipping."""

    n_valid: int
    loss_size: float
    net_size_P: float
    response: float  # g_B.T P h
    trace_stderr: float | None = None
    seed: int | None = None


@dataclass(frozen=True)
class HistoryResult:
    """Step values and per-probe positions, with provenance of the reduction."""

    values: dict[str, float]
    cross: dict[str, float]
    undefined: dict[str, str]
    metadata: dict[str, object]
    cross_wd: dict[str, float] = field(default_factory=dict)
    decay_cross: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class HistoryMeasurements:
    """Reusable scalar table for one target. Observed lags start at zero."""

    checkpoint_id: str
    metric: str
    schedule: Schedule
    energy: float  # h.T P h
    probes: dict[str, Probe]
    observed: tuple[Measurement, ...]
    fresh: tuple[Measurement, ...] = ()
    provenance: dict[str, object] | None = None
    decay: DecayProducts | None = None

    def __post_init__(self) -> None:
        if not self.observed or len(self.observed) > self.schedule.last_lag + 1:
            raise ValueError("expected history starting with lag zero")
        for lag, item in enumerate(self.observed):
            if item.step != self.schedule.step - lag:
                raise ValueError(f"missing or out-of-order history at lag {lag}")
        if any(x.step is not None for x in self.fresh) or len({x.batch for x in self.fresh}) != len(
            self.fresh
        ):
            raise ValueError("fresh batches need distinct IDs and no source step")
        if not math.isfinite(self.energy) or self.energy < 0:
            raise ValueError("expected finite nonnegative energy")
        if self.decay is not None:
            if self.decay.response.keys() != self.probes.keys():
                raise ValueError("decay responses must cover exactly the history probes")
            if self.schedule.family == SGD_FAMILY and self.decay.q:
                raise ValueError("SGD does not support decoupled weight decay")
            if self.decay.q == 0 and (
                self.decay.full_energy != self.energy
                or any(self.decay.response.values())
                or any(self.decay.full_response[k] != p.response for k, p in self.probes.items())
            ):
                raise ValueError("zero decay must preserve the data products")
        for p in self.probes.values():
            if (
                (
                    p.trace_stderr is not None
                    and (not math.isfinite(p.trace_stderr) or p.trace_stderr < 0)
                )
                or type(p.n_valid) is not int
                or p.n_valid <= 0
                or not math.isfinite(p.response)
                or not all(math.isfinite(x) and x >= 0 for x in (p.loss_size, p.net_size_P))
            ):
                raise ValueError("invalid probe factors")

    def to_json(self) -> str:
        data = asdict(self)
        if self.decay is None:
            del data["decay"]
        return json.dumps(data, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_json(cls, data: str) -> HistoryMeasurements:
        raw = json.loads(data)
        raw["schedule"] = Schedule(**raw["schedule"])
        if raw.get("decay") is not None:
            raw["decay"] = DecayProducts(**raw["decay"])
        raw["probes"] = {k: Probe(**v) for k, v in raw["probes"].items()}
        for name in ("observed", "fresh"):
            raw[name] = tuple(Measurement(**v) for v in raw[name])
        return cls(**raw)

    def reduce(
        self,
        method: str,
        *,
        previous: int | None = None,
        tail: str | None = None,
        fresh_ids: Sequence[str] | None = None,
    ) -> HistoryResult:
        """Keep the entire data moment. Estimate only the missing base mass."""
        s = self.schedule
        count = 1 + coverage(method, previous, tail, s.last_lag)
        if len(self.observed) < count:
            raise ValueError(f"missing history at lag {len(self.observed)}")
        observed = self.observed[:count]
        missing = s.last_lag + 1 - count
        policy = "frozen" if method == "frozen" else tail
        pool: Sequence[Measurement] = ()
        if fresh_ids is not None and policy != "frozen":
            raise ValueError("fresh_ids requires a frozen tail")
        if missing and policy == "frozen":
            pool = self.fresh
            if fresh_ids is not None:
                ids = set(fresh_ids)
                pool = [x for x in pool if x.batch in ids]
                if len(pool) != len(fresh_ids) or len(pool) != len(ids):
                    raise ValueError("unknown or duplicate fresh IDs")
            if not pool:
                raise ValueError("frozen tail needs fresh batches")
        elif missing:
            pool = observed[:1]
        tail_mass = s.mass(count, missing)
        w0 = s.w0
        weighted = [(w0 * s.momentum**k * x.clip, x) for k, x in enumerate(observed)]
        weighted.extend(
            (tail_mass / len(pool) * (1 if policy == "unclipped" else x.clip), x) for x in pool
        )
        gain = math.fsum(w for w, _ in weighted)
        loss = math.fsum(w * x.loss_size for w, x in weighted)
        net = math.fsum(w * x.net_size_P for w, x in weighted)
        reasons: dict[str, str] = {}

        def ratio(key: str, numerator: float, **factors: float) -> float:
            for name, value in factors.items():
                if value == 0:
                    reasons[key] = "zero_" + name
                    return math.nan
            denominator = math.prod(factors.values())
            if not math.isfinite(denominator) or denominator == 0:
                raise ValueError(f"{key} denominator outside floating-point range")
            return numerator / denominator

        values = {
            "history_energy": self.energy,
            "history_gain": gain,
            "history_loss_size": loss,
            "history_net_size_P": net,
            "history_pos_self": ratio(
                "history_pos_self", self.energy, history_loss=loss, history_trace=net
            ),
        }
        if all(x.grad_sq_P is not None for _, x in weighted):
            r = math.fsum(w * x.grad_sq_P for w, x in weighted if x.grad_sq_P is not None)
            values["history_grad_sq_P"] = r
            values["history_coherence"] = ratio(
                "history_coherence", self.energy, gain=gain, gradient_size=r
            )
        cross = {
            name: ratio(
                f"history_pos_cross/{name}",
                p.response,
                history_loss=math.sqrt(loss),
                history_trace=math.sqrt(net),
                probe_loss_signal=math.sqrt(p.loss_size),
                probe_trace=math.sqrt(p.net_size_P),
            )
            for name, p in self.probes.items()
        }
        metadata: dict[str, object] = {
            "checkpoint_id": self.checkpoint_id,
            "metric": self.metric,
            "method": method,
            "tail": policy,
            "previous": previous,
            "covered_from": observed[-1].step,
            "covered_to": s.step,
            "complete": missing == 0,
            "observed_base_fraction": s.mass(0, count) / s.mass(0, s.last_lag + 1),
            "missing_base_mass": tail_mass,
            "observed_clip_frequency": sum(x.clip < 1 for x in observed) / count,
            "fresh_count": len(pool) if policy == "frozen" else 0,
            "fresh_ids": [x.batch for x in pool] if policy == "frozen" else [],
            "trace_method": (self.provenance or {}).get("trace_method"),
            "schedule": asdict(s),
            "assumptions": "constant momentum, zero initial state, no skipped updates or resets",
        }
        decay = self.decay
        if decay is None:
            return HistoryResult(values, cross, reasons, metadata)

        # The single extra row is balanced against this reduction's L and N.
        # Its minimum joint size is T + q for positive L and N. At q=0
        # omit the row, preserving even the rounding of the data positions.
        metadata["decay_normalization"] = "T+q"
        size = math.sqrt(loss) * math.sqrt(net)
        metadata["decay_row"] = "omitted" if not decay.q else "applied" if size else "undefined"
        total = size + decay.q
        values["decay_size"] = decay.q
        values["history_energy_wd"] = decay.full_energy
        values["decay_size_ratio"] = ratio(
            "decay_size_ratio", decay.q, history_loss=math.sqrt(loss), history_trace=math.sqrt(net)
        )
        if not size or not decay.q:
            values["history_pos_self_wd"] = values["history_pos_self"]
            if "history_pos_self" in reasons:
                reasons["history_pos_self_wd"] = reasons["history_pos_self"]
        else:
            values["history_pos_self_wd"] = ratio(
                "history_pos_self_wd", decay.full_energy, augmented_energy=total * total
            )
        cross_wd = {}
        decay_cross = {}
        for name, p in self.probes.items():
            probe_size = dict(
                probe_loss_signal=math.sqrt(p.loss_size), probe_trace=math.sqrt(p.net_size_P)
            )
            decay_cross[name] = ratio(
                f"decay_pos_cross/{name}", decay.response[name], decay_size=decay.q, **probe_size
            )
            key = f"history_pos_cross_wd/{name}"
            if not size or not decay.q:
                cross_wd[name] = cross[name]
                if f"history_pos_cross/{name}" in reasons:
                    reasons[key] = reasons[f"history_pos_cross/{name}"]
            else:
                cross_wd[name] = ratio(
                    key, decay.full_response[name], augmented_size=total, **probe_size
                )
        return HistoryResult(values, cross, reasons, metadata, cross_wd, decay_cross)
