"""Plain Hutchinson chi_net estimator.

For each micro-batch, draw ``n_hutchinson`` Rademacher (or Gaussian) probe
vectors of the same shape as the model output, then accumulate
``||grad_theta (out * v).sum()||^2`` and divide by ``n_hutchinson``. The result
is an unbiased estimate of ``Tr(M_b) = ||J_b||_F^2`` per micro-batch, summed
over the (sub-)batch.

It applies to every model and is the default at every batch size.

Preconditioned observables
==========================

``Tr(J P J^T) = E_z ||P^{1/2} (J^T z)||^2`` for the same probes ``z``
(``docs/SPEC.md`` §"Optimizer-aware measurement"), so the P estimate needs **no extra
backward**: the accumulator simply reduces the very same gradient tuple with the
elementwise weight ``P`` applied. Raw and P are therefore computed in one pass
and share every probe, and the raw value is bit-identical to a run without a
preconditioner.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from vatis.core.chi_net.base import (
    ChiNetEstimator,
    ChiNetResult,
    ForwardFn,
    LossFn,
    ProbeSpread,
    ValidMaskFn,
)
from vatis.core.preconditioner import Preconditioner, weighted_sum_sq_grads
from vatis.core.probes import ProbeDistribution, make_probe, mask_probe
from vatis.data.collate import iter_micro_batches


class _WeightedTrace:
    """One diagonal reduction of the shared probe gradients, including its spread."""

    def __init__(self, p: Preconditioner, params: list[nn.Parameter], device: torch.device):
        self.views = p.to(device=device).parameter_views(params)
        self.total = torch.zeros((), dtype=torch.float64, device=device)
        self.capped = torch.zeros_like(self.total) if p.ceiling is not None else None
        self.floor = p.capped_weight_floor if p.capped_fraction() else None
        self.variance = torch.zeros_like(self.total)
        self.capped_variance = torch.zeros_like(self.total)

    def start_micro(self) -> None:
        self.spread = ProbeSpread(self.total.device)
        self.capped_spread = ProbeSpread(self.total.device)

    def add(self, grads: tuple[torch.Tensor | None, ...]) -> None:
        device = self.total.device
        q = weighted_sum_sq_grads(grads, self.views, device=device)
        self.total += q
        self.spread.add(q)
        if self.capped is not None and self.floor is not None:
            c = weighted_sum_sq_grads(grads, self.views, device=device, min_weight=self.floor)
            self.capped += c
            self.capped_spread.add(c)

    def finish_micro(self) -> None:
        self.variance = self.spread.add_variance_of_mean_to(self.variance)
        self.capped_variance = self.capped_spread.add_variance_of_mean_to(self.capped_variance)


class HutchinsonEstimator(ChiNetEstimator):
    """Plain Hutchinson trace estimator. The default; applies to every model.

    Args:
        n_hutchinson: number of probe vectors per micro-batch.
        distribution: ``"rademacher"`` (default) or ``"gaussian"``.
    """

    name = "hutchinson"

    def __init__(
        self,
        *,
        n_hutchinson: int = 32,
        distribution: ProbeDistribution = "rademacher",
    ) -> None:
        if n_hutchinson < 1:
            raise ValueError(f"n_hutchinson must be >= 1, got {n_hutchinson}")
        self.n_hutchinson = n_hutchinson
        self.distribution: ProbeDistribution = distribution

    def compute(
        self,
        model: nn.Module,
        batch: Any,
        forward_fn: ForwardFn,
        *,
        loss_fn: LossFn,  # noqa: ARG002 — accepted for ABC compatibility
        valid_mask_fn: ValidMaskFn,
        params: list[torch.nn.Parameter],
        micro_batch_size: int,
        generator: torch.Generator | None = None,
        preconditioner: Preconditioner | None = None,
    ) -> ChiNetResult:
        return self.compute_many(
            model,
            batch,
            forward_fn,
            valid_mask_fn=valid_mask_fn,
            params=params,
            micro_batch_size=micro_batch_size,
            generator=generator,
            preconditioners=[preconditioner],
        )[0]

    def compute_many(
        self,
        model: nn.Module,
        batch: Any,
        forward_fn: ForwardFn,
        *,
        valid_mask_fn: ValidMaskFn,
        params: list[torch.nn.Parameter],
        micro_batch_size: int,
        generator: torch.Generator | None,
        preconditioners: list[Preconditioner | None],
        output_dtype: torch.dtype = torch.float32,
    ) -> list[ChiNetResult]:
        """One result per requested P, sharing the raw estimate and all VJPs."""
        device = next(model.parameters()).device
        chi_net_acc = torch.zeros((), dtype=torch.float64, device=device)
        weights = [
            None if p is None else _WeightedTrace(p, params, device) for p in preconditioners
        ]
        active = [w for w in weights if w is not None]
        n_valid_total = 0
        n_backwards = 0
        # Estimated variance of each returned number under the probe draw: the
        # micro-batches are probed independently, so the variances of their
        # means add (see ``ChiNetResult.chi_net_var``). Left at ``None`` when one
        # probe per micro-batch leaves no spread to measure.
        estimate_var = self.n_hutchinson >= 2
        var_acc = torch.zeros((), dtype=torch.float64, device=device)

        # We loop over micro-batches; for each, draw n_hutchinson independent
        # probes. Each probe costs one backward through theta.
        for _start, _stop, micro in iter_micro_batches(batch, micro_batch_size):
            spread = ProbeSpread(device)
            for w in active:
                w.start_micro()
            # Forward once per probe (cannot reuse the graph because we want
            # independent random projections — and PyTorch builds a fresh
            # graph each forward anyway).
            for _ in range(self.n_hutchinson):
                logits = forward_fn(model, micro)
                vmask = valid_mask_fn(micro, logits)

                probe = make_probe(
                    tuple(logits.shape),
                    distribution=self.distribution,
                    device=logits.device,
                    dtype=torch.float32,
                    generator=generator,
                )
                probe = mask_probe(probe, vmask)
                # Cast probe to forward dtype before multiplying so the
                # backward graph stays in forward dtype.
                projected = (logits * probe.to(dtype=logits.dtype)).sum()

                grads = torch.autograd.grad(
                    projected,
                    params,
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True,
                )
                n_backwards += 1
                grad_sq = torch.zeros((), dtype=torch.float64, device=device)
                for g in grads:
                    if g is None:
                        continue
                    grad_sq = grad_sq + (g.to(dtype=torch.float64) ** 2).sum()
                chi_net_acc = chi_net_acc + grad_sq
                spread.add(grad_sq)
                for w in active:
                    w.add(grads)

                # Tally valid tokens once per probe? No — once per
                # micro-batch. Use the first probe of the micro-batch.
                if _ == 0:
                    if vmask is None:
                        # All output positions count: numel of logits / V.
                        n_valid_total += int(torch.tensor(logits.shape[:-1]).prod().item())
                    else:
                        n_valid_total += int(vmask.sum().item())

            # This micro-batch's contribution to the variances. A spread that
            # recorded nothing (no P; no entry at the ceiling, where the capped
            # part is exactly zero for every probe) adds zero.
            var_acc = spread.add_variance_of_mean_to(var_acc)
            for w in active:
                w.finish_micro()

        n = self.n_hutchinson
        chi_net = (chi_net_acc / n).to(output_dtype)
        return [
            ChiNetResult(
                chi_net=chi_net,
                n_backwards=n_backwards,
                n_valid_tokens=n_valid_total,
                extras={"n_hutchinson": n, "distribution": self.distribution},
                chi_net_p=None if w is None else (w.total / n).to(output_dtype),
                chi_net_p_capped=None
                if w is None or w.capped is None
                else (w.capped / n).to(output_dtype),
                chi_net_var=var_acc if estimate_var else None,
                chi_net_p_var=w.variance if estimate_var and w is not None else None,
                chi_net_p_capped_var=w.capped_variance
                if estimate_var and w is not None and w.capped is not None
                else None,
            )
            for w in weights
        ]
