"""Dense virtual batch, independent scalar examples and offline history IO."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest
import torch

from tests.unit.test_step_alignment import F64, TOL, _dense, _model_and_data, _reference
from tests.unit.test_update_response_bundle import _run, _source, _write
from vatis import Analyzer, analyze
from vatis.core.update_response import AdamHyper, OptimizerUpdate, SGDHyper
from vatis.history import HistoryKernel, HistoryMeasurements, Measurement, Probe, Schedule
from vatis.sinks import ParquetSink, read_results


@pytest.mark.parametrize("adam", [False, True])
def test_virtual_batch_against_dense_spectrum(adam):
    # Different masked Jacobians and valid counts at each step. Independently
    # run the buffer recurrence forward and build the virtual stack backward.
    rng = torch.Generator().manual_seed(7)

    def draw(n, m):
        return torch.randn(n, m, generator=rng, dtype=F64)

    beta = 0.75
    history = []
    second = torch.zeros(5, dtype=F64)
    for i, c in enumerate([0.3, 1.0, 0.9, 0.6]):
        j = draw(i + 2, 5)
        u = draw(1, i + 2).flatten() / (i + 2)
        g = u @ j
        history.append((j, u, g, c))
        v = second
        second = 0.99 * second + 0.01 * (c * g).square()
    p = (second / (1 - 0.99**4)).rsqrt() if adam else torch.ones_like(second)
    family = "adam" if adam else "sgd"
    t = 3
    schedule = Schedule(family, t, beta)
    first = torch.zeros_like(p)
    observed = []
    stack = []
    signals = []
    gain = 0.0
    gradient_size = 0.0
    for i, (j, u, g, c) in enumerate(history):
        if i == t:
            before = first.clone()
        first = beta * first + c * g * (1 - beta if adam else 1)
        w = c * beta ** (t - i)
        if adam:
            w *= (1 - beta) / (1 - beta ** (t + 1))
        gain += w
        gradient_size += w * float((p * g) @ g)
        stack.append(j * math.sqrt(w))
        signals.append(u * math.sqrt(w))
        observed.append(
            Measurement(
                i, "T", i + 2, c, float(u @ u), float((j.square() * p).sum()), float((p * g) @ g)
            )
        )
    if adam:
        first /= 1 - beta ** (t + 1)
    js = torch.cat(stack)
    us = torch.cat(signals)
    torch.testing.assert_close(us @ js, first)
    kernel = (js * p) @ js.T
    eigenvalues, eigenvectors = torch.linalg.eigh(kernel)
    spectral = (eigenvalues @ (eigenvectors.T @ us).square()) / eigenvalues.sum() / (us @ us)
    # Zero learning rate must preserve the direction.
    h = AdamHyper(0, beta, 0.99, 0) if adam else SGDHyper(0, beta)
    rule = OptimizerUpdate(
        family,
        [h],
        t if adam else 0,
        [before],
        [v] if adam else None,
        checkpoint_step=t,
        clip_grad_norm=float(c * (g.norm() + 1.0e-6)),
    )
    params = [torch.zeros_like(p)]
    geom = rule.prepare_step(g, params)
    torch.testing.assert_close(geom.preconditioner.diag, p)
    jb, ub = draw(4, 5), draw(1, 4).flatten()
    energy, dots = rule.history_products(g, {"B": ub @ jb}, params, geom)
    probe = Probe(4, float(ub @ ub), float(((jb * p) @ jb.T).trace()), dots["B"])
    table = HistoryMeasurements(
        "target", family, schedule, energy, {"B": probe}, tuple(reversed(observed))
    )
    result = table.reduce("full")
    assert result.values == pytest.approx(
        {
            "history_energy": float(us @ kernel @ us),
            "history_net_size_P": float(kernel.trace()),
            "history_pos_self": float(spectral),
            "history_loss_size": float(us @ us),
            "history_gain": gain,
            "history_grad_sq_P": gradient_size,
            "history_coherence": float(us @ kernel @ us) / (gain * gradient_size),
        },
        **TOL,
    )
    cross = (ub @ ((jb * p) @ js.T) @ us) / math.sqrt(
        probe.net_size_P * probe.loss_size * float(kernel.trace() * (us @ us))
    )
    assert result.cross["B"] == pytest.approx(float(cross), **TOL)
    assert 0 <= spectral <= 1 and abs(cross) <= 1 and 0 <= result.values["history_coherence"] <= 1


def test_tail_policy_and_coverage():
    now = Measurement(2, "T", 2, 0.5, 2, 6, 3)
    old = Measurement(1, "T", 3, 0.75, 12, 4, 8)
    oldest = Measurement(0, "T", 6, 1, 100, 200, 30)
    a = Measurement(None, "a", 7, 0.25, 12, 7, 9)
    b = Measurement(None, "b", 8, 1, 2, 3, 1)
    table = HistoryMeasurements(
        "t",
        "sgd_step",
        Schedule("sgd", 2, 0.5),
        1.0,
        {"B": Probe(1, 1, 1, -1.0)},
        (now, old, oldest),
        (a, b),
    )
    full = table.reduce("full")
    current = table.reduce("current", tail="repeat")
    assert current.values["history_loss_size"] == 1.75
    assert current.values["history_pos_self"] > 100 * full.values["history_pos_self"]
    assert table.reduce("current", tail="unclipped").values["history_loss_size"] == 2.5
    identical = replace(table, observed=tuple(replace(now, step=s) for s in (2, 1, 0)))
    assert identical.reduce("full").values == current.values
    part = table.reduce("partial", previous=1, tail="frozen")
    assert part.values["history_loss_size"] == 1 + 0.5 * 0.75 * 12 + 0.25 * (0.25 * 12 + 2) / 2
    assert part.metadata["observed_base_fraction"] == pytest.approx(1.5 / 1.75)
    assert part.metadata["missing_base_mass"] == 0.25
    assert part.metadata["fresh_count"] == 2 and part.metadata["complete"] is False
    assert (
        table.reduce("partial", previous=0, tail="frozen").values == table.reduce("frozen").values
    )
    assert table.reduce("partial", previous=2, tail="frozen").values == full.values
    assert table.reduce("frozen", fresh_ids=["a"]).values["history_gain"] == 0.5 + 0.75 * 0.25
    for bad in ([now, oldest], [old, now], [now, now]):
        with pytest.raises(ValueError, match="order"):
            replace(table, observed=tuple(bad))
    with pytest.raises(ValueError, match="missing history"):
        replace(table, observed=(now,)).reduce("full")
    with pytest.raises(ValueError, match="fresh batches"):
        replace(table, fresh=()).reduce("frozen")
    with pytest.raises(ValueError, match="explicit tail"):
        table.reduce("partial", previous=0)


def test_zero_moment_and_undefined():
    g = torch.tensor([1.0, 2.0], dtype=F64)
    rule = OptimizerUpdate("sgd", [SGDHyper(1, 0.5)], 0, [-2 * g], None, checkpoint_step=1)
    geom = rule.prepare_step(g, [g])
    energy, dots = rule.history_products(g, {"T": g}, [g], geom)
    assert energy == dots["T"] == 0
    now = Measurement(1, "T", 1, 1, 1, 5, 5)
    tab = HistoryMeasurements(
        "t", "sgd_step", Schedule.from_update(rule), energy, {"T": Probe(1, 1, 5, 0)}, (now,)
    )
    result = tab.reduce("current", tail="repeat")
    assert result.values["history_pos_self"] == result.cross["T"] == 0
    zero = replace(tab, observed=(replace(now, loss_size=0, grad_sq_P=0),)).reduce(
        "current", tail="repeat"
    )
    assert set(zero.undefined) == {"history_pos_self", "history_pos_cross/T", "history_coherence"}
    assert math.isnan(zero.cross["T"])


def test_frozen_probe_draws_and_kappa():
    bundle, batches = _model_and_data()
    rule, p, _, _, _ = _reference(bundle, batches, "adamw", 3)
    fresh = {"X": (batches["B"][0] * 0.1, batches["B"][1])}
    n = 11
    result = analyze(
        model=bundle,
        eval_batches=batches,
        step_alignment=True,
        update_response=lambda _: rule,
        history=HistoryKernel("frozen", fresh_batches=fresh, coherence=True),
        micro_batch_size=6,
        n_hutchinson=n,
    )[0]
    table = result.history
    for row, batch in ((table.observed[0], batches["A"]), (table.fresh[0], fresh["X"])):
        g, u, vjp = _dense(bundle, batch, row.seed, n)
        draws = vjp.square() @ p
        assert row.net_size_P == pytest.approx(float(draws.mean()), **TOL)
        assert row.trace_stderr == pytest.approx(float(draws.std() / math.sqrt(n)), **TOL)
        assert row.loss_size == pytest.approx(float(u.square()), **TOL)
        assert row.clip == pytest.approx(min(1.0, 0.04 / (float(g.norm()) + 1.0e-6)), **TOL)
        assert row.grad_sq_P == pytest.approx(float(g.square() @ p), **TOL)
    for row in result.rows:
        if row.observable == "kappa_P_data":
            for reduction in (table.reduce("frozen"), table.reduce("current", tail="repeat")):
                assert row.value == pytest.approx(
                    -reduction.cross[row.batch_b] / math.sqrt(reduction.values["history_pos_self"]),
                    **TOL,
                )


def test_native_lags_round_trip_and_rejections(tmp_path, monkeypatch):
    path, _ = _write(tmp_path, n_steps=3, bundle_steps=(0, 1, 3))
    source = _source(path, steps=[3])
    for method in (
        HistoryKernel("full", source),
        HistoryKernel("partial", source, previous=1, tail="repeat"),
    ):
        with pytest.raises(ValueError, match="missing history"):
            _run(source, step_alignment=True, history=method)
    source = _source(path, steps=[1])
    lag = source.history_lag(0)
    (lag.path / "optim.pt").unlink()
    output = tmp_path / "history.parquet"
    opts = dict(
        step_alignment=True, observables=["history_pos_self"], history=HistoryKernel("full", source)
    )
    backwards = []
    original = torch.autograd.grad

    def counted(*args, **kwargs):
        backwards.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", counted)
    _run(source, micro_batch_size=64, sink=ParquetSink(output, flush_every=1), **opts)
    # Two present batches cost one gradient and two probes each. Lag clipping
    # is disabled, so only two probes are needed on the previous checkpoint.
    assert len(backwards) == 8
    [row] = read_results(output).to_pylist()
    assert row["history_method"] == "full" and row["value_probe_stderr"] is None
    assert json.loads(row["history_metadata"])["complete"]
    table = HistoryMeasurements.from_json(row["history_inputs"])
    assert table.reduce("full").values[row["observable"]] == row["value"]
    assert "history_coherence" not in table.reduce("full").values
    assert table.observed[1].grad_sq_P is None
    assert table.provenance["micro_batch_size"] == 64
    with pytest.raises(ValueError, match="source must own"):
        _run(_source(path, steps=[1]), **opts)
    (lag.path / "meta.json").write_text(json.dumps({"step": 1}))
    with pytest.raises(ValueError, match="meta.json says step"):
        _run(source, **opts)


def test_unrecoverable_schedules_and_switches():
    g = torch.ones(2)
    sgd = SGDHyper(1, 0.8)
    rule = OptimizerUpdate("sgd", [sgd], 0, [g], None, checkpoint_step=1)
    for bad in (
        replace(rule, checkpoint_step=None),
        replace(rule, checkpoint_step=0),
        replace(rule, first_moment=None),
        replace(rule, hypers=[replace(sgd, nesterov=True)]),
        replace(rule, hypers=[replace(sgd, dampening=0.1)]),
        replace(rule, hypers=[sgd, SGDHyper(1, 0.6)], first_moment=[g, g]),
        OptimizerUpdate("adam", [AdamHyper(1, 0.8, 0.9, 0.01)], 1, [g], [g], checkpoint_step=4),
    ):
        with pytest.raises(ValueError):
            Schedule.from_update(bad)
    model, batches = _model_and_data()
    with pytest.raises(ValueError, match="step_alignment"):
        analyze(model=model, eval_batches=batches, history=HistoryKernel("full"))
    with pytest.raises(ValueError, match="coherence"):
        analyze(
            model=model,
            eval_batches=batches,
            step_alignment=True,
            update_response=lambda _: rule,
            history=HistoryKernel("full"),
            observables=["history_coherence"],
        )


def test_recorded_clipping_and_trajectory_checks(tmp_path):
    path, record = _write(
        tmp_path,
        n_steps=1,
        bundle_steps=(0, 1),
        clip_grad_norm=0.03,
        metadata_extra={"run_id": "run"},
    )
    source = _source(path, steps=[1])
    lag = source.history_lag(0)
    meta = lag.path / "meta.json"
    factor = min(1.0, 0.03 / (record.steps[0].grad_update.norm().item() + 1.0e-6))

    def measure(strict=True):
        return _run(
            source,
            step_alignment=True,
            history=HistoryKernel(
                "full", source, coherence=True, verify_clip_rtol=1e-4 if strict else None
            ),
        )[1]

    meta.write_text(json.dumps({"step": 0, "clip_factor": factor}))
    data = HistoryMeasurements.from_json(
        next(r.history_inputs for r in measure() if r.history_inputs)
    )
    assert data.observed[1].clip_source == "recorded" and data.observed[1].clip == factor
    assert data.provenance["run_id"] == "run"
    meta.write_text(json.dumps({"step": 0, "clip_factor": factor / 2}))
    with pytest.warns(UserWarning, match="clip_factor.*disagrees"):
        warned = measure(strict=False)
    lag = HistoryMeasurements.from_json(
        next(r.history_inputs for r in warned if r.history_inputs)
    ).observed[1]
    assert lag.clip == lag.recorded_clip == factor / 2
    assert lag.replayed_clip == pytest.approx(factor, rel=1e-4)
    for extra, match in (
        ({"clip_factor": factor / 2}, "disagrees"),
        ({"clip_factor": -1}, "clip_factor"),
        ({"run_id": "other"}, "run_id"),
        ({"buffer_origin": 1}, "buffer_origin"),
        ({"first_moment_coefficient": 0.123}, "constant momentum"),
        ({"loss_ignore_index": 12}, "loss_ignore_index"),
    ):
        meta.write_text(json.dumps({"step": 0, **extra}))
        with pytest.raises(ValueError, match=match):
            measure()


def test_one_target_multiple_methods_and_no_momentum():
    bundle, batches = _model_and_data()
    rule, *_ = _reference(bundle, batches, "adam_no_momentum", 3)

    def unexpected(_):
        pytest.fail("No history required when beta1 is zero")

    estimates = []
    for config in (
        HistoryKernel("full"),
        HistoryKernel("partial", previous=10, tail="frozen"),
        HistoryKernel("current", tail="unclipped"),
        HistoryKernel("frozen", fresh_batches={"unused": unexpected}),
    ):
        result = analyze(
            model=bundle,
            eval_batches=batches,
            step_alignment=True,
            update_response=lambda _: rule,
            history=config,
            micro_batch_size=3,
            n_hutchinson=2,
        )[0]
        estimates.append(
            {(r.observable, r.batch_b): r.value for r in result.rows if r.history_method}
        )
        assert len(result.history.observed) == 1
        assert result.history.reduce("full").metadata["complete"]
        assert estimates[-1] == estimates[0]
        self_pos = next(
            r.value
            for r in result.rows
            if r.observable == "chi_pos_P" and r.batch_a == r.batch_b == "A"
        )
        assert estimates[-1]["history_pos_self", "A"] == pytest.approx(self_pos, **TOL)


def test_initial_zero_buffers_and_target_clip_warning(tmp_path):
    z = torch.zeros(2)
    rule = OptimizerUpdate("adam", [AdamHyper(0.1, 0.9, 0.99, 0.001)], 0, [z], [z])
    assert Schedule.from_update(rule).last_lag == 0
    with pytest.raises(ValueError, match="zero initial moments"):
        Schedule.from_update(replace(rule, first_moment=[z + 1]))
    path, _ = _write(tmp_path, n_steps=1, bundle_steps=(0, 1), clip_grad_norm=0.03)
    source = _source(path, steps=[1])
    target = source.checkpoint_for(1)
    meta = target.path / "meta.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "clip_factor": 0.99}))
    with pytest.warns(UserWarning, match="clip_factor.*step 1"):
        rows = _run(
            source, step_alignment=True, history=HistoryKernel("current", source, tail="repeat")
        )[1]
    assert {row.history_method for row in rows if row.history_method} == {"current:repeat"}
    current = HistoryMeasurements.from_json(
        next(r.history_inputs for r in rows if r.history_inputs)
    ).observed[0]
    assert current.recorded_clip == 0.99 and current.clip == current.replayed_clip != 0.99


def test_paired_runs_with_identical_batches_cannot_exchange_moments(tmp_path):
    a, _ = _write(tmp_path / "a", n_steps=1, bundle_steps=(0, 1))
    b, _ = _write(
        tmp_path / "b",
        lambda model: torch.optim.AdamW(model.parameters(), lr=0.1),
        n_steps=1,
        bundle_steps=(0, 1),
    )
    target, other = _source(a, steps=[1]), _source(b, steps=[1])
    assert target.checkpoint_for(1).identifier == other.checkpoint_for(1).identifier
    assert torch.equal(
        target.checkpoint_for(1).batch_a_tokens, other.checkpoint_for(1).batch_a_tokens
    )
    for history in (HistoryKernel("full", target), HistoryKernel("current", tail="repeat")):
        with pytest.raises(ValueError, match="same native checkpoint"):
            _run(
                target,
                step_alignment=True,
                history=history,
                update_response=other.update_response(),
            )


def test_native_identity_survives_released_cache(tmp_path):
    path, _ = _write(tmp_path, n_steps=1, bundle_steps=(0, 1))
    source = _source(path)
    specs = list(source.model_specs())
    assert not source.checkpoint_for(0).is_loaded
    results = Analyzer(
        eval_batches={"T": source.batch_a_spec()},
        update_response=source.update_response(realized=False),
        step_alignment=True,
        history=HistoryKernel("full", source),
        n_hutchinson=1,
        micro_batch_size=16,
    ).run(specs)
    assert [len(r.history.observed) for r in results] == [1, 2]
