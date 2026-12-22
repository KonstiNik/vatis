"""One balanced decay row, with independent dense and cancellation checks."""

import json
import math
from dataclasses import replace

import pytest
import torch

import vatis.core.update_response as replay
from tests.unit.test_step_alignment import F64, TOL, _model_and_data, _reference
from vatis import analyze
from vatis.core.update_response import AdamHyper, OptimizerUpdate, SGDHyper
from vatis.history import (
    DECAY_OBSERVABLES,
    DecayProducts,
    HistoryKernel,
    HistoryMeasurements,
    Measurement,
    Probe,
    Schedule,
)
from vatis.sinks import read_results


def test_single_appended_row_against_dense_kernel(monkeypatch):
    """Three groups, including a mask, with different clipped gradients."""
    monkeypatch.setattr(replay, "_CHUNK", 2)
    rng = torch.Generator().manual_seed(214)

    def draw(*shape):
        return torch.randn(*shape, generator=rng, dtype=F64)

    params = [draw(3), draw(2), draw(1)]
    theta = torch.cat(params)
    rates = torch.tensor([0.3, 0.3, 0.3, 0, 0, 0.1], dtype=F64)
    beta, beta2, clip = 0.75, 0.9, 0.52
    m = v = torch.zeros_like(theta)
    history = []
    for n in (3, 2, 5):
        j, u = draw(n, 6), draw(n)
        g = u @ j
        c = min(1.0, clip / (float(g.norm()) + 1e-6))
        history.append((j, u, c))
        before_m, before_v = m, v
        m = beta * m + (1 - beta) * c * g
        v = beta2 * v + (1 - beta2) * (c * g).square()
    p = ((v / (1 - beta2**3)).sqrt() + 0.01).reciprocal()
    rule = OptimizerUpdate(
        "adam",
        [AdamHyper(0, beta, beta2, 0.01, rate) for rate in (0.3, 0, 0.1)],
        2,
        before_m.split([3, 2, 1]),
        before_v.split([3, 2, 1]),
        clip_grad_norm=clip,
    )
    jb, ub = draw(4, 6), draw(4)
    geom = rule.prepare_step(g, params)
    assert geom.clip < 1
    energy, dots, decay = rule.measure_history_products(
        g, {"B": ub @ jb}, params, geom, include_weight_decay=True
    )
    observed, stack, signals = [], [], []
    for i, (j, u, c) in enumerate(history):
        w = c * beta ** (2 - i) / (1 + beta + beta**2)
        stack.append(j * math.sqrt(w))
        signals.append(u * math.sqrt(w))
        observed.append(Measurement(i, "T", len(u), c, float(u @ u), float((j.square() * p).sum())))
    probe = Probe(4, float(ub @ ub), float(((jb * p) @ jb.T).trace()), dots["B"])
    table = HistoryMeasurements(
        "target",
        "adamw_step",
        Schedule.from_update(rule),
        energy,
        {"B": probe},
        tuple(reversed(observed)),
        fresh=(replace(observed[0], step=None, batch="X"),),
        decay=decay,
    )
    # Differentiate the scalar radius for the per-group penalty at fixed P.
    # Choose the scale so the row's squared P norm is q sqrt(N/L).
    js, us = torch.cat(stack), torch.cat(signals)
    loss, trace = us @ us, ((js * p) @ js.T).trace()
    q = (rates * theta / p.sqrt()).norm()

    def radius(x):
        return (rates / p * x.square()).sum().sqrt()

    radial = torch.autograd.functional.jacobian(radius, theta)
    scale = ((q * (trace / loss).sqrt()) / ((radial * p) @ radial)).sqrt()
    j_plus = torch.cat([js, scale * radial[None, :]])
    u_plus = torch.cat([us, (radius(theta) / scale).view(1)])
    k = (j_plus * p) @ j_plus.T
    size = ((u_plus @ u_plus) * k.trace()).sqrt()
    torch.testing.assert_close(size, (loss * trace).sqrt() + q)
    torch.testing.assert_close(p * (u_plus @ j_plus), p * m / (1 - beta**3) + rates * theta)
    expected_self = (u_plus @ k @ u_plus) / size.square()
    tb = math.sqrt(probe.net_size_P * probe.loss_size)
    expected_cross = (ub @ ((jb * p) @ j_plus.T) @ u_plus) / (size * tb)
    result = table.reduce("full")
    assert result.values["history_pos_self_wd"] == pytest.approx(float(expected_self), **TOL)
    assert result.cross_wd["B"] == pytest.approx(float(expected_cross), **TOL)
    assert abs(result.cross_wd["B"]) <= math.sqrt(result.values["history_pos_self_wd"]) <= 1
    assert decay.q == pytest.approx(float(q), **TOL)
    assert result.decay_cross["B"] == pytest.approx(
        float((ub @ jb) @ (rates * theta) / (tb * q)), **TOL
    )

    for reduction in (
        result,
        table.reduce("partial", previous=1, tail="frozen"),
        table.reduce("current", tail="repeat"),
        table.reduce("frozen"),
    ):
        values = reduction.values
        t = math.sqrt(values["history_loss_size"] * values["history_net_size_P"])
        ratio = float(q) / t
        assert values["decay_size_ratio"] == pytest.approx(ratio, **TOL)
        assert values["history_pos_self_wd"] == pytest.approx(
            float(u_plus @ k @ u_plus) / (t + float(q)) ** 2, **TOL
        )
        mixed = (reduction.cross["B"] + ratio * result.decay_cross["B"]) / (1 + ratio)
        assert reduction.cross_wd["B"] == pytest.approx(mixed, **TOL)


def _small_table(theta, g, probe, rate=1.0):
    # At step zero, |g_i|=1 and eps=0 give P=I exactly.
    rule = OptimizerUpdate("adam", [AdamHyper(0, 0.0, 0.5, 0, rate)], 0, None, None)
    energy, dots, decay = rule.measure_history_products(
        g, {"B": probe}, [theta], rule.prepare_step(g, [theta]), include_weight_decay=True
    )
    return HistoryMeasurements(
        "t",
        "adamw_step",
        Schedule.from_update(rule),
        energy,
        {"B": Probe(1, 1, float(probe @ probe), dots["B"])},
        (Measurement(0, "T", 1, 1, 1, float(g @ g)),),
        decay=decay,
    )


@pytest.mark.parametrize("residual", [0.0, 2.0**-40])
def test_cancellation_before_squaring_and_dotting(residual):
    g = torch.ones(2, dtype=F64)
    theta = -g.clone()
    theta[1] += residual
    # The first coordinate dominates the two separate responses and cancels.
    table = _small_table(theta, g, torch.tensor([2.0**40, 1], dtype=F64))
    assert table.decay.full_response["B"] == residual
    assert table.decay.full_energy == residual**2
    result = table.reduce("full")
    assert not result.undefined
    assert (result.cross_wd["B"] > 0) == bool(residual)
    assert (result.values["history_pos_self_wd"] > 0) == bool(residual)


def test_radial_orthogonality_and_degeneracies():
    g = torch.ones(2, dtype=F64)
    theta = torch.tensor([1.0, -1.0], dtype=F64)
    table = _small_table(theta, g, g)
    result = table.reduce("full")
    assert table.decay.response["B"] == result.decay_cross["B"] == 0
    assert result.values["decay_size_ratio"] == 1
    assert result.cross_wd["B"] == pytest.approx(result.cross["B"] / 2)
    for zero in (_small_table(theta, g, g, 0), _small_table(0 * theta, g, g)):
        r = zero.reduce("full")
        assert r.values["history_pos_self_wd"] == r.values["history_pos_self"]
        assert r.cross_wd == r.cross
        assert r.metadata["decay_row"] == "omitted"
        assert math.isnan(r.decay_cross["B"])
        assert r.undefined == {"decay_pos_cross/B": "zero_decay_size"}
    bad = replace(table, observed=(replace(table.observed[0], net_size_P=0),)).reduce("full")
    for key in ("decay_size_ratio", "history_pos_self_wd", "history_pos_cross_wd/B"):
        assert bad.undefined[key] == "zero_history_trace"
    assert bad.metadata["decay_row"] == "undefined"
    assert bad.decay_cross["B"] == 0
    empty = _small_table(theta, g, 0 * g).reduce("full")
    assert empty.undefined["decay_pos_cross/B"] == "zero_probe_trace"
    assert empty.undefined["history_pos_cross_wd/B"] == "zero_probe_trace"
    with pytest.raises(ValueError, match="nonnegative"):
        _small_table(theta, g, g, -1)
    with pytest.raises(ValueError, match="cover"):
        replace(table, decay=DecayProducts(1.0, 1.0, {}, {}))
    with pytest.raises(ValueError, match="finite"):
        replace(table.decay, q=math.nan)
    with pytest.raises(ValueError, match="zero decay"):
        replace(table, decay=replace(table.decay, q=0.0))


@pytest.mark.parametrize(
    "family,hyper",
    [("adam", AdamHyper(1, 0.8, 0.9, 0.01, 0.1, False)), ("sgd", SGDHyper(1, weight_decay=0.1))],
)
def test_coupled_decay_rejected(family, hyper):
    update = OptimizerUpdate(family, [hyper], 0, None, None, checkpoint_step=0)
    with pytest.raises(ValueError, match="coupled"):
        Schedule.from_update(update)


def test_optional_rows_round_trip_and_cost(tmp_path, monkeypatch):
    bundle, batches = _model_and_data()
    rule, *_ = _reference(bundle, batches, "adamw", 3)
    calls = []
    original = torch.autograd.grad

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", counted)

    def run(enabled, **kwargs):
        return analyze(
            model=bundle,
            eval_batches=batches,
            update_response=lambda _: rule,
            history=HistoryKernel(
                "current", tail="repeat", include_weight_decay=enabled, coherence=True
            ),
            step_alignment=True,
            n_hutchinson=3,
            micro_batch_size=6,
            **kwargs,
        )[0]

    a, b = tmp_path / "data.parquet", tmp_path / "both.parquet"
    baseline = run(False, sink=str(a))
    assert len(calls) == 8
    enabled = run(True, sink=str(b))
    assert len(calls) == 16

    def index(result):
        return {(r.batch_a, r.batch_b, r.observable): r.value for r in result.rows}

    old, new = index(baseline), index(enabled)
    assert old.items() <= new.items()
    assert {key[2] for key in new.keys() - old.keys()} == set(DECAY_OBSERVABLES)
    assert replace(enabled.history, decay=None) == baseline.history
    assert "decay" not in json.loads(baseline.history.to_json())
    for name in batches:
        assert new["A", name, "loss_change_first_order_wd"] == pytest.approx(
            -rule.hypers[0].lr * new["A", name, "decay_response"], **TOL
        )
        assert new["A", name, "kappa_P"] == pytest.approx(
            -new["A", name, "history_pos_cross_wd"]
            / math.sqrt(new["A", "A", "history_pos_self_wd"]),
            **TOL,
        )
    tables = [
        HistoryMeasurements.from_json(r["history_inputs"])
        for r in read_results([a, b]).to_pylist()
        if r["history_inputs"]
    ]
    assert tables == [baseline.history, enabled.history]
    assert tables[0].reduce("current", tail="repeat").cross_wd == {}
    result = tables[1].reduce("current", tail="repeat")
    assert result.metadata["decay_normalization"] == "T+q"
    assert result.metadata["decay_row"] == "applied"
    assert result.cross_wd["B"] == new["A", "B", "history_pos_cross_wd"]
    rows = run(True, observables=["decay_pos_cross"]).rows
    assert len(rows) == 2 and sum(bool(r.history_inputs) for r in rows) == 1
    with pytest.raises(ValueError, match="include_weight_decay"):
        run(False, observables=["decay_pos_cross"])

    count = len(calls)
    rule = replace(rule, hypers=[replace(h, weight_decay=-0.1) for h in rule.hypers])
    with pytest.raises(ValueError, match="nonnegative weight decay"):
        run(True)
    assert len(calls) == count  # preflight rejected the rule before the first backward


def test_zero_data_moment_leaves_decay_in_a_positive_history():
    bundle, batches = _model_and_data()
    x, y = batches["A"]
    g = torch.autograd.grad(torch.nn.functional.cross_entropy(bundle.model(x), y), bundle.params)
    # beta1=1/2 and m_t=-g give exact cancellation with the current gradient.
    rule = OptimizerUpdate(
        "adam",
        [AdamHyper(0.1, 0.5, 0.5, 0.01, 0.2)] * len(g),
        1,
        [-v for v in g],
        [2 * v.square() for v in g],
        update_batch=batches["A"],
    )
    result = analyze(
        model=bundle,
        eval_batches=batches,
        update_response=lambda _: rule,
        history=HistoryKernel("current", tail="repeat", include_weight_decay=True),
        step_alignment=True,
        n_hutchinson=3,
        micro_batch_size=6,
    )[0]
    rows = {r.observable: r for r in result.rows if r.batch_a == r.batch_b == "A"}
    assert math.isnan(rows["kappa_P_data"].value)
    assert rows["history_pos_self"].value == 0
    ratio = rows["decay_size_ratio"].value
    assert 0 < ratio < math.inf
    fraction = ratio / (1 + ratio)
    assert rows["history_pos_self_wd"].value == pytest.approx(fraction**2)
    assert rows["decay_pos_cross"].value != 0
    assert rows["history_pos_cross_wd"].value == pytest.approx(
        fraction * rows["decay_pos_cross"].value
    )


def test_decay_requires_invertible_diagonal_for_direct_callers():
    g = torch.ones(2, dtype=F64)
    update = OptimizerUpdate("adam", [AdamHyper(1, 0.5, 0.5, 0.01, 0.2)], 0, None, None)
    geom = update.prepare_step(g, [g])
    diag = torch.tensor([1.0, 0.0], dtype=F64)
    singular = replace(geom, preconditioner=replace(geom.preconditioner, diag=diag))
    with pytest.raises(ValueError, match="strictly positive"):
        update.measure_history_products(g, {"B": g}, [g], singular, include_weight_decay=True)
