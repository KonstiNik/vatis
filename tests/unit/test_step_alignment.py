"""Step alignment against real torch steps and a dense masked output Jacobian."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import vatis.core.update_response as replay
from tests.fixtures.update_response_toys import decay_groups, flat, held_out_batch
from tests.unit.test_update_response_bundle import _run, _source, _write
from vatis import analyze
from vatis.analyzer import ALIGNMENT_OBSERVABLES, Analyzer
from vatis.core.preconditioner import Preconditioner
from vatis.core.probes import make_probe
from vatis.core.update_response import AdamHyper, OptimizerUpdate, SGDHyper
from vatis.models.hf import ModelBundle
from vatis.sinks import RESULT_COLUMNS, ParquetSink, read_results

F64 = torch.float64
TOL = {"rel": 1e-9, "abs": 1e-12}


def _model_and_data():
    torch.manual_seed(42)
    model = torch.nn.Linear(2, 3, dtype=F64)
    bundle = ModelBundle(
        model=model,
        params=list(model.parameters()),
        identifier="linear",
        forward_fn=lambda m, b: m(b[0]),
        loss_fn=lambda z, b: F.cross_entropy(z, b[1]),
        valid_mask_fn=lambda b, z: b[1] != -100,
    )
    batches = {
        "B": (torch.randn(5, 2, dtype=F64) * 3, torch.tensor([2, -100, 0, 1, 1])),
        "A": (torch.randn(4, 2, dtype=F64), torch.tensor([0, 2, -100, 1])),
    }
    return bundle, batches


def _reference(bundle, batches, arm, t):
    """Use an optimizer's actual post-step state and weight difference."""
    model, params = bundle.model, bundle.params
    adam = arm.startswith("adam")
    lr, clip = 0.021, 0.04
    decay = 0.26 if arm == "adamw" else 0.0
    groups = decay_groups(model, weight_decay=decay)
    if adam:
        factory = torch.optim.AdamW if arm == "adamw" else torch.optim.Adam
        beta1 = 0.0 if arm == "adam_no_momentum" else 0.8
        opt = factory(groups, lr=lr, betas=(beta1, 0.93), eps=1e-3)
        hypers = [
            AdamHyper(lr, beta1, 0.93, 1e-3, g["weight_decay"], arm == "adamw") for g in groups
        ]
    else:
        momentum = 0.85 if arm == "momentum" else 0.0
        opt = torch.optim.SGD(groups, lr=lr, momentum=momentum)
        hypers = [SGDHyper(lr, momentum)] * 2
    for _ in range(t):
        opt.zero_grad()
        for p in params:
            p.grad = torch.randn_like(p)
        opt.step()

    def state(key):
        return [opt.state[p][key].clone() for p in params] if key in opt.state[params[0]] else None

    optimizer = "sgd" if not adam else arm.split("_")[0]
    rule = OptimizerUpdate(
        "adam" if adam else "sgd",
        hypers,
        t,
        state("exp_avg" if adam else "momentum_buffer"),
        state("exp_avg_sq"),
        clip_grad_norm=clip,
        descriptor=optimizer + "_update",
        update_batch=batches["A"],
    )
    before = flat(params)
    x, y = batches["A"]
    opt.zero_grad()
    F.cross_entropy(model(x), y).backward()
    torch.nn.utils.clip_grad_norm_(params, clip)
    opt.step()
    delta = flat(params) - before
    data = delta.clone()
    data[: model.weight.numel()] += lr * decay * before[: model.weight.numel()]
    if adam:
        v = flat(state("exp_avg_sq"))
        diag = ((v / (1 - 0.93 ** (t + 1))).sqrt() + 1e-3).reciprocal()
    else:
        diag = torch.ones_like(before)
    with torch.no_grad():
        torch.nn.utils.vector_to_parameters(before, params)
    return rule, diag, delta, data, optimizer + "_step"


def _dense(bundle, batch, seed, n):
    x, y = batch
    theta = flat(bundle.params)

    def forward(w):
        return F.linear(x, w[:6].reshape(3, 2), w[6:])

    logits = forward(theta)
    jac = torch.autograd.functional.jacobian(forward, theta)
    signal = torch.autograd.functional.jacobian(lambda z: F.cross_entropy(z, y), logits)
    jac[y == -100] = 0
    j = jac.flatten(0, 1)
    rng = torch.Generator().manual_seed(seed)
    draws = torch.stack(
        [make_probe(tuple(logits.shape), generator=rng).double().flatten() for _ in range(n)]
    )
    return signal.flatten() @ j, signal.norm(), draws @ j


@pytest.mark.parametrize("arm", ["sgd", "momentum", "adam", "adamw", "adam_no_momentum"])
@pytest.mark.parametrize("t", [0, 3])
def test_dense_step_and_paired_traces(arm, t, monkeypatch):
    bundle, batches = _model_and_data()
    rule, p, d, data, descriptor = _reference(bundle, batches, arm, t)
    stored = Preconditioner(torch.linspace(0.5, 2, len(p), dtype=F64), "stored")
    monkeypatch.setattr(replay, "_CHUNK", 2)
    n = 7
    calls = []
    hook = bundle.model.register_forward_hook(lambda *_: calls.append(1))
    backwards = []
    real_grad = torch.autograd.grad

    def counted(*args, **kwargs):
        backwards.append(1)
        return real_grad(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", counted)
    rows = analyze(
        model=bundle,
        eval_batches=batches,
        preconditioner=stored,
        update_response=lambda _: rule,
        step_alignment=True,
        cross_pairs=[("A", "B")],
        cross_grad_storage="cpu",
        n_hutchinson=n,
        micro_batch_size=5,
    )[0].rows
    hook.remove()
    assert len(calls) == 2 * (2 + n)
    assert len(backwards) == 2 * (1 + n)
    index = {(r.batch_a, r.batch_b, r.observable, r.preconditioner): r for r in rows}
    assert len(index) == len(rows)
    assert all(r.update_batch == "A" for r in rows)
    refs = {
        b: _dense(bundle, batch, index[b, b, "chi_net_P", descriptor].hutchinson_seed, n)
        for b, batch in batches.items()
    }
    ga = refs["A"][0]
    geometry = rule.prepare_step(ga, bundle.params)
    torch.testing.assert_close(geometry.preconditioner.diag, p, rtol=1e-9, atol=1e-12)
    assert geometry.clip < 1
    torch.testing.assert_close(rule.predicted_delta(ga, bundle.params), d, rtol=1e-9, atol=1e-12)
    for desc, diag in (("stored", stored.diag), (descriptor, p)):
        traces = {}
        for b, (g, _signal, vjps) in refs.items():
            draws = vjps.square() @ diag
            traces[b] = draws.mean()
            row = index[b, b, "chi_net_P", desc]
            assert row.value == pytest.approx(float(draws.mean()), **TOL)
            assert row.value_probe_stderr == pytest.approx(float(draws.std() / math.sqrt(n)), **TOL)
            assert index[b, b, "delta_loss_P", desc].value == pytest.approx(
                float(g @ (diag * g)), **TOL
            )
        trace = math.sqrt(traces["A"] * traces["B"])
        gb = refs["B"][0]
        product = ga @ (diag * gb)
        assert index["A", "B", "chi_net_P", desc].value == pytest.approx(trace, **TOL)
        assert index["A", "B", "delta_loss_P", desc].value == pytest.approx(float(product), **TOL)
        pos = product / (trace * refs["A"][1] * refs["B"][1])
        assert index["A", "B", "chi_pos_P", desc].value == pytest.approx(float(pos), **TOL)
    if rule.family == "adam":
        h = rule.hypers[0]
        coefficient = -h.lr * (1 - h.beta1) / (1 - h.beta1 ** (t + 1))
        expected = coefficient * geometry.clip * index["A", "B", "delta_loss_P", descriptor].value
        assert index[
            "A", "B", "loss_change_first_order_grad", rule.descriptor
        ].value == pytest.approx(expected, **TOL)
    for suffix, delta in (("", d), ("_data", data)):
        length = delta.norm()
        inverse = (delta / p.sqrt()).norm()
        assert index["A", "A", "update_norm" + suffix, descriptor].value == pytest.approx(
            float(length), **TOL
        )
        assert index["A", "A", "update_norm_Pinv" + suffix, descriptor].value == pytest.approx(
            float(inverse), **TOL
        )
        for b, (g, signal, _) in refs.items():
            cosine = (g @ delta) / (g.norm() * length)
            kappa = (g @ delta) / (signal * traces[b].sqrt() * inverse)
            assert index["A", b, "update_grad_cosine" + suffix, descriptor].value == pytest.approx(
                float(cosine), **TOL
            )
            row = index["A", b, "kappa_P" + suffix, descriptor]
            assert row.value == pytest.approx(float(kappa), **TOL)
            error = index[b, b, "chi_net_P", descriptor].value_probe_stderr
            assert row.value_probe_stderr == pytest.approx(
                float(abs(kappa) * error / (2 * traces[b])), **TOL
            )
            if (
                b == "A"
                and (arm in ("sgd", "adam_no_momentum") or t == 0)
                and (suffix or arm != "adamw")
            ):
                assert row.value < 0
                assert row.value**2 == pytest.approx(
                    index["A", "A", "chi_pos_P", descriptor].value, **TOL
                )


def test_bundle_order_filters_legacy_and_streaming(tmp_path: Path):
    path, _ = _write(
        tmp_path,
        lambda m: torch.optim.AdamW(decay_groups(m, weight_decay=0.1), lr=0.003),
        n_steps=2,
        bundle_steps=(0, 1, 2),
        clip_grad_norm=0.1,
    )
    source = _source(path, steps=[0, 1])
    legacy = tmp_path / "legacy.parquet"
    baseline = _run(source, preconditioner=source.preconditioner(), sink=str(legacy))
    aligned = tmp_path / "aligned.parquet"
    results = _run(
        source,
        preconditioner=source.preconditioner(),
        step_alignment=True,
        eval_batches={"val": held_out_batch(), "train": source.batch_a_spec()},
        sink=ParquetSink(aligned, flush_every=1),
    )
    for step, rows in results.items():

        def key(r):
            return r.batch_a, r.batch_b, r.observable, r.preconditioner

        assert {key(r): r.value for r in rows if r.preconditioner != "adamw_step"} == {
            key(r): r.value for r in baseline[step]
        }
        metadata = json.loads(rows[0].step_metadata)
        assert metadata["step"] == step
        assert metadata["clip_factor"] < 1 and len(metadata["parameter_groups"]) == 2
        assert {r.preconditioner for r in rows if r.observable == "chi_net_P"} == (
            {"adamw", "adamw_step"} if step else {"adamw_step"}
        )
    assert tuple(read_results(legacy).column_names) == RESULT_COLUMNS
    mixed = read_results([legacy, aligned])
    assert mixed["update_batch"].null_count == read_results(legacy).num_rows
    assert {r["update_batch"] for r in read_results(aligned).to_pylist()} == {"train"}
    selected = _run(
        source,
        step_alignment=True,
        micro_batch_size=1,
        observables=["update_norm", "update_grad_cosine"],
    )
    for step, rows in selected.items():
        assert len(rows) == 3
        expected = {key(r): r.value for r in results[step]}
        for r in rows:
            assert r.value == pytest.approx(expected[key(r)], rel=2e-5)


def test_zero_step_and_undefined_reasons():
    bundle, batches = _model_and_data()
    rule, *_ = _reference(bundle, batches, "sgd", 0)
    rule = replace(rule, hypers=[SGDHyper(0)] * 2)
    rows = analyze(
        model=bundle,
        eval_batches=batches,
        step_alignment=True,
        update_response=lambda _: rule,
        n_hutchinson=1,
    )[0].rows
    for row in rows:
        if row.observable.startswith(("update_grad_cosine", "kappa_P")):
            assert math.isnan(row.value) and row.undefined_reason == "zero_step"
        if row.observable.startswith(("update_norm", "loss_change_first_order")):
            assert row.value == 0 and row.undefined_reason is None
        assert row.value_probe_stderr is None


def test_cancellation_and_rejections():
    # A nonzero gradient step exactly cancelled by its momentum history.
    g = torch.tensor([1.0, 2.0], dtype=F64)
    params = [torch.ones_like(g)]
    rule = OptimizerUpdate("sgd", [SGDHyper(0.5, 0.5)], 1, [-2 * g], None)
    terms, norms = rule.response_with_norms(g, {"probe": g}, params, rule.prepare_step(g, params))
    assert norms.full == norms.data_pinv == terms["probe"].total == 0
    assert terms["probe"].grad != 0
    for h in (SGDHyper(1, weight_decay=0.1), AdamHyper(1, 0.9, 0.9, 1e-4, 0.1, False)):
        family = "sgd" if isinstance(h, SGDHyper) else "adam"
        coupled = OptimizerUpdate(family, [h], 0, None, None)
        with pytest.raises(ValueError, match="coupled"):
            coupled.prepare_step(g, params)
    _, batches = _model_and_data()
    with pytest.raises(ValueError, match="update_response"):
        Analyzer(eval_batches=batches, step_alignment=True)
    with pytest.raises(ValueError, match="hutchinson"):
        Analyzer(
            eval_batches=batches,
            step_alignment=True,
            update_response=lambda _: rule,
            chi_net_method="per_sequence_cv",
        )
    with pytest.raises(ValueError, match="step_alignment"):
        Analyzer(eval_batches=batches, observables=ALIGNMENT_OBSERVABLES)


def test_hand_built_rule_and_nonuniform_rates():
    params = [torch.ones(1, dtype=F64), torch.ones(1, dtype=F64)]
    g = torch.tensor([0.0, 0.2], dtype=F64)
    h = AdamHyper(0.1, 0.9, 0.99, 1e-5, decoupled_weight_decay=False)
    rule = OptimizerUpdate("adam", [h, h], 0, None, None)
    p = rule.prepare_step(g, params).preconditioner
    assert p.descriptor == "adam_step" and p.capped_fraction() == 0.5
    split = replace(rule, hypers=[h, replace(h, lr=0.2)])
    with pytest.raises(ValueError, match="shared learning rate"):
        split.prepare_step(g, params)
    assert split.response(g, {"B": g}, params)["B"].total < 0


def test_zero_probe_gradient_retains_zero_response():
    bundle, batches = _model_and_data()
    rule, *_ = _reference(bundle, batches, "sgd", 0)
    # Gate the held-out logits so both the probe gradient and trace vanish.
    batches["B"] = (torch.zeros(3, 2, dtype=F64), torch.arange(3))
    bundle.forward_fn = lambda m, b: m(b[0]) * (0 if b[0].count_nonzero() == 0 else 1)
    rows = analyze(
        model=bundle,
        eval_batches=batches,
        step_alignment=True,
        update_response=lambda _: rule,
        n_hutchinson=2,
    )[0].rows
    by_name = {r.observable: r for r in rows if r.batch_a == "A" and r.batch_b == "B"}
    assert by_name["loss_change_first_order"].value == 0.0
    assert by_name["update_grad_cosine"].undefined_reason == "zero_probe_gradient"
    assert by_name["kappa_P"].undefined_reason == "zero_probe_trace"
    assert math.isnan(by_name["kappa_P"].value)
    assert by_name["kappa_P"].value_probe_stderr is None


def test_no_gradient_is_ambiguous_even_when_replay_would_not_move_it():
    bundle, batches = _model_and_data()
    rule, *_ = _reference(bundle, batches, "adam", 0)
    # A has no path to bias. B sees the bias, so inventing an Adam diagonal
    # for it could dominate B's trace even though its step would be zero.
    bundle.forward_fn = lambda m, b: F.linear(b[0], m.weight, None if len(b[0]) == 4 else m.bias)
    with pytest.raises(ValueError, match="bias.*receives no gradient"):
        analyze(
            model=bundle,
            eval_batches=batches,
            step_alignment=True,
            update_response=lambda _: rule,
            micro_batch_size=8,
        )


def test_unsupported_alignment_fails_before_forward():
    bundle, batches = _model_and_data()
    rule, *_ = _reference(bundle, batches, "sgd", 0)
    bundle.forward_fn = lambda *_: pytest.fail("unexpected forward")
    with pytest.raises(ValueError, match="duplicate step"):
        analyze(
            model=bundle,
            eval_batches=batches,
            step_alignment=True,
            update_response=lambda _: rule,
            preconditioner=Preconditioner(torch.ones(9), "sgd_step"),
        )
    with pytest.raises(ValueError, match="coupled"):
        analyze(
            model=bundle,
            eval_batches=batches,
            step_alignment=True,
            update_response=lambda _: replace(rule, hypers=[SGDHyper(1, weight_decay=0.1)] * 2),
        )


def test_sgd_bundle_step_index_and_identity(tmp_path: Path):
    path, _ = _write(
        tmp_path,
        lambda m: torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.8),
        n_steps=2,
        bundle_steps=(1, 2),
        optimizer_name="sgd",
    )
    source = _source(path, steps=[1])
    rows = _run(source, step_alignment=True, preconditioner=source.preconditioner())[1]
    assert json.loads(rows[0].step_metadata)["step"] == 1
    assert source.update_response()(rows[0].checkpoint_id).step == 0
    values = {(r.batch_b, r.observable, r.preconditioner): r.value for r in rows}
    for b in ("train", "val"):
        for obs in ("chi_net", "delta_loss", "chi_pos"):
            assert values[b, obs + "_P", "sgd_step"] == values[b, obs, "none"]


def test_group_specific_diagonal_without_common_ceiling():
    params = [torch.ones(1, dtype=F64), torch.ones(1, dtype=F64)]
    g = torch.tensor([0.0, 0.2], dtype=F64)
    h = AdamHyper(0.1, 0.9, 0.99, 1e-5)
    rule = OptimizerUpdate("adam", [h, replace(h, eps=0.01, beta2=0.6)], 0, None, None)
    p = rule.prepare_step(g, params).preconditioner
    assert p.ceiling is None and p.eps is None and p.beta2 is None
    assert p.diag.tolist() == pytest.approx([1e5, 1 / 0.21])
    bad = replace(rule, step=1, first_moment=params, second_moment=[None, None])
    with pytest.raises(ValueError, match="second moment"):
        bad.prepare_step(g, params)
