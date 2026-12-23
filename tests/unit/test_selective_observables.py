"""Selective raw requests on the public Analyzer and analyze entry points."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest
import torch

import vatis.analyzer as mod
from tests.fixtures.tiny_transformer import causal_lm_loss
from vatis import Analyzer, analyze
from vatis.models.hf import ModelBundle


def _setup():
    model = torch.nn.Linear(3, 3, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(3))
    bundle = ModelBundle(
        model=model,
        params=list(model.parameters()),
        forward_fn=lambda m, b: m(b["x"]),
        loss_fn=causal_lm_loss,
        # The callback needs real logits. It both accepts ignored labels and
        # rejects some valid labels, exercising both halves of the intersection.
        valid_mask_fn=lambda b, z: z[..., 0] > 0,
        identifier="linear",
    )
    batches = {}
    for i, name in enumerate(("a", "b")):
        x = torch.randn(3 + i, 4, 3, generator=torch.Generator().manual_seed(i))
        x[:, 0, 0] = 1
        x[:, 1, 0] = -1
        labels = torch.arange(4).expand(3 + i, -1).clone()
        labels[:, -1] = -100
        x[:, -1, 0] = 1
        batches[name] = {"x": x, "labels": labels}
    return bundle, batches


@pytest.mark.parametrize(
    ("names", "loss", "grad", "trace"),
    [
        (["delta_loss"], False, True, False),
        (["chi_loss_normalized", "chi_net_normalized"], True, False, True),
        (["chi_loss"], True, False, False),
        (["chi_net"], False, False, True),
        (["chi_loss", "delta_loss"], True, True, False),
        (["chi_net", "delta_loss"], False, True, True),
        (["chi_pos"], True, True, True),
    ],
)
def test_selected_rows_and_passes(monkeypatch, names, loss, grad, trace):
    bundle, batches = _setup()
    opts = dict(
        cross_pairs=[("a", "b"), ("b", "a"), ("a", "a")],
        n_hutchinson=3,
        micro_batch_size=2,
        seed=7,
        cross_grad_storage="cpu",
        hutchinson_distribution="gaussian",
    )
    full = analyze(model=bundle, revisions=["r"], eval_batches=batches, **opts)[0].rows

    calls = Counter()
    forward = bundle.forward_fn
    autograd = torch.autograd.grad

    def counted_forward(model, batch):
        calls["forward"] += 1
        return forward(model, batch)

    def counted_grad(output, inputs, **kwargs):
        # The folded-mask guard differentiates with respect to logits alone.
        if inputs is bundle.params:
            calls["backward"] += 1
        return autograd(output, inputs, **kwargs)

    bundle.forward_fn = counted_forward
    monkeypatch.setattr(torch.autograd, "grad", counted_grad)
    for name in (
        "build_estimator",
        "_zero_param_vector",
        "chi_loss_cross_entropy_unnormalized",
        "_dot_fp64",
        "chi_pos",
    ):
        monkeypatch.setattr(mod, name, Mock(wraps=getattr(mod, name)))
    probe = mod.HutchinsonEstimator.compute_many

    def counted_probe(*args, **kwargs):
        out = probe(*args, **kwargs)
        calls["probe"] += out[0].n_backwards
        return out

    monkeypatch.setattr(mod.HutchinsonEstimator, "compute_many", counted_probe)
    loaders = {name: Mock(return_value=b) for name, b in batches.items()}
    analyzer = Analyzer(eval_batches=loaders, observables=names, **opts)
    storage = Mock(wraps=analyzer._resolve_cross_grad_storage)
    monkeypatch.setattr(analyzer, "_resolve_cross_grad_storage", storage)
    rows = analyzer.run([(bundle, "r")])[0].rows
    for loader in loaders.values():
        loader.assert_called_once_with("linear")
    # Two micro-batches on each side. One count forward apiece, then the
    # selected backwards with their own forwards. No extra work on reversed pairs.
    assert calls["probe"] == 4 * 3 * trace
    assert calls["backward"] - calls["probe"] == 4 * grad
    assert calls["forward"] == 4 + calls["backward"]
    assert mod.build_estimator.call_count == 2 * trace
    assert mod._zero_param_vector.call_count == 2 * grad
    assert storage.call_count == int(grad)
    assert mod._dot_fp64.call_count == 2 * grad
    assert mod.chi_loss_cross_entropy_unnormalized.call_count == 4 * loss
    assert mod.chi_pos.call_count == 4 * ("chi_pos" in names)

    expected = [r for r in full if r.observable in names]
    assert len(rows) == 4 * len(names)
    for actual, ref in zip(rows, expected, strict=True):
        ref.wallclock_s = actual.wallclock_s
        if not trace:
            ref.hutchinson_seed = ref.n_hutchinson = None
            ref.hutchinson_distribution = ref.chi_net_method = None
        assert actual == ref


def test_product_matches_full_batch_gradients_and_writes_no_probe_metadata(tmp_path: Path):
    bundle, batches = _setup()
    grads, counts = [], []
    for batch in batches.values():
        mask = (batch["x"][..., 0] > 0) & (batch["labels"] != -100)
        counts.append(int(mask.sum()))
        loss = torch.nn.functional.cross_entropy(
            bundle.model(batch["x"])[mask], batch["labels"][mask]
        )
        grads.append(torch.autograd.grad(loss, bundle.params)[0].flatten())
    path = tmp_path / "products.parquet"
    analyze(
        model=bundle,
        revisions=["r"],
        eval_batches=batches,
        observables=["delta_loss"],
        cross_pairs=[("a", "b")],
        micro_batch_size=2,
        sink=str(path),
    )
    rows = pq.read_table(path).to_pylist()
    assert len(rows) == 3
    assert [rows[-1]["n_valid_a"], rows[-1]["n_valid_b"]] == counts
    assert rows[-1]["value"] == pytest.approx(torch.dot(*grads).item(), abs=1e-8)
    for row in rows:
        for key in (
            "hutchinson_seed",
            "hutchinson_distribution",
            "chi_net_method",
            "n_hutchinson",
            "value_probe_stderr",
        ):
            assert row[key] is None


def test_cv_trace_keeps_its_internal_loss_backwards():
    bundle, batches = _setup()
    opts = dict(
        model=bundle,
        revisions=["r"],
        eval_batches=batches,
        n_hutchinson=3,
        micro_batch_size=2,
        cross_pairs=[("a", "b")],
        chi_net_method="per_sequence_cv",
    )
    full = analyze(**opts)[0].rows
    selected = analyze(**opts, observables=["chi_net"])[0].rows
    for actual, ref in zip(selected, [r for r in full if r.observable == "chi_net"], strict=True):
        ref.wallclock_s = actual.wallclock_s
        assert actual == ref


def test_unrequested_position_still_checks_consistency(monkeypatch):
    bundle, batches = _setup()
    monkeypatch.setattr(mod, "chi_pos", lambda *_: 10.0)
    with pytest.warns(UserWarning, match="Cauchy-Schwarz"):
        result = analyze(
            model=bundle,
            revisions=["r"],
            eval_batches=batches,
            observables=["delta_loss", "chi_loss", "chi_net"],
            n_hutchinson=1,
        )[0]
    assert all(r.observable != "chi_pos" for r in result.rows)


@pytest.mark.parametrize(
    "names", [["delta_loss"], ["chi_loss_normalized", "chi_net_normalized"], ["chi_net"]]
)
def test_shift_and_index_guards_survive_selection(names):
    bundle, batches = _setup()
    bundle.loss_fn = mod.causal_lm_loss
    bundle.valid_mask_fn = lambda b, z: None
    batch = batches["a"]
    batch["input_ids"] = batch["labels"] = torch.tensor([[0, 1, 2, 1]]).expand(3, -1).clone()
    opts = dict(
        model=bundle, revisions=["r"], eval_batches={"a": batch}, observables=names, n_hutchinson=1
    )
    with pytest.raises(ValueError, match="unshifted"):
        analyze(**opts)
    batch["labels"] = batch["labels"].clone()
    batch["labels"][0, 0] = 4
    with pytest.raises((ValueError, RuntimeError), match="class"):
        analyze(**opts)


@pytest.mark.parametrize("names", [["chi_loss"], ["chi_net_normalized"]])
def test_stricter_mask_foreign_sentinel(names):
    bundle, batches = _setup()
    batches["a"]["labels"][0, 1] = -1
    with pytest.raises(ValueError, match="ignore_index=-1"):
        analyze(
            model=bundle, revisions=["r"], eval_batches=batches, observables=names, n_hutchinson=1
        )


def test_empty_selection_and_invalid_budget():
    bundle, batches = _setup()
    bundle.forward_fn = Mock(side_effect=AssertionError("empty selection ran the model"))
    assert not analyze(model=bundle, revisions=["r"], eval_batches=batches, observables=[])[0].rows
    with pytest.raises(ValueError, match="n_hutchinson"):
        analyze(
            model=bundle,
            revisions=["r"],
            eval_batches=batches,
            observables=["delta_loss"],
            n_hutchinson=0,
        )
