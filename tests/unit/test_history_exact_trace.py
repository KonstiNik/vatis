"""One random sign probe gives the exact nonlinear history trace on this fixture.

Each scored input token occurs once per batch. For squared lookup logits,
each Jacobian row uses a distinct parameter with derivative 2*w. Thus J P J^T
is diagonal within a batch. Across steps the same parameters recur, so the
history quadratic form still has cross terms.
"""

import json
import math
import weakref

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from vatis import Analyzer, load_local_bundle
from vatis.history import HistoryKernel


class _SquaredLookup(torch.nn.Module):
    def __init__(self, _metadata=None):
        super().__init__()
        self.w = torch.nn.Parameter(torch.linspace(-1.6, 1.4, 36).reshape(6, 6))

    def forward(self, tokens):
        return self.w[tokens].square()


def _statistics(w, tokens, p):
    """Direct derivatives of token-mean CE. Token zero is ignored as a label."""
    src, dst = tokens[:, :-1].flatten(), tokens[:, 1:].flatten()
    src, dst = src[dst != 0], dst[dst != 0]
    assert len(set(src.tolist())) == len(src)
    u = (w[src].square().softmax(-1) - F.one_hot(dst, 6)) / len(src)
    g = torch.zeros_like(w)
    g[src] = 2 * w[src] * u
    return g, u.square().sum(), (4 * w[src].square() * p[src]).sum()


@pytest.mark.parametrize(
    ("adam", "rate"),
    [(False, 0.0), (True, 0.0), (True, 0.2)],
    ids=["sgd_momentum", "adamw_no_decay", "adamw"],
)
@pytest.mark.parametrize("zero_lr", [False, True])
@pytest.mark.parametrize("include_decay", [False, True])
def test_native_target_with_only_weights_and_batches_at_past_steps(
    tmp_path, adam, rate, zero_lr, include_decay
):
    """No earlier optimizer states or successor, with unrelated U,V eval batches."""
    tokens = torch.tensor([[[1, 2, 3], [4, 5, 0]], [[5, 2, 1], [4, 3, 5]], [[2, 5, 1], [3, 4, 0]]])
    t = len(tokens) - 1
    beta, clip = 0.82, 0.4
    model = _SquaredLookup()
    if adam:
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.03, betas=(beta, 0.94), eps=0.002, weight_decay=rate
        )
    else:
        opt = torch.optim.SGD(model.parameters(), lr=0.15, momentum=beta)
    metadata = {
        "schema_version": 1,
        "optimizer": "adamw" if adam else "sgd",
        "model_config": {"vocab_size": 6},
        "B_train": 2,
        "seq_len": 3,
        "weight_dtype": "fp32",
        "gradient_clip_algorithm": "norm",
        "gradient_clip_val": clip,
        "mask_pad_in_loss": True,
        "loss_ignore_index": 0,
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    (tmp_path / "param_names.json").write_text('[["w",[6,6]]]')
    weights = []
    for i, ids in enumerate(tokens):
        path = tmp_path / "checkpoints" / f"step_{i:08d}"
        path.mkdir(parents=True)
        weights.append(model.w.detach().double().clone())
        save_file(model.state_dict(), path / "model.safetensors")
        np.save(path / "batch_a.npy", ids.numpy())
        if i == t:
            if zero_lr:
                opt.param_groups[0]["lr"] = 0.0
            torch.save(opt.state_dict(), path / "optim.pt")
        opt.zero_grad()
        loss = F.cross_entropy(
            model(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten(), ignore_index=0
        )
        meta = {
            "step": i,
            "lr": opt.param_groups[0]["lr"],
            "train_loss": loss.item(),
            "tokens_seen": 4 * i,
            "wall_time": 0.0,
        }
        (path / "meta.json").write_text(json.dumps(meta))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()

    # Build P from torch's actual post-step state. Sum the data direction
    # directly from the batches, independently of the saved momentum buffer.
    p = torch.ones_like(weights[0])
    if adam:
        v = opt.state[model.w]["exp_avg_sq"].double()
        p = ((v / (1 - 0.94 ** (t + 1))).sqrt() + 0.002).reciprocal()
    h = torch.zeros_like(p)
    gain = loss_size = trace = grad_size = 0.0
    for i, (w, ids) in enumerate(zip(weights, tokens, strict=True)):
        g, size, net = _statistics(w, ids, p)
        mass = beta ** (t - i)
        if adam:
            mass *= (1 - beta) / (1 - beta ** (t + 1))
        mass *= min(1.0, clip / (g.norm().item() + 1e-6))
        h += mass * g
        gain += mass
        loss_size += mass * size
        trace += mass * net
        grad_size += mass * (p * g.square()).sum()
    energy = (p * h.square()).sum()

    live = weakref.WeakSet()

    def factory(metadata):
        instance = _SquaredLookup(metadata)
        live.add(instance)
        # Retain the target, but release a past model before loading the next.
        assert len(live) <= 2
        return instance

    src = load_local_bundle(tmp_path, factory, steps=[t], dtype="fp32")
    inputs = {"U": torch.tensor([[4, 2, 5]]), "V": torch.tensor([[5, 4, 1]])}
    batches = {name: {"input_ids": x[:, :-1], "labels": x[:, 1:]} for name, x in inputs.items()}
    result = Analyzer(
        eval_batches={**batches, "T": src.batch_a_spec()},
        cross_pairs=[("U", "V")],
        update_response=src.update_response(realized=False),
        step_alignment=True,
        history=HistoryKernel(
            "full", source=src, coherence=True, include_weight_decay=include_decay
        ),
        n_hutchinson=1,
        micro_batch_size=1,
        dtype="fp32",
    ).run(src.model_specs())[0]
    # U,V share an input, but neither supplied the target update. Their
    # cross-pair must still use the same P that the history used.
    gu, lu, nu = _statistics(weights[-1], inputs["U"], p)
    gv, lv, nv = _statistics(weights[-1], inputs["V"], p)
    cross = (gu * p * gv).sum() / (lu * nu * lv * nv).sqrt()
    [pair] = [
        r for r in result.rows if (r.batch_a, r.batch_b, r.observable) == ("U", "V", "chi_pos_P")
    ]
    assert pair.value == pytest.approx(float(cross), rel=1e-5, abs=1e-8)
    observed = {(r.observable, r.batch_b): r.value for r in result.rows if r.batch_a == "T"}
    assert 0 < observed["update_clip_factor", "T"] < 1
    expected = {
        "history_energy": energy,
        "history_grad_sq_P": grad_size,
        "history_gain": gain,
        "history_loss_size": loss_size,
        "history_net_size_P": trace,
        "history_pos_self": energy / (loss_size * trace),
        "history_coherence": energy / (gain * grad_size),
    }
    if include_decay:
        # Direct decay uses only the target weights. Its contribution is
        # neither clipped nor averaged with past batches.
        decay = rate * weights[-1]
        q = (decay / p.sqrt()).norm()
        budget = (loss_size * trace).sqrt()
        direction = p * h + decay
        full_energy = (direction / p.sqrt()).square().sum()
        expected.update(
            decay_size=q,
            decay_size_ratio=q / budget,
            history_energy_wd=full_energy,
            history_pos_self_wd=full_energy / (budget + q).square(),
        )
        if rate == 0:
            assert observed["history_pos_self_wd", "T"] == observed["history_pos_self", "T"]
            ratios = [r for r in result.rows if r.observable == "decay_pos_cross"]
            assert len(ratios) == 3
            assert all(
                math.isnan(r.value) and r.undefined_reason == "zero_decay_size" for r in ratios
            )
    else:
        assert ("history_pos_self_wd", "T") not in observed
    for key, value in expected.items():
        assert observed[key, "T"] == pytest.approx(float(value), rel=1e-5, abs=1e-8)
    for probe, ids in {**inputs, "T": tokens[-1]}.items():
        g, size, net = _statistics(weights[-1], ids, p)
        response = (g * p * h).sum()
        assert observed["history_response", probe] == pytest.approx(
            float(response), rel=1e-5, abs=1e-8
        )
        position = response / (size * net * loss_size * trace).sqrt()
        assert observed["history_pos_cross", probe] == pytest.approx(
            float(position), rel=1e-5, abs=1e-8
        )
        if include_decay:
            probe_size = (size * net).sqrt()
            signed = (g * decay).sum()
            total = (g * direction).sum()
            augmented = total / (probe_size * (budget + q))
            for name, value in (
                ("decay_response", signed),
                ("history_response_wd", total),
                ("history_pos_cross_wd", augmented),
            ):
                assert observed[name, probe] == pytest.approx(float(value), rel=1e-5, abs=1e-8)
            if rate:
                assert observed["decay_pos_cross", probe] == pytest.approx(
                    float(signed / (probe_size * q)), rel=1e-5, abs=1e-8
                )
            else:
                assert (
                    observed["history_pos_cross_wd", probe] == observed["history_pos_cross", probe]
                )
