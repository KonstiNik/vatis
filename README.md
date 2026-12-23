# vatis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23475753.svg)](https://doi.org/10.5281/zenodo.23475753)

Compute  **Spectral Position** — and LNP observables `chi_loss`, `chi_net`, `chi_pos` — on **pretrained HF checkpoints** (Pythia, OLMo, GPT-NeoX), scaled across GPUs with DDP. Sister
package to [perspic](https://github.com/zincware/perspic), which computes the same quantities *during* Lightning
training; vatis is for when you want to probe existing checkpoints.

The LNP decomposition factors the linearized loss change into three terms —
**L**oss, **N**etwork, **P**osition:

```
δL  =  χ_loss · χ_net · χ_pos
```

## What you get

Per `(checkpoint, eval-batch)`, four scalars:

| observable   | symbol             | meaning                                            | cost |
|--------------|--------------------|----------------------------------------------------|------|
| `chi_loss`   | ‖∇_f L‖²           | steepness of the loss in output space              | free (closed form from logits) |
| `chi_net`    | Tr(JJᵀ)            | eNTK trace — how much weight updates move outputs  | the expensive one (Hutchinson) |
| `chi_pos`    | δL/(χ_loss·χ_net)  | spectral **position**: bulk (→1) vs tail (→0)      | combinator |
| `delta_loss` | ⟨∇_θ Lᴬ, ∇_θ Lᴮ⟩   | gradient alignment of two batches (A=B → ‖∇_θ L‖²) | 1–2 backwards |

With a checkpoint that carries its optimizer state, three of them can
additionally be measured on the optimizer's preconditioned kernel
(`delta_loss_P`, `chi_net_P`, `chi_pos_P`; `chi_loss` does not depend on the
kernel) — see
[Optimizer-aware measurement](#optimizer-aware-measurement).

## Setup

vatis recommends [uv](https://docs.astral.sh/uv/) for environment management —
set it up first. Needs Python 3.11+.

```bash
uv venv --python 3.11      # creates ./.venv with py3.11
source .venv/bin/activate  # then python/pytest/... just work
```

**To use vatis** (probe checkpoints, run `analyze`):

```bash
uv pip install .
```

Smoke-check it works (no GPU needed):

```bash
python -c "from vatis import analyze; print('vatis ready')"
```

**To develop vatis or run the test suite** — editable, adds pytest, ruff, mypy:

```bash
uv pip install -e ".[dev]"
pytest tests/unit -q          # the unit tier (GPU-only cases skip without CUDA)

# the cross-validation tier additionally compares against perspic (the
# unpublished sister package); skip this tier if you don't have it:
uv pip install -e /path/to/perspic
pytest tests/cross_validation -m cross_validation -q
```

The unit tier above is CPU-only, runs anywhere, and is the tier CI runs.

To run the example/benchmark scripts (they need matplotlib + tqdm, which the
package itself does not): `uv pip install ".[examples]"`.

## Quick start

```python
from vatis import analyze

analyze(
    model="EleutherAI/pythia-160m",
    revisions=["step1000", "step8000", "step143000"],
    eval_batches={"prose": prose_batch, "code": code_batch},
    cross_pairs=[("prose", "code")],   # adds δL(prose,code) + chi_pos, no extra backward
    cross_grad_storage="auto",         # offload cross-pair grads to host RAM on large models
    sink="results.parquet",
)
```

An eval batch is a dict with `input_ids` and `labels` (plus `attention_mask` if
the model takes one). The labels decide what enters the loss — a position counts
iff its label is not `-100` — and they are **pre-shifted**: `labels[:, i]` is
the target of `logits[:, i]`, i.e. `input_ids[:, i + 1]`, with the last position
`-100`. A batch collated the HuggingFace / TRL way (`labels` aligned with
`input_ids`, the model shifts) needs one line first:

```python
from vatis.data import shift_hf_labels

batch["labels"] = shift_hf_labels(batch["labels"])
```

Labels that are already shifted — what `transformers` calls `shift_labels` —
are in vatis's form and need no conversion. The shipped loss refuses labels that
are provably unshifted rather than scoring them one position off; it cannot
catch every case (a single labelled token at the very end of a sequence looks
the same in both conventions), so convert knowingly rather than rely on it
([`docs/SPEC.md` → Batch format and the label convention](docs/SPEC.md)).

`cross_grad_storage="auto"` (the default) lets cross-pair analysis scale to
models whose two full gradients won't co-reside on the GPU: it offloads the
cached gradients to host RAM and runs the dot on the CPU, while small models
stay fully on-device.

Runnable end-to-end (downloads pythia-14m; ~1 min on an RTX 3090 Ti):

```bash
python examples/pythia_sweep/run.py       # compute  → results.parquet + plots
python examples/pythia_sweep/evaluate.py  # analyze  → derived plots (zero vatis imports)
```

For a **production-scale** demonstration — the full LNP decomposition on a real
7B SFT checkpoint (`Olmo-3-7B-Think-SFT`) over real chat data, with
code-vs-English cross-pair analysis and wall-time / memory / GPU-activity
tracking — see [`examples/olmo_sft_analysis/`](examples/olmo_sft_analysis/README.md).

Models download to the HuggingFace cache (`~/.cache/huggingface` by default).
To relocate it, set `HF_HOME` in your shell or copy `.env.example` to `.env`
and edit it — the example scripts read it via `run_config.py`. SLURM benchmark
jobs are submitted with `examples/benchmark/submit.sh <script>.sbatch`, which
pulls `SBATCH_PARTITION`/`SBATCH_ACCOUNT` from the same `.env`.

## Optimizer-aware measurement

An optimizer with update `Δθ = −η P ∇L` trains on the effective kernel
`Θ_P = J P Jᵀ` rather than on the raw eNTK. Pass a diagonal `P` and vatis
measures the LNP triple on that kernel too, in the same pass and with no extra
backward:

| observable     | symbol                | meaning |
|----------------|-----------------------|---------|
| `delta_loss_P` | ∇_θ Lᴮ · P ∇_θ Lᴬ     | preconditioned gradient alignment |
| `chi_net_P`    | Tr(J P Jᵀ)            | trace of the effective kernel |
| `chi_pos_P`    | δL^P/(χ_loss·χ_net^P) | spectral position on the preconditioned kernel |

```python
from vatis import Analyzer, load_local_bundle

source = load_local_bundle(run_dir, "my_project.models:build_model")
analyzer = Analyzer(
    eval_batches={"train": source.batch_a_spec(), "val": val_batch},
    preconditioner=source.preconditioner(),  # AdamW: 1/(√v̂ + ε) per checkpoint; SGD: I
    cross_pairs=[("train", "val")],
    sink="results.parquet",
)
analyzer.run(source.model_specs())
```

`preconditioner` also accepts `"identity"` or any diagonal you build yourself
(`Preconditioner.from_diagonal(vector)`), which works with HF checkpoints as
well. The vector must be in the order of the gradient vatis flattens: the
concatenation of `ModelBundle.params`, each tensor flattened in its own
(row-major) order. For the hub loader that is `model.parameters()` order, in
which tied weights appear once; for a bundle it is `param_names.json` order.

Without the argument there are no P rows and no extra cost. One thing does
differ from earlier releases either way: for a given `seed`, `chi_net` and
`chi_pos` with the default Rademacher probes come out as a different draw,
because the Hutchinson probes are now drawn differently (see the
[changelog](CHANGELOG.md)). A run with at most 32 sequences and no explicit
`chi_net_method` also uses a different estimator now (see "Choosing the χ_net
estimator"). `chi_loss` and `delta_loss` are unchanged.

Three things to know before using it:

- **AdamW's `P` is read from vatis's own checkpoint-bundle format only** — a run
  directory with weights, `optim.pt` and the update batch per checkpoint
  ([`docs/SPEC.md` → Native checkpoint bundles](docs/SPEC.md)). There is no
  loader yet for optimizer states published with hub checkpoints.
- **`delta_loss_P` is not the first-order loss change of the AdamW step.** `P`
  is the geometry factor only: momentum and weight decay are excluded, and it is
  built from the second moment *before* the step
  ([`docs/SPEC.md` → What `delta_loss_P` is not](docs/SPEC.md)). The step that
  was taken has its own rows, `loss_change_first_order*` — see the next section.
- Coordinates that never received a non-zero gradient sit at `P = 1/ε` and can
  dominate `chi_net_P` — on held-out data, and equally on the update batch
  itself when it contains a token the run has not seen before (`P` is the
  pre-step one). Nothing is clipped; instead every AdamW row comes with a
  `delta_loss_P_capped` / `chi_net_P_capped` companion giving the part that
  those coordinates contribute, so you can see when a value is carried by a
  handful of untouched coordinates
  ([`docs/SPEC.md` → Coordinates at the ceiling](docs/SPEC.md)).

## The step that was taken

`delta_loss_P` answers a question about geometry. To measure how the loss
responds, to first order, to the update the optimizer really applied at a
checkpoint — momentum, weight decay and the step's own second-moment update
included — pass `update_response`:

```python
analyzer = Analyzer(
    eval_batches={"train": source.batch_a_spec(), "val": val_batch},
    update_response=source.update_response(),   # needs the update batch among the eval batches
    sink="results.parquet",
)
analyzer.run(source.model_specs())
```

| observable | meaning |
|------------|---------|
| `loss_change_first_order` | ∇_θ Lᴮ · (θ_{t+1} − θ_t), with the update rebuilt from the optimizer state saved before the step |
| `loss_change_first_order_grad` / `_hist` / `_wd` | its three parts: the step's own gradient, the gradient history (momentum), weight decay |
| `loss_change_first_order_weights` | the same dot product from the two stored weight files |
| `loss_change` | L_B(θ_{t+1}) − L_B(θ_t), the realized change |
| `loss_change_residual` | `loss_change − loss_change_first_order_weights` |
| `update_lr`, `update_clip_factor` | the learning rate the step applied and the factor its gradient was clipped by (1 if not clipped), on the update batch's own pair |
| `update_lr_min`, `update_lr_max` | written instead of `update_lr` when parameter groups have different learning rates: the smallest and the largest |

The rows sit on the pair (update batch, `B`) for every eval batch `B`. They are
loss changes — learning rate included, negative when the loss falls — for
AdamW, Adam and SGD bundles, at every checkpoint including step 0.
`loss_change_first_order_weights`, `loss_change` and `loss_change_residual`
need the next step in the bundle and **fp32 weight files loaded as fp32**; with
bf16 files (or `load_local_bundle(dtype="bf16")`) they are skipped with a
warning, because the difference of two rounded sets of weights is mostly
rounding.

Three things to know before using it:

- **Gradient clipping has to be stated.** It changes the update and leaves no
  trace in the saved optimizer state, so vatis never assumes it either way. A
  bundle whose `metadata.json` records `gradient_clip_val` (null, or a value
  with `gradient_clip_algorithm: "norm"`) is read as recorded; otherwise
  `update_response()` refuses until you pass `clip_grad_norm=None` or
  `clip_grad_norm=<max norm>`.
- **The gradient is recomputed, not read.** The rows describe the step taken
  only if one optimizer step on the stored batch at the stored weights is what
  the run did (no dropout, the same loss, token-weighted gradient
  accumulation). Where the realized rows exist, `loss_change_first_order` and
  `loss_change_first_order_weights` must agree; if they do not, that assumption
  fails for your bundle
  ([`docs/SPEC.md` → The response to the update that was taken](docs/SPEC.md)).
  "Agree" means to about `1e-5` relative: on the fp32 bundles measured here
  (an 11M-parameter Llama, AdamW and SGD) the two differ by `1e-8` to `1.5e-5`.
  It is worse only for a step far below the resolution of fp32 weights: at the
  first warm-up step of the SGD run (learning rate `1e-5`) the stored weights
  lost 1.6% of the step.
- **Small residuals are noise.** `loss_change_residual` cannot be resolved
  below the round-off of the fp32 forward pass. That floor was `1e-8` to `1e-7`
  for this model with batches of 32 × 512 and 8 × 512 tokens; it depends on the
  model and the batch size. To measure your own, evaluate
  `L_B(θ_{t+1}) − L_B(θ_t)` at a couple of steps with the whole model cast to
  fp64 and compare it with the `loss_change` row: their difference is the floor.

### Step alignment

Add `step_alignment=True` to the analyzer above to measure how the replayed
step lines up with each evaluation gradient. This requires Hutchinson and a
complete pre-step bundle for AdamW, Adam without decay, or SGD without decay
(with or without momentum). Use a shared learning rate across groups and
positive β₂ for Adam. One checkpoint suffices.

The analyzer writes `update_norm`, `update_norm_Pinv`, `update_grad_cosine`
and `kappa_P`, plus `_data` variants excluding direct AdamW decay. Negative
alignment means descent to first order. The step's diagonal also gives
`delta_loss_P`, `chi_net_P` and `chi_pos_P`, including at initialization.
To compare both diagonals, also pass `preconditioner=source.preconditioner()`.
**Include `preconditioner` in the pivot key** to separate the stored and step
rows. See [Step alignment](docs/SPEC.md#step-alignment) for the formulas,
additional columns and a pivot example.

### Offline history kernel

With step alignment enabled, add `history=HistoryKernel("full", source=source)`
from `vatis.history` to measure the momentum-weighted virtual batch. Select
complete targets with `steps=`. Earlier lags need only weights, the actual
update batch and step metadata. Every lag uses the target step's P.

The analyzer reports gain, loss size, trace, self-position and signed
cross-position for each eval batch. Positive cross-position means descent.
Add `coherence=True` to `HistoryKernel` for gradient coherence. Use
`HistoryKernel("current", tail="repeat")` with a single complete checkpoint
to approximate earlier sizes and clipping by the current batch. All methods
retain the actual data moment. See [Offline history kernel](docs/SPEC.md#offline-history-kernel)
for frozen and partial estimates, assumptions and how to reuse the measured
scalars. Include `history_method` in the key when comparing methods.

Set `include_weight_decay=True` on any history method to report positions
for the full AdamW step alongside the data positions. `decay_response`
isolates the direct signed effect of shrinkage on each probe. Positive
values predict descent for a positive learning rate. See
[Decoupled weight decay](docs/SPEC.md#decoupled-weight-decay-in-the-history-kernel)
for the single-row normalization and offline reductions.

## Selecting raw observables

Use `observables` in `Analyzer` or `analyze()` to limit both computation and
output. For example, to measure a gradient product between two batches
without estimating a trace, run

```python
from vatis import Analyzer

products = Analyzer(
    eval_batches={"a": batch_a, "b": batch_b},
    cross_pairs=[("a", "b")],
    observables=["delta_loss"],
).run([(bundle, "step0")])
```

This returns both self products and the cross product. For just the two
normalized factors use `observables=["chi_loss_normalized", "chi_net_normalized"]`.
With the default Hutchinson estimator this skips the ordinary gradient
backward and its cache. Requesting `chi_pos` computes all three components.
Calls configured with a preconditioner or update response keep the full
measurement path. See [Selecting raw observables](docs/SPEC.md#selecting-raw-observables).

## Output

The Parquet file has one row per `(checkpoint, batch_a, batch_b, preconditioner,
observable)`. By default `chi_loss` and `chi_net` are written both unnormalized and as
`_normalized`. Load with pandas/pyarrow and pivot on `observable` to get one
line per checkpoint and batch pair with all values side by side (recipe in the
spec); the `preconditioner` column says which `P` the `_P` values used. The
schema is the contract between vatis and any downstream analysis — see
[`docs/SPEC.md` → Result format](docs/SPEC.md).

Each row also says how it was obtained and how far to trust it:

| column | meaning |
|---|---|
| `chi_net_method` | the `χ_net` estimator that ran (`hutchinson` / `per_sequence_cv`) |
| `n_ranks` | number of processes of the run; a multi-rank `χ_net` depends on it |
| `preconditioner_eps`, `preconditioner_beta2` | `ε` and `β2` of an AdamW `P` (null on other rows) |
| `preconditioner_capped_fraction` | fraction of the coordinates of `P` at its ceiling (`1/ε` for AdamW; null without a ceiling) |
| `value_probe_stderr` | standard error of `value` from the random probes (null for `chi_loss` / `delta_loss`, which are not sampled, and with a single probe) |
| `micro_batch_size` | the micro-batch size of the run; the sampled values and their standard error are specific to it |
| `hutchinson_distribution` | the distribution of the probes (`rademacher` / `gaussian`) |

When a raw request skips the trace, `chi_net_method`, `n_hutchinson`,
`hutchinson_distribution`, `hutchinson_seed` and `value_probe_stderr` are null.

`value_probe_stderr` is the probe sampling error of that run — same batch, same
micro-batch cut. It is not a data-sampling error, and for `chi_pos` and cross
pairs it is a first-order propagation
([`docs/SPEC.md` → Standard error of the sampled values](docs/SPEC.md)). Files
written before these columns existed still load; `vatis.sinks.read_results`
returns old and new files in one column set.

## Multi-GPU

```bash
python -m vatis run --model EleutherAI/pythia-160m --revisions step1000 step2000 \
    --eval-batch val=batch.pt --sink results.parquet --num-gpus 4
```

Wraps `torchrun`; each rank takes a batch shard and accumulators are all-reduced
once per `(checkpoint, batch)`. `micro_batch_size` trades memory against
noise — see [below](#micro_batch_size-is-not-only-a-memory-setting).

The sampled values of a multi-GPU run — `chi_net`, `chi_pos` and their `_P`
counterparts — depend on the `seed` **and on the number of ranks**: every rank
draws its own Hutchinson probe stream for its own shard, so the same seed gives
a different (equally valid, unbiased) estimate at 1, 2 or 4 ranks. Multi-rank
values for a given seed also differ from every earlier vatis version, which
seeded all ranks identically. `chi_loss` and `delta_loss` depend on neither.

## Choosing the χ_net estimator

The default is `hutchinson` at every batch size. `per_sequence_cv` adds a
control variate built from one extra backward per sequence; select it with
`chi_net_method="per_sequence_cv"`. Through 0.2.x it was selected automatically
for B ≤ 32.

What the committed data show: in the accuracy sweep
(`examples/benchmark/accuracy/accuracy_pythia-14m.json`: Pythia-14m, `B = 8`,
sequence length 64, `micro_batch_size = 8`, 100 seeds per setting, both
estimators run with the same seeds and therefore the same probes) the two
estimators return practically the same value for every seed — they differ by
at most 0.2% of one standard deviation at every `n_hutchinson` from 1 to 64 —
so their spread is the same. (The file was regenerated in November 2026 with
the current probe draw, on an RTX 3090 Ti; the June file showed the same.) The single-seed Pythia-160m table
(`examples/benchmark/single_gpu/results_pythia-160m.md`; a synthetic random-token
batch, the whole batch as one micro-batch) agrees: `chi_net`
matches to the five digits it prints at `B` = 4, 8 and 16. `chi_pos` is of order
1e-7 in both, so the loss direction carries almost none of the trace and the
control-variate correction is negligible there. On the untrained toy fixture a
comment in `tests/unit/test_chi_net.py` records that the control variate removes
well under 1% of the standard deviation. There is no committed
comparison of the two estimators' variance at `micro_batch_size = 1` on a model
larger than 1.25M parameters, and none in the high-`chi_pos` regime where the
correction is expected to matter.

Cost: per micro-batch of `M` sequences, `per_sequence_cv` runs one forward and
`n_h + M` backwards; `hutchinson` runs `n_h` forwards and `n_h` backwards. In
the committed Pythia-160m table (`B` = 4, 8, 16, measured with the whole batch
as one micro-batch) the wall-clock of the two is about equal at 32 probes,
`per_sequence_cv` is slower at 8 probes and faster at 128, and its peak memory
is higher (4.5–6.2 GB against 3.4–4.4 GB). Run time and memory at other
micro-batch sizes and on larger models have not been measured.

## `micro_batch_size` is not only a memory setting

One Hutchinson probe spans the whole micro-batch, and the cross-terms between
its sequences add noise. `chi_net` (and `chi_pos` and the `_P` values built on
it) stays unbiased, but at fixed `n_hutchinson` its variance grows about
linearly with the micro-batch size, for both estimators, with a slope that
depends on the model. Measured in a single process at `B = 8`,
`n_hutchinson = 4`, relative to `micro_batch_size=1`:

| model | micro-batch 2 | micro-batch 4 | micro-batch 8 |
|---|---|---|---|
| toy transformer, trained | ×1.7 | ×3.4 | ×6.5 |
| `SimpleStories-1.25M` (pretrained hub model) | ×1.1 | ×1.6 | ×1.9 |
| toy transformer, untrained | ×2.3 | ×5.2 | ×10.6 |

These are three small CPU test models (≤ 1.25M parameters); nothing larger has
been measured, so do not read a number for your model off this table.

- The default `micro_batch_size=1` is the least noisy setting.
- The variance is proportional to `1/n_hutchinson`. If you raise
  `micro_batch_size` for speed, raising `n_hutchinson` by the same factor keeps
  the number of probe backwards unchanged and — on the trained toy and the hub
  model above, not quite on the untrained toy — at least restores the noise
  level.
- A multi-GPU run shards the batch before micro-batching, so at
  `micro_batch_size > 1` its noise differs from a single-process run's
  ([`docs/SPEC.md` → Probe vector details](docs/SPEC.md)).

## Learn more

- [`docs/SPEC.md`](docs/SPEC.md) — full spec: architecture, public API, result
  format, distributed semantics, scope.
- [`examples/`](examples/README.md) — runnable sweeps plus the single-GPU /
  DDP-scaling / accuracy benchmarks under `examples/benchmark/`; start with the
  index, `examples/README.md`.
  `examples/adamw_vs_sgd_reconstruction/` uses the rows of the step that was
  taken on a real bundle (a small check on one run, with its measured table);
  `examples/benchmark/update_response/` measures what those rows cost.
- The LNP decomposition is derived in the paper:
  [arXiv:2605.31244](https://arxiv.org/abs/2605.31244).
```