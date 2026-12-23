# Changelog

All notable changes to vatis are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims
to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `HistoryKernel(..., include_weight_decay=True)` reports the signed
  decoupled decay response, its size and full-step positions alongside
  the data history. All four methods reuse the same target products.
- Optional `history=HistoryKernel(...)` with step alignment measures the
  data update's virtual batch using the target step P. Includes full, current,
  frozen and partial history, optional gradient coherence, a lightweight lag
  reader and reusable scalar inputs in memory and Parquet.
- `Analyzer` and `analyze()` accept `step_alignment=True` with `update_response`
  to measure the replayed step's preconditioner, lengths and signed alignments,
  including data-only variants. Stored and step diagonals share Hutchinson probes.
- **Optimizer-aware measurement (preconditioned observables).** `Analyzer` / `analyze()` gained **`preconditioner`**
  (`None` | `"identity"` | `Preconditioner` | `callable(checkpoint_id)`). With a
  diagonal `P`, three more observables are measured on the effective kernel
  `Θ_P = J P Jᵀ` in the same pass, with no extra backward: `delta_loss_P`,
  `chi_net_P`, `chi_pos_P`. Supported by both `χ_net` estimators, cross pairs
  and DDP. `P = I` reproduces the raw triple.
- `vatis.Preconditioner` (`identity`, `from_diagonal`, `adamw`) and
  `vatis.core.preconditioner.epsilon_cap_mask`.
- **Native checkpoint bundles**: `vatis.load_local_bundle(run_dir,
  model_factory)` reads a run directory holding weights, the pre-step
  `torch.optim` state and the update batch per checkpoint, and exposes the
  optimizer state flattened in one canonical parameter order
  (`vatis.core.param_layout.ParameterLayout`). `source.adamw_preconditioner()`
  builds `P = diag(1/(√v̂ + ε))` per checkpoint; `source.preconditioner()` picks
  the geometry factor from the saved optimizer state — that AdamW `P`, or `P = I`
  under the descriptor `"sgd"` for a bundle written by `torch.optim.SGD`.
  A checkpoint whose directory step differs from its optimizer state's own step
  counter is refused (`BundleSchemaError`); both methods take
  `on_step_mismatch="warn"` to build `P` from the saved counter with a warning
  instead (default `"raise"`). A state whose param groups have different
  learning rates is refused as well: `P` leaves the rate out, which is only
  sound when every parameter has the same one.
- **`delta_loss_P_capped` / `chi_net_P_capped`** rows next to the AdamW P
  observables: the part contributed by coordinates at the `1/ε` ceiling of `P`
  (second moment still zero). A few such coordinates can carry nearly all of a
  P observable — on held-out tokens, or on an update batch containing a token
  the run has not seen before — and these rows make that visible per value
  instead of clipping `P`.
- **The response to the update that was taken.** `Analyzer` / `analyze()`
  gained **`update_response`** (`callable(checkpoint_id)`; for a bundle
  `source.update_response()`). For every eval batch `B` it adds the first-order
  loss change under the update the optimizer applied at the checkpoint's step,
  `∇L^B · (θ_{t+1} − θ_t)`, rebuilt from the pre-step optimizer state and split
  into three parts: `loss_change_first_order_grad` (the step's own gradient, through
  the second moment *after* it absorbed that gradient), `loss_change_first_order_hist`
  (momentum history), `loss_change_first_order_wd` (weight decay), and their sum
  `loss_change_first_order`. Covered: `torch.optim.AdamW`, `Adam` and `SGD`, with
  per-group learning rates and weight decays, at every checkpoint including
  step 0; other optimizers, `amsgrad` and `maximize` are refused. Where a
  bundle holds consecutive steps with fp32 weight files, three more rows are
  measured: `loss_change_first_order_weights` (the same dot product from the stored
  weight difference), `loss_change` (the realized change) and
  `loss_change_residual`; with bf16 weight files these are skipped with a
  warning. Gradient clipping is never assumed: it is read from `metadata.json`
  (`gradient_clip_val`, `gradient_clip_algorithm`) or stated with
  `update_response(clip_grad_norm=...)`, and a bundle that says neither is
  refused. Also refused: a parameter that receives no gradient on the update
  batch while the saved state would move it (torch skips it or not depending on
  how the loop cleared gradients, which a bundle does not record), and a source
  opened with `allow_unlisted_params` whose model has unlisted parameters,
  unless `update_response(unlisted_params_frozen=True)` confirms they were not
  trained. The realized rows are also skipped when the source loads the weights
  as bf16 / fp16, and — for a rule built by hand — whenever the model at
  either end of the step holds its parameters narrower than fp32. An update
  batch on which no backward pass runs (no valid token) is refused. The
  learning rate and the clip factor of each step are
  written as rows too (`update_lr` — or `update_lr_min` / `update_lr_max` when
  parameter groups have different rates — and `update_clip_factor`).
  On all of these rows the run-setting columns are filled as on every other
  row, and `preconditioner_eps` / `_beta2` / `_capped_fraction` and
  `value_probe_stderr` are null (an `adamw_update` row is not a row of an AdamW
  `P`, and nothing in it is sampled).
  No extra backward; no result-file column was added (the rows are new
  `observable` values, tagged `"adamw_update"` / `"adam_update"` /
  `"sgd_update"` or `"none"` in the `preconditioner` column).
- `vatis.core.update_response` (`OptimizerUpdate`, `AdamHyper`, `SGDHyper`):
  the update rule on its own, usable with any `ModelBundle`.
- `examples/adamw_vs_sgd_reconstruction/` (`run.py` + `evaluate.py`): for a few steps
  of an AdamW bundle, how well the optimizer's rule, the SGD rule applied to
  the same step and `−η · delta_loss_P` reconstruct the first-order loss change
  of the step that was taken, with the table and figure of one 11M-parameter
  run. `examples/benchmark/update_response/`: what those rows cost in
  wall-clock and peak memory on the CPU and on a GPU (no extra backward pass;
  two forward passes per micro-batch for the realized rows; one more
  parameter-sized vector per evaluation batch).
- Parquet rows carry a **`preconditioner`** column (appended last): `"none"` on
  raw rows, the `P` descriptor on the new rows.
- **Eight more result columns**, appended after `preconditioner`; null where one
  does not apply to a row. No existing column or value changes.
  - `chi_net_method` (str): the `χ_net` estimator that ran for the row's batch.
  - `n_ranks` (int32): the number of processes (DDP world size) of the run.
  - `preconditioner_eps`, `preconditioner_beta2` (float64): `ε` and `β2` of an
    AdamW `P`, on the rows computed with it.
  - `preconditioner_capped_fraction` (float64): the fraction of the coordinates
    of `P` at its ceiling (`1/ε` for AdamW), on the rows computed with it.
  - `value_probe_stderr` (float64): the standard error of `value` under the draw of
    the Hutchinson probes, on `chi_net`, `chi_net_normalized`, `chi_pos` and
    their `_P` / `_P_capped` counterparts, self and cross pairs; null on
    `chi_loss` / `delta_loss` rows and with `n_hutchinson = 1`. It is the probe
    sampling error at the micro-batch cut and rank count of the run, not a
    data-sampling error; for `chi_pos` and cross pairs it is a first-order
    propagation (`docs/SPEC.md` → "Standard error of the sampled values").
  - `micro_batch_size` (int32): the `micro_batch_size` the run was made with.
  - `hutchinson_distribution` (str): the distribution the probes were drawn
    from (`rademacher` / `gaussian`).

  `chi_net_method`, `n_ranks`, `micro_batch_size` and `hutchinson_distribution`
  describe the run and are on every row when a trace runs, like `n_hutchinson`.
- `vatis.sinks.read_results(path_or_paths)`: reads result files of any earlier
  column set into the current one (and concatenates several), so files written
  before a column existed stay usable next to new ones.
- `ChiNetResult.chi_net_var` / `chi_net_p_var` / `chi_net_p_capped_var`: the
  estimators' own variance of each estimate (sum over micro-batches of the
  per-probe sample variance over `n_hutchinson`). `Preconditioner.eps`,
  `.beta2` (set by `Preconditioner.adamw`) and `.capped_fraction()`.
- A warning when a published `chi_pos` / `chi_pos_P` leaves `[−1, 1]` by more
  than 0.5 (a Cauchy–Schwarz violation, i.e. inconsistent inputs such as a
  sum-reduced `loss_fn`).
- `golden` test tier (`pytest -m golden`): trains a tiny transformer, writes a
  bundle, runs the raw and preconditioned observables end to end.
- New hard dependency: `safetensors` (to read bundle weights).
- `analyze()` accepts `ignore_index` (default `-100`) and passes it to
  `Analyzer`, which already did.
- `vatis.data.shift_hf_labels(labels)`: converts HuggingFace / TRL-style labels
  (aligned with `input_ids`, shifted by the model) to the pre-shifted labels
  vatis expects, with the same one-position shift `transformers`' causal-LM loss
  applies. The label convention is now documented in `docs/SPEC.md` ("Batch
  format and the label convention") and the README.
- Checkpoint bundles: two optional `metadata.json` fields, `mask_pad_in_loss`
  (bool) and `loss_ignore_index` (int or null), record whether the training loss
  ignored a target id. Exposed as `BundleMetadata.loss_ignore_index` and
  `LocalBundleSource.loss_ignore_index`.

### Changed (breaking)
The labels are the single source of truth for what enters the loss
(`docs/SPEC.md`: "Batch format and the label convention", "Loss handling",
"Native checkpoint bundles"). For code that ran before:
- **A `valid_mask_fn` stricter than the labels now restricts the loss**, so `delta_loss` and `chi_pos` (and `chi_net` under `per_sequence_cv`) change for such a mask. *To do:* nothing if the restricted loss is what the mask meant; the result now equals the same restriction written into the labels.
- **A loss that cannot be verified under a stricter mask raises** a `ValueError` (it still depends on a rejected position, or no gradient reaches the logits it was handed). *To do:* make `loss_fn` read its targets from the batch, honour `ignore_index`, and compute the loss from its `logits` argument.
- **The analyzer's `ignore_index` must be the value `loss_fn` ignores.** With a different value and a stricter mask the run is refused with a message naming the value (it used to work when the mask happened to equal that loss's own ignore mark). *To do:* pass `ignore_index=<that value>` to `Analyzer(...)` or `analyze(...)` (which now accepts it).
- **A direct `PerSequenceControlVariateEstimator.compute` call raises** a `ValueError` when `loss_fn` counts positions its `valid_mask_fn` rejects (it used to return a biased `chi_net`). *To do:* write the mask into the labels the loss reads, as `Analyzer` does.
- **Unshifted (HuggingFace / TRL-style) labels are refused** by the shipped `causal_lm_loss` when they are provably unshifted (they used to be scored one position off). *To do:* `batch["labels"] = vatis.data.shift_hf_labels(batch["labels"])`.
- **The update-batch rows of a bundle that records pad masking change**: `batch_a` ignores the targets equal to the recorded `loss_ignore_index` (they used to be counted), and `examples/optimizer_aware_llama/run.py` scores its held-out batches the same way. *To do:* re-run analyses of such bundles; bundles without the two fields are read exactly as before.
- **Contradictory or impossible pad metadata is refused** with `BundleSchemaError` when the bundle is opened, also for uses that never touch the update batch (`mask_pad_in_loss: true` without an index, an index without it, a wrong JSON type, a negative index or one not below the model config's `vocab_size`). *To do:* correct the two fields in `metadata.json`; "Repairing contradictory pad fields" in the SPEC says how, including how the recorded `train_loss` settles which entry is wrong.

The default estimator:
- **The default `chi_net` estimator is `hutchinson` at every batch size.** Without an explicit `chi_net_method`, a batch of at most 32 sequences used to select `per_sequence_cv`. Such runs now leave out the control-variate correction, so `chi_net` and `chi_pos` (and their `_P` rows) change; where the two estimators were compared on the same probes (the committed Pythia-14m and Pythia-160m results, where `chi_pos` is of order 1e-7) they agreed to about four digits or better. Cost: `hutchinson` runs a forward for every probe and no per-sequence backwards; in the committed Pythia-160m table (measured with the whole batch as one micro-batch) the wall-clock of the two is about equal at 32 probes and `hutchinson` needs less peak memory; other micro-batch sizes and larger models have not been measured. The control variate has not shown a lower variance in any committed measurement (README, "Choosing the χ_net estimator"). Result files written by 0.2.x do not record which estimator produced them; from this release every row of a run with traces carries it in the `chi_net_method` column (see "Added"). *To do:* pass `chi_net_method="per_sequence_cv"` (CLI: `--chi-net-method per_sequence_cv`) to keep the previous estimator. That restores the estimator, not the 0.2.x numbers: the probe draw changed in this release as well (see "Changed").

### Changed
- Explicit raw `observables` selections in `Analyzer` and `analyze()` skip
  unnecessary gradients, loss factors and trace estimates. With no trace,
  the probe count, method, distribution, seed and probe error are null.
  Default and optimizer-aware runs retain their existing measurements.
- **Hutchinson probes are drawn on the CPU** and copied to the device, so a seed
  now identifies one probe set on every device, and the default Rademacher draw
  is bit-packed. Consequence: for a given `seed`, `chi_net` (and therefore
  `chi_pos`) with Rademacher probes is a *different draw* than in 0.2.x — same
  estimator, same expectation, different random numbers (a run that relied on
  the default estimator with at most 32 sequences also changes estimator, see
  "Changed (breaking)"). `chi_loss` and
  `delta_loss` are bit-identical to 0.2.x, and so is `chi_net` with Gaussian
  probes on a CPU run. `make_probe` refuses a CUDA generator.
- **Multi-rank (DDP) runs draw different Hutchinson probes for a given `seed`**:
  rank 0 keeps the per-call stream, every other rank now has its own (see
  "Fixed"). `chi_net`, `chi_net_P`, `chi_pos` and `chi_pos_P` (and
  `chi_net_P_capped`) of a run with more than one rank are therefore a different
  draw than in **every earlier version** — same estimator (unless the run relied
  on the default, see "Changed (breaking)"), same expectation —
  and they depend on the number of ranks as well as on the seed. Single-process
  results are unchanged *by this fix* (the CPU-probe entry above still applies
  to them), and so are `chi_loss` and `delta_loss` everywhere. The
  `hutchinson_seed` column keeps its meaning: it is the per-call seed, the
  stream of rank 0, and is the same on every rank.
- `chi_pos` is computed in fp64 and returned as an fp64 scalar. The absolute
  `1e-30` floor on its denominator is gone: only an exactly-zero denominator
  yields `0.0`.
- **Custom `ChiNetEstimator` subclasses must accept a `preconditioner` keyword**
  in `compute()`; the analyzer always passes it (`None` without a P).
- The analyzer raises a `RuntimeError` if the estimator's valid-token count
  differs from the one `chi_loss` was normalized with.
- `cross_grad_storage="auto"` looks at the device the model is on rather than at
  `Analyzer.device`.
- `observables=None` is the new default and means "all raw observables, plus the
  P observables when a preconditioner is set". Passing an explicit list behaves
  as before.
- **Each example under `examples/` is one folder**: its `run.py` (compute),
  `evaluate.py` (figures and tables) and committed outputs side by side —
  `pythia_sweep/` (was `pythia_sweep.py` + `analyze_results.py`),
  `optimizer_aware_llama/` (was `two_rulers_llama.py` + `_evaluate.py` and
  `output/`; the figure is now `chi_pos_raw_vs_adamw.png`),
  `adamw_vs_sgd_reconstruction/` and `spectral_tail/`. Files were moved, not
  changed, apart from the paths inside them.
- **The examples have one kind of write-up.** `examples/README.md` is a new
  index of the examples and benchmarks. Every example README has the same
  sections: what you need, how to run, what it shows, what it does not show,
  and where its committed outputs come from. `examples/BENCHMARK.md` is split
  into `pythia_sweep/README.md` and `optimizer_aware_llama/README.md`, each with
  a `details.md` holding the longer material; nothing was dropped.
- **The example scripts are easier to read; a quickstart and a common figure.**
  `examples/quickstart/` is new: about 40 lines that load `pythia-14m` at one
  checkpoint, call `analyze` once and print the rows (CPU, no plotting); the
  index now starts there. `examples/_plots.py` draws one diagnostic figure,
  `observables_over_training.png` (the loss and every observable over the
  training step), for the Pythia sweep and the Llama example.
  `pythia_sweep/run.py` also writes `run_summary.json` with the mean
  cross-entropy of each batch at each checkpoint; its `evaluate.py` has
  `--help`. The Llama `run.py` reads as load → batches → vatis → results, its
  support code moved into `llama_bundle.py` (which now defines
  `llama_factory`; outside code imports it from there) and `llama_checks.py`.
  Two changes beyond the move: `identity_recheck` takes the analyzer instead
  of building it, and the performance table — stored in `run_summary.json`
  under `performance.table` — is reworded ("raw and preconditioned" for "both
  rulers"; its peak-memory line and "mean" row now give the largest and the
  mean per-checkpoint peak instead of the last checkpoint's). `gpu_contended`
  in `run_summary.json` now reads "not checked -- the card may be shared"
  instead of claiming a co-tenant. A fresh run's summary therefore differs from
  the committed one in these strings as well as in the timings; the computed
  values do not. The caption of `chi_pos_raw_vs_adamw.png` gives the largest
  per-checkpoint peak from `performance.csv`.
  The reconstruction example shows the gradient / momentum / weight-decay
  split of the AdamW step (`update_parts.png`), has a narrower `table.md`, and
  its `run.py` shows the three calls a user needs. The spectral-tail probe
  texts moved into `probe_texts.py`. Example code no longer says "ruler" or
  "WP0"; the recorded identifier `wp0_two_rulers_llama` and the `WP0_*`
  environment variables are unchanged. No committed result file changed.

### Fixed
- **DDP ranks no longer replay one Hutchinson probe stream.** Every rank seeded
  its generator with the same per-call seed and drew the probes for its own
  shard, so the same random vectors landed on the `k`-th sample of every shard.
  The shards' estimation errors were then positively correlated (the
  output-space Gram matrices of different inputs are not orthogonal), and the
  variance of the all-reduced `chi_net` — hence of `chi_pos`, and to a
  model-dependent degree of `chi_net_P` / `chi_pos_P` — was between 1× and
  world-size× that of independent rank streams on the same shards. Where in
  that range depends on the model and on the probe distribution, and it has
  been measured **only on CPU test models of at most 1.25M parameters** (two toy
  transformers and one small hub model; 2 / 4 ranks, one sequence per
  micro-batch, where independent rank streams and a single process have the
  same variance): 1.3× / 2.1–2.6× with the default Rademacher probes,
  1.4–1.9× / 2.6–3.3× with Gaussian probes. Nothing larger has been measured.
  The estimate was unbiased throughout. Rank `r > 0` now seeds its generator
  from the per-call seed and `r`; the same measurements then give 0.8–1.2×,
  consistent with 1.
- The `valid_mask_fn ∧ labels != ignore_index` intersection is now applied to
  the token counts, the gradient weights and the probes, not only to `chi_loss`.
  With a `valid_mask_fn` *wider* than the labels (one that accepts positions
  whose label is `ignore_index`), `delta_loss` was rescaled and depended on
  `micro_batch_size`, and `chi_net` included the Jacobian rows of ignored
  positions. That direction is fixed by the intersection. A mask alone cannot
  reach the loss itself; the *stricter* direction is fixed separately (next
  entry but one). The shipped loaders were not affected (their mask already
  equals `labels != ignore_index`).
- The analyzer restores the `requires_grad` flags it changes on the model's parameters.
- A `valid_mask_fn` **stricter** than the labels (it rejects a position whose
  label is valid) now restricts the loss as well. It used to restrict `n_valid`,
  `chi_loss` and the `chi_net` probes only: `delta_loss` and `chi_pos` were those
  of the unrestricted loss and changed with `micro_batch_size`, and
  `per_sequence_cv` biased `chi_net` through its control variate. The analyzer
  now writes the mask into the labels the loss is evaluated on, which gives
  exactly what the same restriction written into the labels gives. The shipped
  loaders were not affected (their mask equals `labels != ignore_index`); every
  observable is bit-identical for them.

### Documentation
- `micro_batch_size` is documented as a noise setting, not only a memory
  setting (README, `docs/SPEC.md`): one probe spans the whole micro-batch, so at
  fixed `n_hutchinson` the variance of `chi_net` grows about linearly with the
  micro-batch size for both estimators — measured ×1.7 / ×3.4 / ×6.5 at
  micro-batch 2 / 4 / 8 on a trained toy transformer and ×1.1 / ×1.6 / ×1.9 on
  `SimpleStories-1.25M` (small CPU test models only). This is existing
  behaviour, not a change; the estimate is unbiased at every setting.
- README "Multi-GPU" and `docs/SPEC.md` state that the sampled values of a
  multi-rank run depend on the seed and on the number of ranks, and how the
  batch is sharded when `B % N != 0` (the first `B % N` ranks get one sequence
  more; the docs said the last rank gets a smaller shard).

### Known limitations
- `delta_loss_P` is **not** the first-order loss change of the AdamW step:
  momentum, weight decay and the step's own second-moment update are excluded.
  The `loss_change_first_order*` rows measure that change (see "Added").
- The `loss_change_first_order*` rows rebuild the step from a gradient vatis recomputes
  on the stored batch. `loss_change` and `loss_change_residual` are resolved
  only down to the round-off of the fp32 forward pass (measured `1e-8` to
  `1e-7` on an 11M-parameter model). Gradient clipping must be stated; dropout, mixed
  precision or any other alteration of the gradient by the training loop is not
  detectable from a bundle and makes the rows describe a different step.
- AdamW's `P` can only be built from native checkpoint bundles; optimizer states
  published with hub checkpoints are not read.
- The unshifted-label guard of `causal_lm_loss` is not exhaustive: a single
  labelled token at the very end of a sequence, or a label equal to the token
  after it, looks the same in both conventions and is scored as given; a custom
  `loss_fn` is not guarded.

## [0.2.1] — 2026-10-19

### Added
- `CITATION.cff` for software citation.

## [0.2.0] — 2026-06-17

### Added
- `Analyzer` / `analyze()` gained **`cross_grad_storage`** (`"auto"` | `"gpu"` |
  `"cpu"`, default `"auto"`): cross-pair gradients can be offloaded to host RAM
  so cross-pair observables fit on large models whose two full gradients won't
  co-reside on the GPU; small models stay on-device (no transfer, no numeric
  change). `"auto"` offloads only when an on-GPU cache wouldn't leave room for a
  self-pair backward.
- `load_hf_model(..., attn_implementation=...)` — passthrough to
  `from_pretrained` (e.g. `"sdpa"`, `"flash_attention_2"`, `"eager"`).
- `examples/olmo_sft_analysis/` — a production-scale deployment example: the LNP
  decomposition on `Olmo-3-7B-Think-SFT` over real SFT chat data with
  completion-only loss masking, code-vs-English cross-pair analysis, and
  wall-time / peak-memory / GPU-engine-activity tracking.

### Fixed
- The analyzer no longer caches a batch's full parameter-space gradient unless a
  cross pair consumes it. Caching it unconditionally kept a P-sized vector
  (~29 GB for a 7B model) resident across batches and could OOM large models
  even when no cross pair was requested.

## [0.1.0] — initial public release

First public release.

### Added
- `analyze()` / `Analyzer`: compute LNP observables (`chi_loss`, `chi_net`,
  `chi_pos`, `delta_loss`) on pretrained HuggingFace causal-LM checkpoints.
- Two `χ_net` estimators with auto-selection — `HutchinsonEstimator` and
  `PerSequenceControlVariateEstimator` (the latter can also return the
  cross-sample alignment matrix via `compute_alignment_matrix=True`).
  `OpacusEstimator` is present as a stub.
- Self-pair and cross-pair observables; long-format Parquet result sink
  (canonical) plus optional W&B and TensorBoard sinks.
- DDP scaling via `python -m vatis run …` (wraps `torchrun`).
- Examples: end-to-end `pythia_sweep.py` + `analyze_results.py`, and
  single-GPU / DDP-scaling / accuracy benchmarks under `examples/benchmark/`.
- Specification in `docs/SPEC.md`; LNP derivation in
  [arXiv:2605.31244](https://arxiv.org/abs/2605.31244).

[0.2.1]: https://github.com/KonstiNik/vatis/releases/tag/v0.2.1
[0.2.0]: https://github.com/KonstiNik/vatis/releases/tag/v0.2.0
[0.1.0]: https://github.com/KonstiNik/vatis/releases/tag/v0.1.0
