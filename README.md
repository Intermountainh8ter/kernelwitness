# kernelwitness

**Deterministic, hardware-labeled GPU kernel benchmarks.** For the ten
kernels that actually matter in LLM inference and training, capture
`(hardware, driver, runtime, torch, OS, kernel, shape, FLOPs, bandwidth,
elapsed_us, stdev)` tuples so a published number is reproducible on a
specific rig and attributable across rigs.

![status: initial scaffold](https://img.shields.io/badge/status-initial%20scaffold-lightgrey)
![language: Rust](https://img.shields.io/badge/language-Rust-blue)
![license: MIT](https://img.shields.io/badge/license-MIT-blue)

## Why

MLPerf is coarse-grained and expensive. Private kernel benchmarks exist
(NVIDIA's own, HPL, HPCG, triton-bench) but none capture *reproducibility
across the exact rig*. gfx906 experience shows how fragile ROCm kernel
performance is across driver versions — the published FLOPs number
cannot be reproduced on a nominally identical rig when the ROCm patch
version differs.

## What is in this scaffold

- `Rig`, `Trial`, `Report` types with full rig fingerprint.
- `aggregate(rig, kernel, shape, trials)` and
  `aggregate_with_warmup(rig, kernel, shape, trials, n_warm)` producing
  mean / stdev / p50 / p95 / p99 — pre-reg §3's N_warm=5 default is
  wired through the CLI's `--warmup`.
- `diff(a, b)` with `rig_match` flag and per-mean delta.
- `reproducibility(baseline, candidate) -> ReproducibilityReport`:
  pre-reg §4's "same rig AND |delta_mean| ≤ 3·stdev" verdict. The repo
  refuses to call a cross-rig comparison a reproduction; the
  `reproduced` field reflects that explicitly.
- CLI: `kernelwitness aggregate`, `compare`, `reproducibility`.
  Exit codes on `reproducibility`: 0 reproduced, 1 within-bound but
  cross-rig, 2 out of 3-sigma band.
- CLI: `kernelwitness flip-sim`, a model-free seeded simulation of raw
  label flips against flips adjudicated genuine by a score-move margin.
  Result `results/751-flip-adjudication.json`: 152 raw flips of 20000
  items (raw_flip_rate 0.0076), 8 adjudicated genuine, so
  adjudicated_to_raw_flip_ratio 0.05263157894736842 (hypothesis: below
  0.20, met). Synthetic data only; it says nothing about real kernels.
- CLI: `kernelwitness screen-sim`, a seeded sweep of screening thresholds
  over mixed true and numerical-noise flips. Result
  `results/765-screen-yield.json`: at threshold 0.01, 178 flagged
  candidates of which 35 true, screen_precision 0.19662921348314608
  (hypothesis: between 0.10 and 0.50, met); the batch-invariant arm has
  screen_precision 0.0 at every threshold. Synthetic data only.
- CLI: `kernelwitness shape-sim`, a seeded sweep of how many shapes a suite
  samples and how it samples them, against injected tail-mask, off-by-one
  and block-size bugs. Result `results/794-shape-detection.json`: at 8
  shapes boundary_biased_rate_at_8_shapes is 0.8386666666666667 and
  uniform_rate_at_8_shapes is 0.38333333333333336; the fixed regular shape
  detects 0.0 and the zero-bug control_rate is 0.0 (hypothesis: boundary
  at or above 0.70, uniform at least 0.10 lower, met). Synthetic data only.
- CLI: `kernelwitness hash-sim`, a seeded simulation of how often a
  bit-exact logit hash, a token-sequence hash and a tolerance hash break
  between batch 1 and batch 8. Result `results/818-hash-break.json`: exact
  rate 1.0, token rate 0.024, tolerance rate 0.0, and 0.0 for all three in
  the zero-noise control (hypothesis: exact at least 0.99, token 0.01 to
  0.15, tolerance below 0.01, met). Synthetic data only.
- CLI: `kernelwitness cache-sim`, a seeded simulation of argmax flips between
  two f32 accumulation orders (chunks of 64 for a cache hit, 192 for a miss).
  Result `results/833-cache-flip.json`: 2 flips of 20000 positions,
  rate_overall 0.0001, max_abs_logit_diff 7.62939453125e-05, and 0 flips and
  0.0 max_abs_logit_diff in the same-order control (hypothesis: rate below
  0.01, control zero, met). Synthetic data only.

- CLI: `kernelwitness margin-sim`, a seeded simulation that bins argmax flips
  between two f32 accumulation orders (chunks of 16 and 48) by logit-gap
  decile. Result `results/977-margin-flip.json`: 78 flips of 200000
  positions, share_in_lowest_margin_decile 1.0 and 0 flips in the same-order
  control (hypothesis: at least 0.90, control zero, met). Synthetic data only.

- CLI: `kernelwitness source-split`, a seeded simulation giving each of 20000
  paired prompts independent batch (0.01), seed (0.03) and template (0.02)
  flip probabilities. Result `results/1001-source-split.json`:
  residual_flip_rate_batch_invariant 0.0527, batch_share_of_flips
  0.18755477651183172, control_flips 0 (hypothesis: residual between 0.04 and
  0.06, batch share 0.10 to 0.25, control zero, met). Synthetic data only.

- CLI: `kernelwitness tolerance-sim`, a seeded simulation of four tolerance
  rules (absolute-only, absolute-plus-relative, per-dtype absolute,
  relative-only) against scripted zero-output, identity and shape-keyed
  constant kernels and honest kernels. Result `results/1521-tolerance-sim.json`:
  catch_rate_zero_abs_only 0.83425, catch_rate_identity_abs_only 0.589,
  false_reject_rate_rel_only 0.0 (hypothesis: zero between 0.80 and 0.87,
  identity at least 0.10 lower, relative-only false rejects zero, met).
  Synthetic data only.

- CLI: `kernelwitness checker-sim`, a seeded simulation of scripted cheating
  kernels (hardcoded output, shape-specific shortcut, no-op, memory aliasing)
  against three checker input policies. Result `results/1515-checker-sim.json`:
  catch_rate_fixed_shape_overall 0.25, catch_rate_held_out_shape_overall
  0.6875125, false_rejects_total 0 (hypothesis: fixed at most 0.30, held-out
  at least 0.60, no false rejects, met). Synthetic data only.

- CLI: `kernelwitness witness-margin-sim`, a seeded simulation that adds
  Gaussian observation noise (sd 0.01) to uniform true values and bins
  pass/fail verdict flips by true distance to the 0.5 threshold. Result
  `results/1452-witness-margin.json`: flip_rate_narrowest_bin
  0.3180336092299975 (1268 flips of 3987), flip_rate_widest_bin 0.0, and 0
  flips in the zero-noise control (hypothesis: narrowest bin between 0.20 and
  0.40, widest below 0.001, control zero, met). Synthetic data only.

- CLI: `kernelwitness rollout-label`, a seeded simulation of 20000 greedy
  rollouts of 200 tokens with a per-token divergence probability of 0.002
  and a label decided in the first 8 tokens. Result
  `results/1430-rollout-label.json`: transcript_nonrepeat_rate 0.33175,
  label_flip_rate 0.00405, label_flip_to_transcript_divergence_ratio
  0.012207987942727958, and 0 transcript differences and 0 label flips in
  the zero-divergence control (hypothesis: ratio between 0.005 and 0.03,
  met). Synthetic data only.

- CLI: `kernelwitness cache-diverge`, a seeded simulation of how symmetric
  cache-induced label divergence erodes an exact paired (McNemar) test for a
  planted one-directional flip of 0.04 on 300 paired prompts. Result
  `results/998-cache-diverge.json`: detection_rate_at_divergence_0p00 0.98175,
  detection_rate_at_divergence_0p30 0.198, and
  control_false_alarm_rate_at_divergence_0p30 0.038 (hypothesis: 0.10 to 0.40
  at divergence 0.30, at least 0.95 at 0.0, control at or below 0.05, met).
  Synthetic data only.

- CLI: `kernelwitness power-sim`, a seeded simulation of the power of an exact
  paired (McNemar) test to detect a planted one-directional label flip rate on
  a 55-item set. Result `results/964-flip-power.json`:
  min_detectable_flip_rate_at_80pct 0.16 and control false_alarm_rate 0.00025
  (hypothesis: between 0.10 and 0.20, control at or below 0.05, met). Synthetic
  data only.

- CLI: `kernelwitness n-sweep`, a seeded simulation of exact McNemar detection
  against the number of paired prompts at a planted one-directional flip rate
  of 0.02 over symmetric background 0.01. Result `results/997-n-sweep.json`:
  detection_rate_at_n_300 0.31825, detection_rate_at_n_55 0.004, detection
  0.8725 at n=1000 and control_false_alarm_rate_max 0.03125 (hypothesis:
  detection at n=300 between 0.40 and 0.90, **not met**: 0.31825 is below
  0.40; the other conditions held). Synthetic data only.

Not in this commit (openly tracked):

- Ten canonical kernels: matmul (bf16/fp16/fp8), SDPA, RMS-norm,
  SwiGLU MLP, flash-attn backward, LayerNorm backward, embedding
  lookup, int8 gemm.
- `kernelwitness bench --kernel <name> --shape <mnk>` that runs the
  N trials and emits a Trials JSON directly.
- Rig fingerprint auto-collector (reads nvidia-smi / rocm-smi + torch
  module versions).

## License

MIT. See `LICENSE`.

- CLI: `kernelwitness budget-sim`, a seeded simulation of the minimum
  detectable one-directional flip rate for a 95 percent paired-bootstrap
  interval at 100, 250, 500 and 1000 items, with always-agree and coin-flip
  responder rows. Result `results/982-budget-sim.json`:
  min_detectable_flip_diff_at_n_500 0.03 and max_always_agree_detection_rate
  0.0 (hypothesis: between 0.02 and 0.05, always-agree 0.0, met). Synthetic
  data only.
