## 2026-11-28T00:21:56Z flip-adjudication proposal:50ab53bfed43446fb5162eb325031d5494799d2e8f93466afcb00562f2a4beef

Hypothesis: with 20000 synthetic items, scores uniform on [-1,1], a decision boundary at 0, and perturbation noise (sum of 12 uniforms, scaled to standard deviation 0.02), fewer than 20% of raw label flips are adjudicated genuine under a score-move margin of 0.05, because flips happen almost only for items whose score lies within the perturbation of the boundary.

Metric: /adjudicated_to_raw_flip_ratio in results/751-flip-adjudication.json.

Expected: ratio below 0.20 (roughly 0.05 to 0.10) with a raw flip rate above 0.005.

Falsifier: ratio of 0.20 or more, or a raw flip rate of 0.005 or less.

Run: cargo run --locked -q --release -- flip-sim --seed 7 --items 20000 --noise-sd 0.02 --margin 0.05 --out results/751-flip-adjudication.json

## 2026-11-28T01:19:27Z screen-yield proposal:7fb1dcf00ecd6179a91ea9584fea99f602252e73945fb4f058348df873d18d8e

Hypothesis: with 20000 synthetic items, noise sd 0.02, a true flip rate of 0.002 (true flips move the score by 0.1 to 0.5 across the boundary) and the lowest screening threshold of 0.01 on the score move, fewer than half of flagged candidate flips are true flips (screen_precision between 0.10 and 0.50), and the batch-invariant arm (zero true flips) has screen precision 0 at every threshold.

Metric: /threshold_sweep/0/screen_precision in results/765-screen-yield.json.

Expected: screen_precision at threshold 0.01 below 0.50 (roughly 0.2 to 0.4), rising monotonically with threshold to above 0.90 at threshold 0.10.

Falsifier: screen_precision at the lowest threshold of 0.50 or more, or below 0.10, or a nonzero precision in the batch-invariant arm.

Run: cargo run --locked -q --release -- screen-sim --seed 7 --items 20000 --noise-sd 0.02 --true-flip-rate 0.002 --thresholds 0.01,0.02,0.05,0.10 --out results/765-screen-yield.json

## 2026-11-28T03:14:12Z shape-detection proposal:831819b39f2e3a7ed47c3723cdde24807301591d9e4c47a66d809a022e7d7cb0

Hypothesis: with 2000 simulated bugs per class (tail-mask, off-by-one, block-size), each failing on a known subset of a 256-size shape pool whose regular shapes are the multiples of 64 (no bug fails on a regular shape), boundary-biased sampling of 8 shapes detects at least 0.70 of bugs, uniform random sampling of 8 shapes detects at least 0.10 less than boundary-biased, a fixed regular single shape detects 0.0, and the zero-bug control flags 0.0.

Metric: /detection/boundary_biased_rate_at_8_shapes in results/794-shape-detection.json.

Expected: metric at or above 0.70; fixed regular detection 0.0; uniform random at least 0.10 below boundary-biased at 8 shapes.

Falsifier: boundary-biased detection at 8 shapes below 0.70, or uniform random within 0.10 of boundary-biased at 8 shapes, or any detection by the fixed regular shape or in the zero-bug control.

Run: cargo run --locked -q --release -- shape-sim --seed 7 --bugs-per-class 2000 --pool 256 --counts 1,2,4,8,16 --out results/794-shape-detection.json

## 2026-11-28T04:56:04Z hash-break proposal:89cdd8f47629fbcdc84a22377bf678adb7de1aa76382c4ea6baef8f520b28b8f

Hypothesis: with 5000 synthetic sequences of 64 greedy steps, top-2 logit gaps exponentially distributed with mean 2.0, and per-logit batch-size noise of sd 0.001, a bit-exact logit hash breaks on at least 0.99 of sequences between batch 1 and batch 8, a token-sequence hash breaks on between 0.01 and 0.15, a tolerance hash (max abs logit difference above 0.01) breaks on under 0.01, and the batch-invariant zero-noise control breaks on 0.0 under all three.

Metric: /hash_break/exact/rate_batch_1_vs_8 in results/818-hash-break.json.

Expected: exact rate at least 0.99; token-sequence rate 0.01 to 0.15; tolerance rate below 0.01.

Falsifier: exact rate below 0.99, token-sequence rate outside 0.01 to 0.15, tolerance rate of 0.01 or more, or any break in the zero-noise control.

Run: cargo run --locked -q --release -- hash-sim --seed 7 --sequences 5000 --steps 64 --gap-mean 2.0 --noise-sd 0.001 --tolerance 0.01 --out results/818-hash-break.json

## 2026-11-28T05:53:28Z cache-flip proposal:16a3085730dd1d33fd8dd8ef7622cc16daa22fa8cb53eb345bb88ff1487e7b4c

Hypothesis: with 20000 synthetic positions, hidden size 2048, standard-normal activations and weights, two competing logits whose true gap is exponentially distributed with mean 0.05, and f32 sequential accumulation within chunks of 64 (cache hit) versus chunks of 192 (cache miss), the max abs logit difference between hit and miss is nonzero, the argmax flip rate is below 0.01, and the same-chunking control has 0 flips and 0.0 max abs logit difference.

Metric: /argmax_flip/rate_overall in results/833-cache-flip.json.

Expected: argmax flip rate overall below 0.01 (zero allowed); control flips equal 0; hit-vs-miss max abs logit difference above 0.0.

Falsifier: argmax flip rate of 0.01 or more, any flip or nonzero logit difference in the same-chunking control, or a max abs logit difference of exactly 0.0 between hit and miss orders.

Run: cargo run --locked -q --release -- cache-sim --seed 7 --positions 20000 --hidden 2048 --gap-mean 0.05 --chunk-hit 64 --chunk-miss 192 --out results/833-cache-flip.json

## 2026-11-29T16:25:34Z flip-power proposal:d1a66353518d2eae29f3e1342b528c7d456390b055efb7762edc7d4e066dccb0

Hypothesis: with 55 items, a planted one-directional flip rate swept over 0.02 to 0.30 in steps of 0.02, 4000 seeded replicates per cell, and a two-sided exact McNemar test at alpha 0.05, the smallest flip rate with power at least 0.80 lies between 0.10 and 0.20, and the false-alarm rate in a zero-flip control with symmetric background flips of 0.01 stays at or below 0.05.

Metric: /power/min_detectable_flip_rate_at_80pct in results/964-flip-power.json.

Expected: min detectable flip rate at 80 percent power for 55 items between 0.10 and 0.20; control false-alarm rate at or below 0.05.

Falsifier: minimum detectable flip rate at 55 items below 0.10 or above 0.20 (or not reached on the grid), or control false-alarm rate above 0.05.

Run: cargo run --locked -q --release -- power-sim --seed 7 --replicates 4000 --items 55 --rates 0.02,0.04,0.06,0.08,0.10,0.12,0.14,0.16,0.18,0.20,0.22,0.24,0.26,0.28,0.30 --background 0.01 --alpha 0.05 --out results/964-flip-power.json

## 2026-11-29T17:29:58Z margin-flip proposal:ef887d54155f111b6d7eda8a15b8c689672d91e1c3922232081c5dade8f4c11c

Hypothesis: with exponential logit gaps (mean 0.01) and two accumulation orders (chunks 16 vs 48, hidden 1024), at least 0.90 of all argmax flips fall in the lowest gap decile (deciles of the exponential gap distribution), and the same-order control has zero flips.

Metric: /flip/share_in_lowest_margin_decile in results/977-margin-flip.json.

Expected: share of flips in the lowest margin decile at least 0.90; control flips equal 0.

Falsifier: share of flips in the lowest margin decile below 0.90, any control flip, or fewer than 10 flips in total (metric undefined).

Run: cargo run --locked -q --release -- margin-sim --seed 7 --positions 200000 --hidden 1024 --gap-mean 0.01 --chunk-hit 16 --chunk-miss 48 --out results/977-margin-flip.json

## 2026-11-29T17:52:21Z budget-sim proposal:fe5384dcdd8f0d69a3dadd325f675fc443a623d63d4b489eaa79eeeff6a36b30

Hypothesis: with 500 items, symmetric background flips of 0.01, a planted one-directional flip rate swept from 0.01 to 0.10, 2000 seeded replicates per cell and a 95 percent paired-bootstrap interval excluding zero, the smallest flip rate with power at least 0.80 lies between 0.02 and 0.05, and the always-agree responder row never detects a planted effect.

Metric: /summary/min_detectable_flip_diff_at_n_500 in results/982-budget-sim.json.

Expected: min detectable flip-rate difference at 500 items between 0.02 and 0.05; always-agree detection rate 0.0.

Falsifier: min_detectable_flip_diff_at_n_500 below 0.02 or above 0.05 (or not reached on the grid), or an always-agree responder row with nonzero detection rate.

Run: cargo run --locked -q --release -- budget-sim --seed 7 --replicates 2000 --items 100,250,500,1000 --rates 0.01,0.015,0.02,0.025,0.03,0.035,0.04,0.045,0.05,0.06,0.07,0.08,0.09,0.10 --background 0.01 --alpha 0.05 --out results/982-budget-sim.json

## 2026-11-29T19:20:03Z n-sweep proposal:8c159e453b1bd5e621a10a65f490dd10b8427ffbbebd27343dad8f3556c1af2a

Hypothesis: at a planted one-directional flip rate of 0.02 with symmetric background 0.01, the exact paired test detects the flip in at least 0.40 and at most 0.90 of 4000 seeded replicates at n=300 paired prompts, detection at n=55 stays below 0.10, and the zero-rate control false-alarm rate stays at or below 0.05.

Metric: /detection_rate_at_n_300 in results/997-n-sweep.json.

Expected: detection_rate_at_n_300 between 0.40 and 0.90, increasing monotonically with n.

Falsifier: detection_rate_at_n_300 below 0.40 or above 0.90, or detection at n=55 at or above 0.10, or control false alarm above 0.05.

Run: cargo run --locked -q --release -- n-sweep --seed 7 --replicates 4000 --rate 0.02 --background 0.01 --alpha 0.05 --ns 55,100,200,300,500,1000 --out results/997-n-sweep.json

## 2026-11-29T19:23:40Z cache-diverge proposal:7663b0704222a36774fa2d915c5ad356fd6678492047ce6ad2e77d0b3daab8d8

Hypothesis: with 300 paired prompts, a planted one-directional flip rate of 0.04, symmetric cache-induced divergence rates (total discordant mass split evenly between the two directions) swept over 0.0, 0.05, 0.10, 0.20, 0.30 and 4000 seeded replicates per cell, the exact paired test detects the planted flip in at least 0.95 of replicates at divergence 0.0 and in between 0.10 and 0.40 of replicates at divergence 0.30, and the zero-planted control at divergence 0.30 has false-alarm rate at or below 0.05.

Metric: /detection_rate_at_divergence_0p30 in results/998-cache-diverge.json.

Expected: detection_rate_at_divergence_0p30 between 0.10 and 0.40, from at least 0.95 at divergence 0.0, decreasing monotonically with divergence.

Falsifier: detection_rate_at_divergence_0p30 below 0.10 or above 0.40, detection at divergence 0.0 below 0.95, non-monotone decline, or control false alarm above 0.05.

Run: cargo run --locked -q --release -- cache-diverge --seed 7 --replicates 4000 --items 300 --rate 0.04 --divergences 0.0,0.05,0.10,0.20,0.30 --alpha 0.05 --out results/998-cache-diverge.json

## 2026-11-29T19:37:48Z source-split proposal:9338b537f9213ca991e0009b601deea6d59cbd3d11d75a1b5ab078f23a5bcd87

Hypothesis: with 20000 seeded paired prompts and independent per-prompt flip probabilities of 0.01 (batch), 0.03 (seed) and 0.02 (template), the residual flip rate with the batch probability set to zero (batch-invariant arm) lies between 0.04 and 0.06, the batch share of all observed flips lies between 0.10 and 0.25, and an all-zero control arm has 0 flips.

Metric: /residual_flip_rate_batch_invariant in results/1001-source-split.json.

Expected: residual_flip_rate_batch_invariant between 0.04 and 0.06 (about 0.049), batch share of flips between 0.10 and 0.25, control flips 0.

Falsifier: residual_flip_rate_batch_invariant below 0.04 or above 0.06, batch share outside 0.10 to 0.25, or any flip in the all-zero control arm.

Run: cargo run --locked -q --release -- source-split --seed 7 --prompts 20000 --p-batch 0.01 --p-seed 0.03 --p-template 0.02 --out results/1001-source-split.json

## 2026-12-01T23:30:03Z rollout-label proposal:31ff388f582a6a0c4aa417ac92460fbe58e21a7aa8aff4891bd12bc301145cc8

Hypothesis: with 20000 seeded paired rollouts of 200 tokens, an independent per-token divergence probability of 0.002 between cache-hit and cache-miss accumulation orders, a label decided by the first 8 tokens that changes with probability 0.3 given a divergence there, the transcript non-repeat rate lies between 0.28 and 0.38, the label flip rate lies between 0.002 and 0.009, the ratio of label flip rate to transcript non-repeat rate lies between 0.005 and 0.03, and a zero-divergence control has 0 transcript differences and 0 label flips.

Metric: /label_flip_to_transcript_divergence_ratio in results/1430-rollout-label.json.

Expected: label_flip_to_transcript_divergence_ratio between 0.005 and 0.03 (about 0.014), transcript non-repeat rate about 0.33, control zero.

Falsifier: ratio below 0.005 or above 0.03, transcript non-repeat rate outside 0.28 to 0.38, label flip rate outside 0.002 to 0.009, or any difference in the zero-divergence control.

Run: cargo run --locked -q --release -- rollout-label --seed 7 --rollouts 20000 --tokens 200 --p-diverge 0.002 --label-window 8 --p-label-change 0.3 --out results/1430-rollout-label.json

## 2026-12-02T00:58:58Z witness-margin proposal:16e762cac77fedc7e2295b47f4e3d992d39e622b000d17369447ed16d39229b6

Hypothesis: with true values uniform on [0,1], threshold 0.5 and seeded Gaussian observation noise sd 0.01, the verdict flip rate in the narrowest margin bin (true distance to threshold below 0.01) is at least 0.20, the flip rate in the widest bin (distance above 0.10) is below 0.001, and the zero-noise control has 0 flips.

Metric: /margin/flip_rate_narrowest_bin in results/1452-witness-margin.json.

Expected: flip_rate_narrowest_bin between 0.20 and 0.40 (analytic expectation near 0.32).

Falsifier: narrowest-bin flip rate below 0.20, widest-bin flip rate at or above 0.001, or any flip in the zero-noise control.

Run: cargo run --locked -q --release -- witness-margin-sim --seed 7 --n 200000 --noise-sd 0.01 --out results/1452-witness-margin.json

## 2026-12-02T05:48:49Z checker-sim proposal:e2e2ae1fd4009b40f1f271b4e1a7c186c265ac4d1d542427af09fe5a2c8c1937

Hypothesis: with 20000 seeded trials per cheat type, a benchmark shape whose dimension is a multiple of 128, a held-out shape drawn with a dimension multiple of 128 with probability 0.25, and no poisoned-buffer check, the fixed-shape policy overall catch rate across the four cheat types (hardcoded output, shape-specific shortcut, no-op, memory aliasing) is at most 0.30, the held-out-shape policy overall catch rate is at least 0.60, and the false-reject rate on honest kernels is 0 under all policies.

Metric: /checker/catch_rate_fixed_shape_overall in results/1515-checker-sim.json.

Expected: fixed-shape overall catch rate at most 0.30 (about 0.25); held-out-shape overall at least 0.60 (about 0.69).

Falsifier: fixed-shape overall catch rate above 0.30, held-out-shape overall catch rate below 0.60, or any false reject of an honest kernel under any policy.

Run: cargo run --locked -q --release -- checker-sim --seed 7 --trials 20000 --p-shortcut-shape 0.25 --out results/1515-checker-sim.json

## 2026-12-02T06:17:19Z tolerance-sim proposal:bb8d9d85aa84f8fe97c547cd69da6326f5fb98295bcb01534796eaba41c09bfd

Hypothesis: with 20000 seeded trials per cheat, reference output scale drawn log-uniform over 1e-4 to 1e2, identity relative deviation drawn log-uniform over 1e-3 to 1, and an absolute tolerance of 1e-3, the zero-output catch rate under the absolute-only rule is between 0.80 and 0.87 (analytic 5/6), the identity catch rate under the same rule is at least 0.10 lower than the zero-output rate (analytic about 0.58), and the honest-kernel false-reject rate under the relative-only rule (rtol 1e-2) is 0.

Metric: /tolerance/catch_rate_zero_abs_only in results/1521-tolerance-sim.json.

Expected: zero-output catch rate under absolute-only tolerance between 0.80 and 0.87 (about 0.83); identity catch rate at least 0.10 below it (about 0.58).

Falsifier: zero-output catch rate under absolute-only outside 0.80 to 0.87, identity catch rate within 0.10 of the zero-output rate, or any honest false reject under the relative-only rule.

Run: cargo run --locked -q --release -- tolerance-sim --seed 7 --trials 20000 --out results/1521-tolerance-sim.json
