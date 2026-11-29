//! Model-free simulation that gives each paired prompt independent batch,
//! seed and template flip probabilities. A prompt is observed flipped when
//! any source fires. Reports each source's share of observed flips and the
//! residual flip rate when the batch source is set to zero.

use crate::flipsim::XorShift;
use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ArmCounts {
    pub flips: usize,
    pub flip_rate: f64,
    pub batch_fired: usize,
    pub seed_fired: usize,
    pub template_fired: usize,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct SourceSplitResult {
    pub prompts: usize,
    pub p_batch: f64,
    pub p_seed: f64,
    pub p_template: f64,
    pub full: ArmCounts,
    pub batch_invariant: ArmCounts,
    pub control: ArmCounts,
    pub batch_share_of_flips: f64,
    pub seed_share_of_flips: f64,
    pub template_share_of_flips: f64,
    pub residual_flip_rate_batch_invariant: f64,
    pub control_flips: usize,
}

fn arm(rng: &mut XorShift, n: usize, pb: f64, ps: f64, pt: f64) -> ArmCounts {
    let (mut flips, mut b, mut s, mut t) = (0, 0, 0, 0);
    for _ in 0..n {
        let fb = rng.uniform() < pb;
        let fs = rng.uniform() < ps;
        let ft = rng.uniform() < pt;
        b += fb as usize;
        s += fs as usize;
        t += ft as usize;
        if fb || fs || ft {
            flips += 1;
        }
    }
    ArmCounts {
        flips,
        flip_rate: flips as f64 / n.max(1) as f64,
        batch_fired: b,
        seed_fired: s,
        template_fired: t,
    }
}

pub fn simulate(seed: u64, prompts: usize, p_batch: f64, p_seed: f64, p_template: f64) -> SourceSplitResult {
    let mut rng = XorShift::new(seed);
    let full = arm(&mut rng, prompts, p_batch, p_seed, p_template);
    let batch_invariant = arm(&mut rng, prompts, 0.0, p_seed, p_template);
    let control = arm(&mut rng, prompts, 0.0, 0.0, 0.0);
    // Share of observed flips in which the source fired (sources may co-fire, so shares can exceed 1 in sum).
    let share = |k: usize| k as f64 / full.flips.max(1) as f64;
    SourceSplitResult {
        prompts,
        p_batch,
        p_seed,
        p_template,
        batch_share_of_flips: share(full.batch_fired),
        seed_share_of_flips: share(full.seed_fired),
        template_share_of_flips: share(full.template_fired),
        residual_flip_rate_batch_invariant: batch_invariant.flip_rate,
        control_flips: control.flips,
        full,
        batch_invariant,
        control,
    }
}
