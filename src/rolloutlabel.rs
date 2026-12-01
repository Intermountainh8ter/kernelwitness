//! Model-free simulation of greedy rollouts under a cache-order change.
//! Each token position diverges independently with a small probability. A
//! transcript differs once any position diverges; a label decided in the
//! first tokens flips only if a divergence lands in that window and then
//! changes the label. Compares the two rates.

use crate::flipsim::XorShift;
use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct RolloutArm {
    pub transcript_diffs: usize,
    pub label_flips: usize,
    pub transcript_nonrepeat_rate: f64,
    pub label_flip_rate: f64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct RolloutLabelResult {
    pub rollouts: usize,
    pub tokens: usize,
    pub p_diverge: f64,
    pub label_window: usize,
    pub p_label_change: f64,
    pub arm: RolloutArm,
    pub control: RolloutArm,
    pub transcript_nonrepeat_rate: f64,
    pub label_flip_rate: f64,
    pub label_flip_to_transcript_divergence_ratio: f64,
    pub control_transcript_diffs: usize,
    pub control_label_flips: usize,
}

fn run_arm(
    rng: &mut XorShift,
    rollouts: usize,
    tokens: usize,
    p_div: f64,
    window: usize,
    p_change: f64,
) -> RolloutArm {
    let (mut diffs, mut flips) = (0, 0);
    for _ in 0..rollouts {
        // Position of the first divergence, if any.
        let first = (0..tokens).find(|_| rng.uniform() < p_div);
        if let Some(pos) = first {
            diffs += 1;
            if pos < window && rng.uniform() < p_change {
                flips += 1;
            }
        }
    }
    let n = rollouts.max(1) as f64;
    RolloutArm {
        transcript_diffs: diffs,
        label_flips: flips,
        transcript_nonrepeat_rate: diffs as f64 / n,
        label_flip_rate: flips as f64 / n,
    }
}

pub fn simulate(
    seed: u64,
    rollouts: usize,
    tokens: usize,
    p_diverge: f64,
    label_window: usize,
    p_label_change: f64,
) -> RolloutLabelResult {
    let mut rng = XorShift::new(seed);
    let arm = run_arm(&mut rng, rollouts, tokens, p_diverge, label_window, p_label_change);
    let control = run_arm(&mut rng, rollouts, tokens, 0.0, label_window, p_label_change);
    let ratio = if arm.transcript_diffs == 0 {
        0.0
    } else {
        arm.label_flips as f64 / arm.transcript_diffs as f64
    };
    RolloutLabelResult {
        rollouts,
        tokens,
        p_diverge,
        label_window,
        p_label_change,
        transcript_nonrepeat_rate: arm.transcript_nonrepeat_rate,
        label_flip_rate: arm.label_flip_rate,
        label_flip_to_transcript_divergence_ratio: ratio,
        control_transcript_diffs: control.transcript_diffs,
        control_label_flips: control.label_flips,
        arm,
        control,
    }
}

#[cfg(test)]
mod tests {
    use super::simulate;

    #[test]
    fn deterministic() {
        assert_eq!(simulate(7, 2000, 50, 0.002, 8, 0.3), simulate(7, 2000, 50, 0.002, 8, 0.3));
    }

    #[test]
    fn zero_divergence_control_is_clean() {
        let r = simulate(7, 5000, 200, 0.002, 8, 0.3);
        assert_eq!(r.control_transcript_diffs, 0);
        assert_eq!(r.control_label_flips, 0);
    }

    #[test]
    fn label_flips_are_rarer_than_transcript_diffs() {
        let r = simulate(7, 20000, 200, 0.002, 8, 0.3);
        assert!(r.arm.label_flips <= r.arm.transcript_diffs);
        assert!(r.label_flip_rate < r.transcript_nonrepeat_rate);
    }

    #[test]
    fn zero_rollouts_does_not_panic() {
        assert_eq!(simulate(7, 0, 200, 0.002, 8, 0.3).arm.transcript_diffs, 0);
    }
}
