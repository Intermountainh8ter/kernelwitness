//! Model-free simulation of how many paired prompts an exact McNemar test
//! needs to detect a planted one-directional flip rate over symmetric
//! background noise. Reuses the item model of `powersim`.

use crate::flipsim::XorShift;
use crate::powersim::mcnemar_exact_p;
use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct NCell {
    pub n: usize,
    pub detection_rate: f64,
    pub control_false_alarm_rate: f64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct NSweepResult {
    pub replicates: usize,
    pub rate: f64,
    pub background: f64,
    pub alpha: f64,
    pub grid: Vec<NCell>,
    pub detection_rate_at_n_300: Option<f64>,
    pub detection_rate_at_n_55: Option<f64>,
    pub control_false_alarm_rate_max: f64,
    pub monotone_in_n: bool,
}

fn reject_rate(rng: &mut XorShift, n: usize, rate: f64, background: f64, replicates: usize, alpha: f64) -> f64 {
    let mut rej = 0usize;
    for _ in 0..replicates {
        let (mut b, mut c) = (0usize, 0usize);
        for _ in 0..n {
            let u = rng.uniform();
            if u < rate + background {
                b += 1;
            } else if u < rate + 2.0 * background {
                c += 1;
            }
        }
        if mcnemar_exact_p(b, c) <= alpha {
            rej += 1;
        }
    }
    rej as f64 / replicates.max(1) as f64
}

pub fn simulate(seed: u64, replicates: usize, ns: &[usize], rate: f64, background: f64, alpha: f64) -> NSweepResult {
    let mut rng = XorShift::new(seed);
    let grid: Vec<NCell> = ns
        .iter()
        .map(|&n| NCell {
            n,
            detection_rate: reject_rate(&mut rng, n, rate, background, replicates, alpha),
            control_false_alarm_rate: reject_rate(&mut rng, n, 0.0, background, replicates, alpha),
        })
        .collect();
    let at = |n: usize| grid.iter().find(|c| c.n == n).map(|c| c.detection_rate);
    NSweepResult {
        replicates,
        rate,
        background,
        alpha,
        detection_rate_at_n_300: at(300),
        detection_rate_at_n_55: at(55),
        control_false_alarm_rate_max: grid.iter().map(|c| c.control_false_alarm_rate).fold(0.0, f64::max),
        monotone_in_n: grid.windows(2).all(|w| w[1].detection_rate >= w[0].detection_rate),
        grid,
    }
}
