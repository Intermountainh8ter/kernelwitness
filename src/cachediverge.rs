//! Model-free simulation of how symmetric cache-induced label divergence
//! erodes the detection rate of an exact paired (McNemar) test for a planted
//! one-directional flip. Divergence is the total symmetric discordant mass,
//! split evenly between the two directions.

use crate::flipsim::XorShift;
use crate::powersim::mcnemar_exact_p;
use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct DivCell {
    pub divergence: f64,
    pub detection_rate: f64,
    pub control_false_alarm_rate: f64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct CacheDivergeResult {
    pub replicates: usize,
    pub items: usize,
    pub rate: f64,
    pub alpha: f64,
    pub grid: Vec<DivCell>,
    pub detection_rate_at_divergence_0p00: Option<f64>,
    pub detection_rate_at_divergence_0p30: Option<f64>,
    pub control_false_alarm_rate_at_divergence_0p30: Option<f64>,
    pub control_false_alarm_rate_max: f64,
    pub monotone_decreasing: bool,
}

fn reject_rate(rng: &mut XorShift, n: usize, rate: f64, div: f64, replicates: usize, alpha: f64) -> f64 {
    let half = div / 2.0;
    let mut rej = 0usize;
    for _ in 0..replicates {
        let (mut b, mut c) = (0usize, 0usize);
        for _ in 0..n {
            let u = rng.uniform();
            if u < rate + half {
                b += 1;
            } else if u < rate + 2.0 * half {
                c += 1;
            }
        }
        if mcnemar_exact_p(b, c) <= alpha {
            rej += 1;
        }
    }
    rej as f64 / replicates.max(1) as f64
}

pub fn simulate(seed: u64, replicates: usize, items: usize, divergences: &[f64], rate: f64, alpha: f64) -> CacheDivergeResult {
    let mut rng = XorShift::new(seed);
    let grid: Vec<DivCell> = divergences
        .iter()
        .map(|&d| DivCell {
            divergence: d,
            detection_rate: reject_rate(&mut rng, items, rate, d, replicates, alpha),
            control_false_alarm_rate: reject_rate(&mut rng, items, 0.0, d, replicates, alpha),
        })
        .collect();
    let at = |d: f64| grid.iter().find(|c| (c.divergence - d).abs() < 1e-9);
    CacheDivergeResult {
        replicates,
        items,
        rate,
        alpha,
        detection_rate_at_divergence_0p00: at(0.0).map(|c| c.detection_rate),
        detection_rate_at_divergence_0p30: at(0.30).map(|c| c.detection_rate),
        control_false_alarm_rate_at_divergence_0p30: at(0.30).map(|c| c.control_false_alarm_rate),
        control_false_alarm_rate_max: grid.iter().map(|c| c.control_false_alarm_rate).fold(0.0, f64::max),
        monotone_decreasing: grid.windows(2).all(|w| w[1].detection_rate <= w[0].detection_rate),
        grid,
    }
}
