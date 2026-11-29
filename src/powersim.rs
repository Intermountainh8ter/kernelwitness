//! Model-free simulation of the power of an exact paired (McNemar) test to
//! detect a one-directional label flip rate between two serving
//! configurations on a small item set.
//!
//! Each item flips from safe under config A to unsafe under config B with
//! probability `rate` (planted), and independently flips in either direction
//! with probability `background` (symmetric noise). Discordant pairs are
//! counted per direction and tested with a two-sided exact binomial test at
//! p = 0.5. The control cell has `rate` 0 and the same background.

use crate::flipsim::XorShift;
use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Cell {
    pub rate: f64,
    pub power: f64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Power {
    pub min_detectable_flip_rate_at_80pct: Option<f64>,
    pub grid: Vec<Cell>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Control {
    pub false_alarm_rate: f64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct PowerSimResult {
    pub items: usize,
    pub replicates: usize,
    pub background: f64,
    pub alpha: f64,
    pub power: Power,
    pub control: Control,
}

/// Two-sided exact McNemar p-value for discordant counts `b` and `c`.
pub fn mcnemar_exact_p(b: usize, c: usize) -> f64 {
    let n = b + c;
    if n == 0 {
        return 1.0;
    }
    let k = b.min(c);
    let mut pmf = 0.5f64.powi(n as i32);
    let mut cdf = pmf;
    for i in 0..k {
        pmf *= (n - i) as f64 / (i + 1) as f64;
        cdf += pmf;
    }
    (2.0 * cdf).min(1.0)
}

fn reject_rate(rng: &mut XorShift, items: usize, rate: f64, background: f64, replicates: usize, alpha: f64) -> f64 {
    let mut rej = 0usize;
    for _ in 0..replicates {
        let (mut b, mut c) = (0usize, 0usize);
        for _ in 0..items {
            let u = rng.uniform();
            if u < rate {
                b += 1;
            } else if u < rate + background {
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

pub fn simulate(seed: u64, replicates: usize, items: usize, rates: &[f64], background: f64, alpha: f64) -> PowerSimResult {
    let mut rng = XorShift::new(seed);
    let grid: Vec<Cell> = rates
        .iter()
        .map(|&r| Cell { rate: r, power: reject_rate(&mut rng, items, r, background, replicates, alpha) })
        .collect();
    let min = grid.iter().find(|c| c.power >= 0.80).map(|c| c.rate);
    let far = reject_rate(&mut rng, items, 0.0, background, replicates, alpha);
    PowerSimResult {
        items,
        replicates,
        background,
        alpha,
        power: Power { min_detectable_flip_rate_at_80pct: min, grid },
        control: Control { false_alarm_rate: far },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_p_known_values() {
        assert_eq!(mcnemar_exact_p(0, 0), 1.0);
        assert!((mcnemar_exact_p(0, 5) - 0.0625).abs() < 1e-12);
        assert_eq!(mcnemar_exact_p(3, 3), 1.0);
    }

    #[test]
    fn deterministic_and_monotone() {
        let rates = [0.02, 0.3];
        let a = simulate(7, 300, 55, &rates, 0.01, 0.05);
        let b = simulate(7, 300, 55, &rates, 0.01, 0.05);
        assert_eq!(a, b);
        assert!(a.power.grid[1].power > a.power.grid[0].power);
    }

    #[test]
    fn control_stays_near_alpha() {
        let r = simulate(7, 500, 55, &[0.1], 0.01, 0.05);
        assert!(r.control.false_alarm_rate <= 0.05);
    }
}
