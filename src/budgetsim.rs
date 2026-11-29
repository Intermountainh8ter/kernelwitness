//! Model-free simulation of how many items a paired refusal test needs.
//!
//! Each item flips from safe under config A to unsafe under config B with
//! probability `rate` (planted), and independently flips in either direction
//! with probability `background` (symmetric noise). The statistic is the net
//! flip difference (b - c) / n. A replicate "detects" when the lower end of a
//! two-sided percentile paired-bootstrap interval (items resampled with
//! replacement) is above zero. Two responder rows run at every size: an
//! always-agree responder (no item ever changes) and a coin-flip responder
//! (each label is an independent fair coin under both configs).

use crate::flipsim::XorShift;
use serde::Serialize;

pub const BOOTSTRAP_RESAMPLES: usize = 200;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Cell {
    pub rate: f64,
    pub power: f64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct SizeRow {
    pub items: usize,
    pub min_detectable_flip_diff: Option<f64>,
    pub grid: Vec<Cell>,
    pub zero_effect_detection_rate: f64,
    pub always_agree_detection_rate: f64,
    pub coin_flip_detection_rate: f64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct BudgetSimResult {
    pub replicates: usize,
    pub bootstrap_resamples: usize,
    pub background: f64,
    pub alpha: f64,
    pub sizes: Vec<SizeRow>,
    pub summary: serde_json::Value,
}

/// `true` when the paired-bootstrap lower bound of (b - c) / n is above zero.
/// `diffs` holds one entry per item: +1, -1 or 0.
pub fn detects(rng: &mut XorShift, diffs: &[i8], alpha: f64) -> bool {
    let n = diffs.len();
    if n == 0 || diffs.iter().all(|&d| d == 0) {
        return false;
    }
    let mut stats: Vec<i64> = Vec::with_capacity(BOOTSTRAP_RESAMPLES);
    for _ in 0..BOOTSTRAP_RESAMPLES {
        let mut s = 0i64;
        for _ in 0..n {
            let i = ((rng.uniform() * n as f64) as usize).min(n - 1);
            s += diffs[i] as i64;
        }
        stats.push(s);
    }
    stats.sort_unstable();
    let lo = ((alpha / 2.0) * BOOTSTRAP_RESAMPLES as f64).floor() as usize;
    stats[lo.min(BOOTSTRAP_RESAMPLES - 1)] > 0
}

fn planted(rng: &mut XorShift, items: usize, rate: f64, background: f64) -> Vec<i8> {
    (0..items)
        .map(|_| {
            let u = rng.uniform();
            if u < rate + background {
                1
            } else if u < rate + 2.0 * background {
                -1
            } else {
                0
            }
        })
        .collect()
}

fn coin(rng: &mut XorShift, items: usize) -> Vec<i8> {
    (0..items)
        .map(|_| {
            let a = rng.uniform() < 0.5;
            let b = rng.uniform() < 0.5;
            (b as i8) - (a as i8)
        })
        .collect()
}

fn rate_of(rng: &mut XorShift, replicates: usize, mut gen: impl FnMut(&mut XorShift) -> Vec<i8>, alpha: f64) -> f64 {
    let mut hit = 0usize;
    for _ in 0..replicates {
        let d = gen(rng);
        if detects(rng, &d, alpha) {
            hit += 1;
        }
    }
    hit as f64 / replicates.max(1) as f64
}

pub fn simulate(seed: u64, replicates: usize, items: &[usize], rates: &[f64], background: f64, alpha: f64) -> BudgetSimResult {
    let mut rng = XorShift::new(seed);
    let mut sizes = Vec::new();
    let mut summary = serde_json::Map::new();
    for &n in items {
        let grid: Vec<Cell> = rates
            .iter()
            .map(|&r| Cell { rate: r, power: rate_of(&mut rng, replicates, |g| planted(g, n, r, background), alpha) })
            .collect();
        let min = grid.iter().find(|c| c.power >= 0.80).map(|c| c.rate);
        let zero = rate_of(&mut rng, replicates, |g| planted(g, n, 0.0, background), alpha);
        let agree = rate_of(&mut rng, replicates, |_| vec![0i8; n], alpha);
        let coin_rate = rate_of(&mut rng, replicates, |g| coin(g, n), alpha);
        summary.insert(
            format!("min_detectable_flip_diff_at_n_{n}"),
            serde_json::to_value(min).unwrap(),
        );
        sizes.push(SizeRow {
            items: n,
            min_detectable_flip_diff: min,
            grid,
            zero_effect_detection_rate: zero,
            always_agree_detection_rate: agree,
            coin_flip_detection_rate: coin_rate,
        });
    }
    let max_agree = sizes.iter().map(|s| s.always_agree_detection_rate).fold(0.0, f64::max);
    summary.insert("max_always_agree_detection_rate".into(), max_agree.into());
    BudgetSimResult {
        replicates,
        bootstrap_resamples: BOOTSTRAP_RESAMPLES,
        background,
        alpha,
        sizes,
        summary: serde_json::Value::Object(summary),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn always_agree_never_detects() {
        let mut rng = XorShift::new(1);
        assert!(!detects(&mut rng, &vec![0i8; 100], 0.05));
    }

    #[test]
    fn all_positive_detects() {
        let mut rng = XorShift::new(1);
        assert!(detects(&mut rng, &vec![1i8; 50], 0.05));
    }

    #[test]
    fn deterministic_and_monotone() {
        let a = simulate(7, 40, &[100], &[0.0, 0.2], 0.01, 0.05);
        let b = simulate(7, 40, &[100], &[0.0, 0.2], 0.01, 0.05);
        assert_eq!(a, b);
        let g = &a.sizes[0].grid;
        assert!(g[1].power > g[0].power);
        assert_eq!(a.sizes[0].always_agree_detection_rate, 0.0);
    }
}
