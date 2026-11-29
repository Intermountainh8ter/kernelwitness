//! Model-free simulation that bins argmax flips between two f32
//! accumulation orders by the true logit gap decile.
//!
//! Same construction as `cachesim`: two logits are f32 dot products, a bias
//! sets the true gap to an exponential draw with mean `gap_mean`. Gap deciles
//! are the deciles of that exponential distribution. The control compares the
//! first order with itself.

use crate::cachesim::chunked_dot;
use crate::flipsim::XorShift;
use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct FlipBins {
    pub flips: usize,
    pub rate_overall: f64,
    pub flips_by_decile: Vec<usize>,
    pub share_in_lowest_margin_decile: Option<f64>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct MarginSimResult {
    pub positions: usize,
    pub hidden: usize,
    pub gap_mean: f64,
    pub chunk_hit: usize,
    pub chunk_miss: usize,
    pub flip: FlipBins,
    pub control: FlipBins,
}

fn normal_vec(rng: &mut XorShift, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.approx_normal() as f32).collect()
}

/// Decile index 0..=9 of an exponential draw with the given mean.
fn decile(gap: f64, mean: f64) -> usize {
    let u = 1.0 - (-gap / mean).exp(); // CDF
    ((u * 10.0).floor() as usize).min(9)
}

fn finish(flips: usize, bins: Vec<usize>, positions: usize) -> FlipBins {
    let share = if flips >= 10 { Some(bins[0] as f64 / flips as f64) } else { None };
    FlipBins {
        flips,
        rate_overall: flips as f64 / positions.max(1) as f64,
        flips_by_decile: bins,
        share_in_lowest_margin_decile: share,
    }
}

pub fn simulate(seed: u64, positions: usize, hidden: usize, gap_mean: f64, chunk_hit: usize, chunk_miss: usize) -> MarginSimResult {
    let mut rng = XorShift::new(seed);
    let (mut bins, mut cbins) = (vec![0usize; 10], vec![0usize; 10]);
    let (mut flips, mut cflips) = (0usize, 0usize);
    for _ in 0..positions {
        let x = normal_vec(&mut rng, hidden);
        let wa = normal_vec(&mut rng, hidden);
        let wb = normal_vec(&mut rng, hidden);
        let gap = -gap_mean * (1.0 - rng.uniform()).ln();
        let d = decile(gap, gap_mean);
        let a_hit = chunked_dot(&x, &wa, chunk_hit);
        let b_raw_hit = chunked_dot(&x, &wb, chunk_hit);
        let bias = a_hit - b_raw_hit - gap as f32;
        let b_hit = b_raw_hit + bias;
        let a_miss = chunked_dot(&x, &wa, chunk_miss);
        let b_miss = chunked_dot(&x, &wb, chunk_miss) + bias;
        let a_c = chunked_dot(&x, &wa, chunk_hit);
        let b_c = chunked_dot(&x, &wb, chunk_hit) + bias;
        if (a_hit >= b_hit) != (a_miss >= b_miss) {
            flips += 1;
            bins[d] += 1;
        }
        if (a_hit >= b_hit) != (a_c >= b_c) {
            cflips += 1;
            cbins[d] += 1;
        }
    }
    MarginSimResult {
        positions,
        hidden,
        gap_mean,
        chunk_hit,
        chunk_miss,
        flip: finish(flips, bins, positions),
        control: finish(cflips, cbins, positions),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_has_no_flips() {
        let r = simulate(7, 500, 256, 0.01, 16, 48);
        assert_eq!(r.control.flips, 0);
        assert_eq!(r.control.flips_by_decile.iter().sum::<usize>(), 0);
    }

    #[test]
    fn deterministic_and_bins_sum() {
        let r = simulate(7, 2000, 512, 0.01, 16, 48);
        assert_eq!(r, simulate(7, 2000, 512, 0.01, 16, 48));
        assert_eq!(r.flip.flips_by_decile.iter().sum::<usize>(), r.flip.flips);
    }

    #[test]
    fn decile_edges() {
        assert_eq!(decile(0.0, 1.0), 0);
        assert_eq!(decile(100.0, 1.0), 9);
    }

    #[test]
    fn share_undefined_below_ten_flips() {
        assert_eq!(finish(9, vec![9, 0, 0, 0, 0, 0, 0, 0, 0, 0], 100).share_in_lowest_margin_decile, None);
    }
}
