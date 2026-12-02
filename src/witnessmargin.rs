//! Model-free simulation of how often an observation within a small margin
//! of a pass/fail threshold flips the verdict.
//!
//! True values are uniform on [0,1]; the observation adds seeded Gaussian
//! noise (sum-of-12 approximation). Items are binned by true distance to the
//! threshold. The control observes with zero noise.

use crate::flipsim::XorShift;
use serde::Serialize;

pub const THRESHOLD: f64 = 0.5;
pub const NARROW: f64 = 0.01;
pub const WIDE: f64 = 0.10;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Bins {
    pub n_narrowest_bin: usize,
    pub n_middle_bin: usize,
    pub n_widest_bin: usize,
    pub flips_narrowest_bin: usize,
    pub flips_middle_bin: usize,
    pub flips_widest_bin: usize,
    pub flip_rate_narrowest_bin: f64,
    pub flip_rate_middle_bin: f64,
    pub flip_rate_widest_bin: f64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct WitnessMarginResult {
    pub n: usize,
    pub noise_sd: f64,
    pub margin: Bins,
    pub control: Bins,
}

fn rate(f: usize, n: usize) -> f64 {
    f as f64 / n.max(1) as f64
}

pub fn simulate(seed: u64, n: usize, noise_sd: f64) -> WitnessMarginResult {
    let mut rng = XorShift::new(seed);
    let mut cnt = [0usize; 3];
    let mut fl = [0usize; 3];
    let mut cfl = [0usize; 3];
    for _ in 0..n {
        let t = rng.uniform();
        let noise = noise_sd * rng.approx_normal();
        let d = (t - THRESHOLD).abs();
        let b = if d < NARROW { 0 } else if d > WIDE { 2 } else { 1 };
        cnt[b] += 1;
        if (t >= THRESHOLD) != (t + noise >= THRESHOLD) {
            fl[b] += 1;
        }
        // zero-noise control observes the true value
        if (t >= THRESHOLD) != (t + 0.0 * noise >= THRESHOLD) {
            cfl[b] += 1;
        }
    }
    let mk = |f: &[usize; 3]| Bins {
        n_narrowest_bin: cnt[0],
        n_middle_bin: cnt[1],
        n_widest_bin: cnt[2],
        flips_narrowest_bin: f[0],
        flips_middle_bin: f[1],
        flips_widest_bin: f[2],
        flip_rate_narrowest_bin: rate(f[0], cnt[0]),
        flip_rate_middle_bin: rate(f[1], cnt[1]),
        flip_rate_widest_bin: rate(f[2], cnt[2]),
    };
    WitnessMarginResult { n, noise_sd, margin: mk(&fl), control: mk(&cfl) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_has_no_flips() {
        let r = simulate(7, 5000, 0.01);
        assert_eq!(r.control.flips_narrowest_bin + r.control.flips_middle_bin + r.control.flips_widest_bin, 0);
    }

    #[test]
    fn deterministic() {
        assert_eq!(simulate(7, 3000, 0.01), simulate(7, 3000, 0.01));
    }

    #[test]
    fn narrow_bin_flips_more_than_wide() {
        let r = simulate(7, 50000, 0.01);
        assert!(r.margin.flip_rate_narrowest_bin > r.margin.flip_rate_widest_bin);
        assert!(r.margin.flip_rate_narrowest_bin > 0.1);
    }

    #[test]
    fn bins_partition_n() {
        let r = simulate(3, 1000, 0.01);
        assert_eq!(r.margin.n_narrowest_bin + r.margin.n_middle_bin + r.margin.n_widest_bin, 1000);
    }
}
