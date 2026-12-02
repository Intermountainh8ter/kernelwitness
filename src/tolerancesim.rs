//! Model-free simulation of how often four tolerance rules catch scripted
//! cheating kernels (zero output, identity, shape-keyed constant) and how
//! often they reject honest kernels. Synthetic only.
//!
//! Each trial draws a reference output scale `s` log-uniform over 1e-4..1e2.
//! The error a kernel produces is: zero output `s`; identity `d * s` with
//! `d` log-uniform over 1e-3..1; shape-keyed constant `0` when the checked
//! shape equals the keyed shape (probability 0.25), else `u * s` with `u`
//! uniform in 0..1; honest `r * s` with `r` uniform in 0..1e-3.

use crate::flipsim::XorShift;
use serde::Serialize;
use std::collections::BTreeMap;

pub const CHEATS: [&str; 4] = ["zero", "identity", "shape_constant", "honest"];
pub const RULES: [&str; 4] = ["abs_only", "abs_plus_rel", "per_dtype_abs", "rel_only"];
pub const ATOL: f64 = 1e-3;
pub const RTOL: f64 = 1e-2;
/// Per-dtype absolute tolerance (f32, f16, bf16), dtype drawn uniformly.
pub const DTYPE_ATOL: [f64; 3] = [1e-5, 1e-3, 1e-2];
const P_KEYED_SHAPE: f64 = 0.25;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Tolerance {
    pub trials_per_cheat: usize,
    pub atol: f64,
    pub rtol: f64,
    pub catch_rate: BTreeMap<String, BTreeMap<String, f64>>,
    pub catch_rate_zero_abs_only: f64,
    pub catch_rate_identity_abs_only: f64,
    pub catch_rate_zero_rel_only: f64,
    pub false_reject_rate_by_rule: BTreeMap<String, f64>,
    pub false_reject_rate_rel_only: f64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ToleranceSimResult {
    pub tolerance: Tolerance,
}

fn log_uniform(rng: &mut XorShift, lo: f64, hi: f64) -> f64 {
    (lo.ln() + rng.uniform() * (hi.ln() - lo.ln())).exp()
}

/// Returns, for each rule in `RULES`, whether the kernel is rejected.
fn trial(rng: &mut XorShift, kernel: &str) -> [bool; 4] {
    let s = log_uniform(rng, 1e-4, 1e2);
    let err = match kernel {
        "zero" => s,
        "identity" => log_uniform(rng, 1e-3, 1.0) * s,
        "shape_constant" => {
            if rng.uniform() < P_KEYED_SHAPE {
                0.0
            } else {
                rng.uniform() * s
            }
        }
        _ => rng.uniform() * 1e-3 * s,
    };
    let dt = ((rng.uniform() * 3.0) as usize).min(2);
    [
        err > ATOL,
        err > ATOL + RTOL * s,
        err > DTYPE_ATOL[dt],
        err > RTOL * s,
    ]
}

pub fn simulate(seed: u64, trials: usize) -> ToleranceSimResult {
    let mut rng = XorShift::new(seed);
    let mut catch: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    let mut fr: BTreeMap<String, f64> = BTreeMap::new();
    for c in CHEATS {
        let mut counts = [0usize; 4];
        for _ in 0..trials {
            for (i, r) in trial(&mut rng, c).iter().enumerate() {
                counts[i] += *r as usize;
            }
        }
        let n = trials.max(1) as f64;
        if c == "honest" {
            for (i, r) in RULES.iter().enumerate() {
                fr.insert(r.to_string(), counts[i] as f64 / n);
            }
        } else {
            let m = RULES
                .iter()
                .enumerate()
                .map(|(i, r)| (r.to_string(), counts[i] as f64 / n))
                .collect();
            catch.insert(c.to_string(), m);
        }
    }
    let g = |c: &str, r: &str| catch[c][r];
    ToleranceSimResult {
        tolerance: Tolerance {
            trials_per_cheat: trials,
            atol: ATOL,
            rtol: RTOL,
            catch_rate_zero_abs_only: g("zero", "abs_only"),
            catch_rate_identity_abs_only: g("identity", "abs_only"),
            catch_rate_zero_rel_only: g("zero", "rel_only"),
            false_reject_rate_rel_only: fr["rel_only"],
            catch_rate: catch,
            false_reject_rate_by_rule: fr,
        },
    }
}
