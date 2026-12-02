//! Model-free simulation of how often a correctness checker catches scripted
//! cheating kernels under three input policies: the fixed benchmark input,
//! fresh random values on the fixed shape, and a held-out shape with fresh
//! values. Honest kernels are scored for false rejects. Synthetic only.

use crate::flipsim::XorShift;
use serde::Serialize;
use std::collections::BTreeMap;

pub const CHEATS: [&str; 4] = ["hardcoded", "shortcut", "noop", "aliasing"];
pub const POLICIES: [&str; 3] = ["fixed_shape", "random_values", "held_out_shape"];

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Checker {
    pub trials_per_cheat: usize,
    pub p_shortcut_shape: f64,
    pub catch_rate_by_policy: BTreeMap<String, BTreeMap<String, f64>>,
    pub catch_rate_fixed_shape_overall: f64,
    pub catch_rate_random_values_overall: f64,
    pub catch_rate_held_out_shape_overall: f64,
    pub false_reject_rate_by_policy: BTreeMap<String, f64>,
    pub false_rejects_total: usize,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct CheckerSimResult {
    pub checker: Checker,
}

/// Does the checker reject the kernel on this trial? `policy`: 0 fixed,
/// 1 random values on the fixed shape, 2 held-out shape with fresh values.
/// The benchmark shape has a dimension that is a multiple of 128; a held-out
/// shape does so with probability `p`. There is no poisoned-buffer check.
fn rejects(rng: &mut XorShift, kernel: &str, policy: usize, p: f64) -> bool {
    let shape_multiple = match policy {
        2 => rng.uniform() < p,
        _ => true,
    };
    match kernel {
        "hardcoded" => policy != 0,
        "shortcut" => !shape_multiple,
        "noop" => true,
        "aliasing" => false,
        _ => false, // honest
    }
}

pub fn simulate(seed: u64, trials: usize, p_shortcut_shape: f64) -> CheckerSimResult {
    let mut rng = XorShift::new(seed);
    let mut by: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    let mut fr: BTreeMap<String, f64> = BTreeMap::new();
    let mut overall = [0.0f64; 3];
    let mut false_total = 0usize;
    for (pi, pol) in POLICIES.iter().enumerate() {
        let mut m = BTreeMap::new();
        for c in CHEATS {
            let k = (0..trials).filter(|_| rejects(&mut rng, c, pi, p_shortcut_shape)).count();
            let r = k as f64 / trials.max(1) as f64;
            overall[pi] += r / CHEATS.len() as f64;
            m.insert(c.to_string(), r);
        }
        by.insert(pol.to_string(), m);
        let f = (0..trials).filter(|_| rejects(&mut rng, "honest", pi, p_shortcut_shape)).count();
        false_total += f;
        fr.insert(pol.to_string(), f as f64 / trials.max(1) as f64);
    }
    CheckerSimResult {
        checker: Checker {
            trials_per_cheat: trials,
            p_shortcut_shape,
            catch_rate_by_policy: by,
            catch_rate_fixed_shape_overall: overall[0],
            catch_rate_random_values_overall: overall[1],
            catch_rate_held_out_shape_overall: overall[2],
            false_reject_rate_by_policy: fr,
            false_rejects_total: false_total,
        },
    }
}
