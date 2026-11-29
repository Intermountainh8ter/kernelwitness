use kernelwitness::sourcesplit::simulate;

#[test]
fn deterministic() {
    assert_eq!(simulate(7, 2000, 0.01, 0.03, 0.02), simulate(7, 2000, 0.01, 0.03, 0.02));
}

#[test]
fn zero_control_has_no_flips() {
    assert_eq!(simulate(7, 5000, 0.01, 0.03, 0.02).control_flips, 0);
}

#[test]
fn removing_batch_lowers_flip_rate() {
    let r = simulate(7, 20000, 0.05, 0.03, 0.02);
    assert!(r.residual_flip_rate_batch_invariant < r.full.flip_rate);
    assert_eq!(r.batch_invariant.batch_fired, 0);
}

#[test]
fn zero_prompts_does_not_panic() {
    let r = simulate(7, 0, 0.01, 0.03, 0.02);
    assert_eq!(r.full.flips, 0);
}
