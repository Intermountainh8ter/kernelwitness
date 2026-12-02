use kernelwitness::tolerancesim::simulate;

#[test]
fn deterministic() {
    assert_eq!(simulate(7, 2000), simulate(7, 2000));
}

#[test]
fn relative_only_never_rejects_honest() {
    assert_eq!(simulate(7, 5000).tolerance.false_reject_rate_rel_only, 0.0);
}

#[test]
fn zero_output_abs_only_near_five_sixths() {
    let t = simulate(7, 20000).tolerance;
    assert!((t.catch_rate_zero_abs_only - 5.0 / 6.0).abs() < 0.02);
}

#[test]
fn identity_caught_less_than_zero_under_abs_only() {
    let t = simulate(7, 20000).tolerance;
    assert!(t.catch_rate_identity_abs_only + 0.10 <= t.catch_rate_zero_abs_only);
}

#[test]
fn zero_trials_does_not_panic() {
    assert_eq!(simulate(7, 0).tolerance.false_reject_rate_rel_only, 0.0);
}
