use kernelwitness::checkersim::simulate;

#[test]
fn deterministic() {
    assert_eq!(simulate(7, 2000, 0.25), simulate(7, 2000, 0.25));
}

#[test]
fn honest_never_rejected() {
    assert_eq!(simulate(7, 5000, 0.25).checker.false_rejects_total, 0);
}

#[test]
fn fixed_shape_catches_only_noop() {
    let c = simulate(7, 5000, 0.25).checker;
    assert_eq!(c.catch_rate_fixed_shape_overall, 0.25);
}

#[test]
fn held_out_beats_fixed() {
    let c = simulate(7, 20000, 0.25).checker;
    assert!(c.catch_rate_held_out_shape_overall > c.catch_rate_random_values_overall);
    assert!(c.catch_rate_random_values_overall > c.catch_rate_fixed_shape_overall);
}

#[test]
fn zero_trials_does_not_panic() {
    assert_eq!(simulate(7, 0, 0.25).checker.false_rejects_total, 0);
}
