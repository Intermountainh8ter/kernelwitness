use kernelwitness::nsweep::simulate;

#[test]
fn deterministic() {
    let a = simulate(7, 200, &[55, 300], 0.02, 0.01, 0.05);
    let b = simulate(7, 200, &[55, 300], 0.02, 0.01, 0.05);
    assert_eq!(a, b);
}

#[test]
fn power_grows_with_n() {
    let r = simulate(7, 400, &[55, 1000], 0.05, 0.01, 0.05);
    assert!(r.grid[1].detection_rate > r.grid[0].detection_rate);
    assert!(r.detection_rate_at_n_300.is_none());
    assert!(r.detection_rate_at_n_55.is_some());
}

#[test]
fn control_not_inflated() {
    let r = simulate(7, 500, &[100, 300], 0.02, 0.01, 0.05);
    assert!(r.control_false_alarm_rate_max <= 0.05);
}
