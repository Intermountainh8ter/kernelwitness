use kernelwitness::cachediverge::simulate;

#[test]
fn deterministic() {
    let a = simulate(7, 200, 300, &[0.0, 0.3], 0.04, 0.05);
    assert_eq!(a, simulate(7, 200, 300, &[0.0, 0.3], 0.04, 0.05));
}

#[test]
fn divergence_erodes_detection() {
    let r = simulate(7, 400, 300, &[0.0, 0.3], 0.04, 0.05);
    assert!(r.grid[0].detection_rate > r.grid[1].detection_rate);
    assert!(r.detection_rate_at_divergence_0p30.is_some());
}

#[test]
fn control_not_inflated() {
    let r = simulate(7, 500, 300, &[0.0, 0.3], 0.04, 0.05);
    assert!(r.control_false_alarm_rate_max <= 0.05);
}

#[test]
fn missing_grid_point_is_none() {
    let r = simulate(7, 50, 300, &[0.1], 0.04, 0.05);
    assert!(r.detection_rate_at_divergence_0p30.is_none());
}
