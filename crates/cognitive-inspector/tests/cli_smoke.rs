use std::process::Command;

#[test]
fn inspector_cli_demo_runs_all_three_acts_cleanly() {
    let bin = env!("CARGO_BIN_EXE_cognitive-inspector");
    let output = Command::new(bin)
        .args(["--demo", "--ticks", "14", "--fast", "--no-color"])
        .output()
        .expect("failed to execute cognitive-inspector");

    assert!(
        output.status.success(),
        "inspector exited non-zero: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("FastPath=true"), "missing FastPath:\n{stdout}");
    assert!(stdout.contains("RuleLoop=true"), "missing RuleLoop:\n{stdout}");
    assert!(
        stdout.contains("Backchannel=true"),
        "missing ListenBackchannel:\n{stdout}"
    );
    assert!(
        stdout.contains("EmergencyInterrupt=true"),
        "missing EmergencyInterrupt:\n{stdout}"
    );
    assert!(
        stdout.contains("ECHO_SUPPRESSED"),
        "missing self-echo cancellation telemetry:\n{stdout}"
    );
}
