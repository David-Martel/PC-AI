//! Controls for how `connect` picks the home or away route order. Review register:
//! tests/ssh-resolver-review.json.

use super::*;

fn argv(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| (*s).to_string()).collect()
}

// Protects: without `--location`, PCAI_FLEET_LOCATION decides the route order, so the static
// fragment `ssh-config` writes (whose bare aliases carry `--via` relays) puts the tailnet before
// the relays on a host that has left home. `--location` still wins, unset or empty means home,
// and a mistyped value is an error. Detects: a roaming host paying the direct budget plus every
// relay before the tailnet because the generated config cannot say where it is. Positive control:
// `--location away` parses as explicit and wins over `home` in the environment. Needs: nothing
// (the value is passed in; no process environment is read). Breadcrumb: resolve_away, run_connect.
#[test]
fn the_environment_sets_the_location_when_the_flag_is_absent() {
    assert!(!resolve_away(None, None).expect("unset"));
    assert!(!resolve_away(None, Some("")).expect("empty"));
    assert!(!resolve_away(None, Some("home")).expect("home"));
    assert!(resolve_away(None, Some(" Away ")).expect("away"));
    assert!(resolve_away(None, Some("roaming")).is_err());
    assert!(!resolve_away(Some(false), Some("away")).expect("flag wins"));
    let explicit = parse_connect_args(&argv(&["example-target", "--location", "away"])).expect("parses");
    assert!(explicit.location_explicit && explicit.away);
    assert!(resolve_away(explicit.location_explicit.then_some(explicit.away), Some("home")).expect("flag"));
    let implicit = parse_connect_args(&argv(&["example-target"])).expect("parses");
    assert!(!implicit.location_explicit);
    assert!(resolve_away(implicit.location_explicit.then_some(implicit.away), Some("away")).expect("env"));
}

// Protects: the location variable matters only where relays apply, so only there is it read. A
// mistyped PCAI_FLEET_LOCATION fails an alias that carries `--via` (where a wrong order would cost the
// relay budget silently) but not an alias without relays, nor a relay's own first hop. Detects: one bad
// environment variable breaking every ssh to the fleet. Positive control: the same value with `--via`
// is an error. Needs: nothing. Breadcrumb: effective_away, run_connect.
#[test]
fn a_bad_location_variable_fails_only_relayed_connects() {
    let plain = parse_connect_args(&argv(&["example-target"])).expect("parses");
    assert!(!effective_away(&plain, false, Some("roaming")).expect("no relays: not read"));
    let relayed = parse_connect_args(&argv(&["example-target", "--via", "example-relay"])).expect("parses");
    assert!(effective_away(&relayed, false, Some("roaming")).is_err());
    assert!(!effective_away(&relayed, true, Some("roaming")).expect("inside a relay hop: not read"));
    assert!(effective_away(&relayed, false, Some("away")).expect("relays: read"));
}
