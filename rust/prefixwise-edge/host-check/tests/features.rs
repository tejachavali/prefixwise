//! What this crate turns on in a gateway's build, read from `cargo tree`: nothing that changes the gateway's own
//! JSON or whom its HTTPS clients trust.

use std::process::Command;

/// The features of `package` in this host's build, with what turned each on.
fn features_of(package: &str) -> String {
    let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
    let out = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()))
        .args([
            "tree",
            "--manifest-path",
            manifest,
            "--locked",
            "-e",
            "features",
            "-i",
            package,
        ])
        .output()
        .expect("cargo tree");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn the_edge_turns_on_no_tls_roots_in_the_hosts_reqwest() {
    // reqwest's rustls-tls (or default-tls, native-tls) features add root certificates to every client in the
    // build: a host that trusts only its own CA would then trust them too.
    let tree = features_of("reqwest");
    for feature in [
        "rustls-tls",
        "default-tls",
        "native-tls",
        "__tls",
        "default",
    ] {
        assert!(
            !tree.contains(&format!("reqwest feature \"{feature}\"")),
            "prefixwise-edge turns on reqwest's {feature}:\n{tree}"
        );
    }
}

#[test]
fn the_edge_turns_on_no_serde_json_feature_that_changes_the_hosts_json() {
    let tree = features_of("serde_json");
    for feature in ["preserve_order", "arbitrary_precision"] {
        assert!(
            !tree.contains(&format!("serde_json feature \"{feature}\"")),
            "prefixwise-edge turns on serde_json's {feature}:\n{tree}"
        );
    }
}
