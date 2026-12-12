//! A gateway that adds prefixwise-edge keeps its own serde_json as it was: objects with sorted keys (no
//! `preserve_order`) and numbers read as numbers (no `arbitrary_precision`).

#[test]
fn the_hosts_serde_json_still_sorts_keys() {
    let v: serde_json::Value = serde_json::from_str(r#"{"model": "m", "max_tokens": 64}"#).unwrap();
    assert_eq!(
        serde_json::to_string(&v).unwrap(),
        r#"{"max_tokens":64,"model":"m"}"#,
        "serde_json's preserve_order is on in the host: a dependency turned it on"
    );
}

#[test]
fn the_hosts_serde_json_reads_numbers_as_numbers() {
    let v: serde_json::Value = serde_json::from_str("1.10").unwrap();
    assert_eq!(
        v.to_string(),
        "1.1",
        "serde_json's arbitrary_precision is on in the host: a dependency turned it on"
    );
}

#[test]
fn the_edge_records_what_the_host_sends() {
    // The host's body, as its serde_json writes it (sorted), is what the edge reads.
    let host = serde_json::json!({"model": "m", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]});
    let body = prefixwise_edge::json::Value::from(&host);
    let keys: Vec<&String> = body.as_object().unwrap().keys().collect();
    assert_eq!(keys, ["max_tokens", "messages", "model"]);
}
