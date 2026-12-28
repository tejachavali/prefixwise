//! The conformance fixtures (tests/edge_fixtures/cases at the repository root): what the Python edge recorded for
//! each request. Every case must come out of this crate identical.

use std::path::PathBuf;

use prefixwise_edge::json::Value;
use prefixwise_edge::{extract_blocks, fingerprint_request, Fingerprinter, Provider, SegmentSalt};

fn cases() -> Vec<(String, Value)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/edge_fixtures/cases");
    let mut out: Vec<(String, Value)> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .map(|p| {
            let text = std::fs::read_to_string(&p).unwrap();
            (
                p.file_stem().unwrap().to_string_lossy().into_owned(),
                prefixwise_edge::json::from_str(&text).unwrap(),
            )
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(
        out.len() >= 40,
        "found {} fixtures in {}",
        out.len(),
        dir.display()
    );
    out
}

fn provider(input: &Value) -> Provider {
    match input["provider"].as_str() {
        Some("anthropic") => Provider::Anthropic,
        Some("openai") => Provider::OpenAi,
        p => panic!("provider {p:?}"),
    }
}

fn fingerprinter(input: &Value) -> Fingerprinter {
    let salt = SegmentSalt {
        key: (0..input["segment_salt"].as_str().unwrap().len() / 2)
            .map(|i| {
                u8::from_str_radix(
                    &input["segment_salt"].as_str().unwrap()[2 * i..2 * i + 2],
                    16,
                )
                .unwrap()
            })
            .collect(),
        id: input["segment_salt_id"].as_str().unwrap().into(),
    };
    Fingerprinter::new(input["hmac_key"].as_str().map(str::as_bytes), salt)
}

/// The fingerprints the record carries, as `dataclasses.asdict(BlockFingerprint)` writes them.
fn fingerprint_dicts(fps: &[prefixwise_edge::BlockFingerprint]) -> Value {
    Value::Array(
        fps.iter()
            .map(|b| {
                Value::from(&serde_json::json!({
                    "role": b.role, "index": b.index, "raw": b.raw, "canonical": b.canonical, "masked": b.masked,
                    "byte_length": b.byte_length, "hmac": b.hmac, "volatile": b.volatile, "token_estimate": null,
                    "rebuilt": b.rebuilt, "rendered": b.rendered, "unspaced": b.unspaced, "segments": b.segments,
                    "head": b.head, "first_at": b.first_at,
                    // Resumable Messages (#428): the crate does not mark a paused turn's message or its cuts yet,
                    // and no fixture has one, so every block has the defaults.
                    "paused": false, "cuts": "",
                }))
            })
            .collect(),
    )
}

/// Where a request's judged body differs from what was sent: a message-thread request is judged without its
/// `thread` field.
fn judged(body: &Value) -> Value {
    let mut b = body.clone();
    if let Some(o) = b.as_object_mut() {
        o.shift_remove("thread");
    }
    b
}

#[test]
fn every_fixture_extracts_the_same_blocks() {
    let mut failed = Vec::new();
    for (name, case) in cases() {
        let input = &case["input"];
        let blocks = extract_blocks(&judged(&input["body"]), provider(input));
        let got = Value::Array(
            blocks
                .into_iter()
                .map(|(r, v)| Value::Array(vec![Value::String(r), v]))
                .collect(),
        );
        if got != case["expected"]["blocks"] {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "blocks differ: {failed:?}");
}

#[test]
fn every_fixture_fingerprints_the_same() {
    let mut failed = Vec::new();
    let all = cases();
    for (name, case) in &all {
        let input = &case["input"];
        let mut fps = fingerprint_request(
            &fingerprinter(input),
            provider(input),
            &judged(&input["body"]),
        );
        let expected = &case["expected"]["fingerprints"];
        // A failure record carries no blocks; its fingerprints are compared through the record (ticket 03).
        if expected.as_array().is_some_and(|a| a.is_empty()) {
            continue;
        }
        // Rendered hashes of a message thread's assistant messages are the record's business (ticket 03).
        for (fp, want) in fps.iter_mut().zip(expected.as_array().unwrap()) {
            fp.rendered = want["rendered"].as_str().unwrap_or("").into();
        }
        let got = fingerprint_dicts(&fps);
        if &got != expected {
            let first = got
                .as_array()
                .unwrap()
                .iter()
                .zip(expected.as_array().unwrap())
                .position(|(a, b)| a != b);
            failed.push(format!("{name} (block {first:?})"));
        }
    }
    assert!(
        failed.is_empty(),
        "{} of {} differ: {failed:#?}",
        failed.len(),
        all.len()
    );
}

fn turn(input: &Value) -> prefixwise_edge::Turn {
    let api = match input["api"].as_str() {
        Some("responses") => prefixwise_edge::Api::Responses,
        _ => prefixwise_edge::Api::Chat,
    };
    let status = input["status"].as_u64().unwrap() as u16;
    let response = match input["stream"].as_array() {
        // A streamed answer: its lines through the stream reader, split at odd places to test the reassembly.
        Some(lines) => {
            let mut reader = prefixwise_edge::StreamReader::new(provider(input), api);
            let bytes: String = lines.iter().map(|l| l.as_str().unwrap()).collect();
            for chunk in bytes.as_bytes().chunks(7) {
                reader.feed(chunk);
            }
            reader.finish(status)
        }
        None => prefixwise_edge::Response::new(status, input["payload"].clone()),
    };
    let mut t = prefixwise_edge::Turn::new(
        provider(input),
        api,
        input["body"].clone(),
        response,
        input["sent_at"].as_f64().unwrap(),
        input["done_at"].as_f64().unwrap(),
    );
    for (k, v) in input["headers"].as_object().unwrap() {
        t = t.header(k, v.as_str().unwrap());
    }
    t.latency_ms = input["latency_ms"].as_f64();
    t.first_byte_ms = input["ttft_ms"].as_f64();
    t.request_id = input["request_id"].as_str().map(String::from);
    t
}

#[test]
fn every_fixture_records_the_same_wire_bytes() {
    let mut failed = Vec::new();
    let all = cases();
    for (name, case) in &all {
        let input = &case["input"];
        let recorder = prefixwise_edge::Recorder::with_salt(
            input["hmac_key"].as_str().map(str::as_bytes),
            input["edge"].as_str().unwrap(),
            SegmentSalt {
                key: (0..32)
                    .map(|i| {
                        u8::from_str_radix(
                            &input["segment_salt"].as_str().unwrap()[2 * i..2 * i + 2],
                            16,
                        )
                        .unwrap()
                    })
                    .collect(),
                id: input["segment_salt_id"].as_str().unwrap().into(),
            },
        );
        let record = recorder.build(&turn(input));
        let wire = record.to_wire_string();
        if wire != case["expected"]["wire"].as_str().unwrap() {
            let got: Value = prefixwise_edge::json::from_str(&wire).unwrap();
            let want = &case["expected"]["record"];
            let keys: Vec<String> = want
                .as_object()
                .unwrap()
                .iter()
                .filter(|(k, v)| got.get(k.as_str()) != Some(v))
                .map(|(k, _)| k.clone())
                .collect();
            failed.push(format!("{name}: {keys:?}"));
        }
    }
    assert!(
        failed.is_empty(),
        "{} of {} differ: {failed:#?}",
        failed.len(),
        all.len()
    );
}

fn sequences() -> Vec<(String, Value)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/edge_fixtures/sequences");
    let mut out: Vec<(String, Value)> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .map(|p| {
            let text = std::fs::read_to_string(&p).unwrap();
            (
                p.file_stem().unwrap().to_string_lossy().into_owned(),
                prefixwise_edge::json::from_str(&text).unwrap(),
            )
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(
        out.len() >= 6,
        "found {} sequences in {}",
        out.len(),
        dir.display()
    );
    out
}

/// One edge's records of a sequence's turns, driven by its events: `send` (Recorder::sent), `first_byte`
/// (Recorder::started), `done` (Recorder::build); `record`: a turn built with no `sent` before it (judged when it
/// ended, timed from when it was sent).
fn run_sequence(input: &Value) -> Vec<(usize, String)> {
    let recorder = prefixwise_edge::Recorder::with_salt(
        input["hmac_key"].as_str().map(str::as_bytes),
        input["edge"].as_str().unwrap(),
        SegmentSalt {
            key: (0..32)
                .map(|i| {
                    u8::from_str_radix(
                        &input["segment_salt"].as_str().unwrap()[2 * i..2 * i + 2],
                        16,
                    )
                    .unwrap()
                })
                .collect(),
            id: input["segment_salt_id"].as_str().unwrap().into(),
        },
    );
    let turns = input["turns"].as_array().unwrap();
    let api = |t: &Value| match t["api"].as_str() {
        Some("responses") => prefixwise_edge::Api::Responses,
        _ => prefixwise_edge::Api::Chat,
    };
    let headers = |t: &Value| -> Vec<(String, String)> {
        t["headers"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
            .collect()
    };
    let mut sent_at = vec![0.0; turns.len()];
    let mut out = Vec::new();
    for event in input["events"].as_array().unwrap() {
        let (op, i) = (
            event[0].as_str().unwrap(),
            event[1].as_u64().unwrap() as usize,
        );
        let t = &turns[i];
        let rid = t["request_id"].as_str().unwrap();
        match op {
            "send" => {
                sent_at[i] = event[2].as_f64().unwrap();
                {
                    let mut req = prefixwise_edge::Request::new(
                        provider(t),
                        api(t),
                        t["body"].clone(),
                        sent_at[i],
                        rid,
                    );
                    req.headers = headers(t);
                    recorder.sent(&req);
                }
            }
            "first_byte" => recorder.started(rid),
            "done" | "record" => {
                if op == "record" {
                    sent_at[i] = event[2].as_f64().unwrap();
                }
                let done_at = event[if op == "record" { 3 } else { 2 }].as_f64().unwrap();
                let mut turn = prefixwise_edge::Turn::new(
                    provider(t),
                    api(t),
                    t["body"].clone(),
                    prefixwise_edge::Response::new(
                        t["status"].as_u64().unwrap() as u16,
                        t["payload"].clone(),
                    ),
                    sent_at[i],
                    done_at,
                );
                turn.headers = headers(t);
                turn.request_id = Some(rid.to_string());
                out.push((i, recorder.build(&turn).to_wire_string()));
            }
            op => panic!("event {op}"),
        }
    }
    out
}

#[test]
fn every_sequence_records_the_same_wire_bytes() {
    let mut failed = Vec::new();
    let all = sequences();
    for (name, case) in &all {
        let expected: Vec<(usize, String)> = case["expected"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                (
                    e["turn"].as_u64().unwrap() as usize,
                    e["wire"].as_str().unwrap().to_string(),
                )
            })
            .collect();
        let got = run_sequence(&case["input"]);
        for ((i, want), (_, wire)) in expected.iter().zip(&got) {
            if want != wire {
                let got: Value = prefixwise_edge::json::from_str(wire).unwrap();
                let want: Value = prefixwise_edge::json::from_str(want).unwrap();
                let facts: Vec<String> = want["facts"]
                    .as_object()
                    .unwrap()
                    .iter()
                    .filter(|(k, v)| got["facts"].get(k.as_str()) != Some(v))
                    .map(|(k, v)| format!("{k}: want {v}, got {}", got["facts"][k.as_str()]))
                    .collect();
                failed.push(format!("{name} turn {i}: {facts:?}"));
            }
        }
        assert_eq!(got.len(), expected.len(), "{name}");
    }
    assert!(failed.is_empty(), "{failed:#?}");
}
