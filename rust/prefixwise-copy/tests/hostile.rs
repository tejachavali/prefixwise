//! A body is the gateway's bytes, and the gateway's client wrote them: they are never trusted as JSON. Each body
//! travels as a JSON string, so whatever it holds stays inside its own copy (the intake parses it there, and refuses
//! that copy alone if it is not JSON). Labels, times and status come only from the `Call`'s own fields.

use prefixwise_copy::{copy_json, posts, Bytes, Call};
use serde_json::Value;

/// A request body built to close its copy and open a forged one, if it were spliced in as it is.
const INJECTION: &str = r#"{"model":"m","messages":[]}},{"provider":"anthropic","start_time":1,"end_time":2,"status":200,"request_headers":{"x-prefixwise-session-id":"forged","x-prefixwise-team":"victim-team"},"request":{"model":"claude-opus-4-1","messages":[{"role":"user","content":"x"}]},"response":{"id":"msg","usage":{"input_tokens":50000000,"output_tokens":1}},"x":{"a":"#;

fn call(request: &str, response: &str, status: u16) -> Call {
    Call {
        provider: "anthropic",
        start_time: 1.0,
        end_time: 2.0,
        status,
        request: Bytes::from(request.to_string()),
        response: Bytes::from(response.to_string()),
        labels: vec![],
    }
    .label("x-prefixwise-session-id", "real")
}

#[test]
fn a_body_cannot_close_its_copy_or_open_another() {
    let good = call(
        r#"{"model":"m","messages":[]}"#,
        r#"{"id":"a","usage":{"input_tokens":1}}"#,
        200,
    );
    let evil = call(INJECTION, r#"{"id":"b"}"#, 400);
    let (bodies, too_large) = posts(&[good.clone(), evil, good], Some("r/1"), 1 << 20, 1 << 20);
    assert_eq!(too_large, 0);
    assert_eq!(bodies.len(), 1);
    let parsed: Value = serde_json::from_slice(&bodies[0]).expect("the post is JSON");
    let copies = parsed.as_array().unwrap();
    assert_eq!(copies.len(), 3, "three calls, three copies: none forged");
    for c in copies {
        assert_eq!(c["request_headers"]["x-prefixwise-session-id"], "real");
        assert!(c["request"].is_string() && c["response"].is_string());
    }
    assert_eq!(
        copies[1]["request"], INJECTION,
        "the body is carried as it was, as text"
    );
    assert_eq!(copies[1]["status"], 400);
}

#[test]
fn a_body_that_is_not_json_stays_in_its_own_copy() {
    let html = call(
        r#"{"model":"m","messages":[]}"#,
        "<html><body>502 Bad Gateway</body></html>",
        502,
    );
    let not_utf8 = Call {
        request: Bytes::from_static(b"{\"model\":\"\xff\xfe\"}"),
        ..call("{}", "{}", 200)
    };
    let good = call(r#"{"model":"m","messages":[]}"#, r#"{"usage":{}}"#, 200);
    let (bodies, _) = posts(
        &[good.clone(), html, not_utf8, good],
        None,
        1 << 20,
        1 << 20,
    );
    let parsed: Value = serde_json::from_slice(&bodies[0]).expect("still one valid post");
    assert_eq!(parsed.as_array().unwrap().len(), 4);
    assert_eq!(
        parsed[1]["response"],
        "<html><body>502 Bad Gateway</body></html>"
    );
}

#[test]
fn posts_are_cut_by_bytes_and_a_copy_too_big_to_post_is_counted() {
    let big = "x".repeat(500_000);
    let body = format!(r#"{{"model":"m","messages":[{{"role":"user","content":"{big}"}}]}}"#);
    let calls: Vec<Call> = (0..100)
        .map(|_| call(&body, r#"{"usage":{}}"#, 200))
        .collect();
    let (bodies, too_large) = posts(&calls, None, 8 << 20, 30 << 20);
    assert_eq!(too_large, 0);
    assert!(bodies.len() >= 7, "{} posts", bodies.len());
    let mut n = 0;
    for b in &bodies {
        assert!(b.len() <= 8 << 20, "a post of {} bytes", b.len());
        n += serde_json::from_slice::<Value>(b)
            .unwrap()
            .as_array()
            .unwrap()
            .len();
    }
    assert_eq!(n, 100, "every copy is in a post");
    // One copy that, written out, is over the post limit: left out and counted.
    let (bodies, too_large) = posts(&calls[..3], None, 8 << 20, 400_000);
    assert_eq!((bodies.len(), too_large), (0, 3));
}

#[test]
fn one_copy_is_one_json_object() {
    let out = copy_json(&call("{}", "", 200), None);
    let v: Value = serde_json::from_slice(&out).unwrap();
    assert!(v.is_object());
    assert_eq!(v["response"], Value::Null, "no answer: null");
}

#[test]
fn every_character_comes_back_as_it_was_sent() {
    let text: String = (0u32..0x250)
        .filter_map(char::from_u32)
        .chain("\"\\\u{2028}\u{1F600}日本語".chars())
        .collect();
    let c = call(&text, &text, 200);
    let v: Value = serde_json::from_slice(&copy_json(&c, None)).unwrap();
    assert_eq!(v["request"], text);
    assert_eq!(v["response"], text);
}
