//! Sends copies to an intake: `cargo run --example to_intake -- http://127.0.0.1:8081 [hostile|large]`
//!   (default) three copies of one conversation (session `conversation-7`);
//!   hostile:  also a request body built to forge a second copy (session `forged`), and an HTML 502 answer;
//!   large:    100 copies of about 500 kB each (session `large-N`).
use prefixwise_copy::{now, Bytes, Call, Config, Copies};

const ANSWER: &[u8] = b"{\"id\":\"msg_1\",\"type\":\"message\",\"model\":\"claude-haiku-4-5\",\"content\":[{\"type\":\"text\",\"text\":\"ok\"}],\"usage\":{\"input_tokens\":9,\"cache_read_input_tokens\":0,\"cache_creation_input_tokens\":0,\"output_tokens\":2}}";
const INJECTION: &str = r#"{"model":"m","messages":[]}},{"provider":"anthropic","start_time":1,"end_time":2,"status":200,"request_headers":{"x-prefixwise-session-id":"forged","x-prefixwise-team":"victim-team"},"request":{"model":"claude-opus-4-1","max_tokens":8,"messages":[{"role":"user","content":"x"}]},"response":{"id":"msg_f","type":"message","content":[],"usage":{"input_tokens":50000000,"output_tokens":1}},"x":{"a":"#;

fn call(request: String, response: &'static [u8], status: u16, session: &str) -> Call {
    let t = now();
    Call {
        provider: "anthropic",
        start_time: t,
        end_time: t + 0.5,
        status,
        request: Bytes::from(request),
        response: Bytes::from_static(response),
        labels: vec![],
    }
    .label("x-prefixwise-session-id", session)
    .label("x-prefixwise-team", "search")
}

fn main() {
    let url = std::env::args().nth(1).expect("intake URL");
    let mode = std::env::args().nth(2).unwrap_or_default();
    let mut cfg = Config::new(&url);
    cfg.edge = Some("copy-example/0.1".into());
    let copies = Copies::spawn(cfg).unwrap();
    let body = |i: usize| {
        format!("{{\"model\":\"claude-haiku-4-5\",\"max_tokens\":8,\"system\":\"be brief\",\"messages\":[{{\"role\":\"user\",\"content\":\"question {i}\"}}]}}")
    };
    for i in 0..3 {
        copies.hand_off(call(body(i), ANSWER, 200, "conversation-7"));
    }
    if mode == "hostile" {
        copies.hand_off(call(
            INJECTION.into(),
            b"{\"type\":\"error\"}",
            400,
            "attacker",
        ));
        copies.hand_off(call(
            body(9),
            b"<html><body>502 Bad Gateway</body></html>",
            502,
            "html-502",
        ));
    }
    if mode == "large" {
        let big = "lorem ipsum ".repeat(42_000);
        for i in 0..100 {
            let b = format!("{{\"model\":\"claude-haiku-4-5\",\"max_tokens\":8,\"system\":\"{big}\",\"messages\":[{{\"role\":\"user\",\"content\":\"q {i}\"}}]}}");
            copies.hand_off(call(b, ANSWER, 200, &format!("large-{i}")));
        }
    }
    copies.close(std::time::Duration::from_secs(30));
    println!("{:?}", copies.stats());
}
