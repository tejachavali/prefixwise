//! Sends three copies to an intake: `cargo run --example to_intake -- http://127.0.0.1:8081`
use prefixwise_copy::{now, Bytes, Call, Config, Copies};
fn main() {
    let url = std::env::args().nth(1).expect("intake URL");
    let mut cfg = Config::new(&url);
    cfg.edge = Some("copy-example/0.1".into());
    let copies = Copies::spawn(cfg).unwrap();
    for i in 0..3 {
        let t = now();
        copies.hand_off(
            Call {
                provider: "anthropic",
                start_time: t,
                end_time: t + 0.5,
                status: 200,
                request: Bytes::from(format!("{{\"model\":\"claude-haiku-4-5\",\"max_tokens\":8,\"system\":\"be brief\",\"messages\":[{{\"role\":\"user\",\"content\":\"question {i}\"}}]}}")),
                response: Bytes::from_static(b"{\"id\":\"msg_1\",\"type\":\"message\",\"model\":\"claude-haiku-4-5\",\"content\":[{\"type\":\"text\",\"text\":\"ok\"}],\"usage\":{\"input_tokens\":9,\"cache_read_input_tokens\":0,\"cache_creation_input_tokens\":0,\"output_tokens\":2}}"),
                labels: vec![],
            }
            .label("x-prefixwise-session-id", "conversation-7")
            .label("x-prefixwise-team", "search"),
        );
    }
    copies.close(std::time::Duration::from_secs(5));
    println!("{:?}", copies.stats());
}
