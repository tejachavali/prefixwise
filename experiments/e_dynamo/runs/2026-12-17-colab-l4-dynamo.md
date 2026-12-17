# Dynamo 1.7.1, two real vLLM workers, Colab L4, 2026-12-17: PASS

Run on Colab (one NVIDIA L4, 23 GB, driver 580.82.07, CUDA 13.0), Python 3.12.3 venv.
`ai-dynamo[vllm]==1.7.1` (vLLM 0.33.0, torch 2.14.0, nixl 1.5.0). Prefixwise v0.18.0 (eb598d9) plus
the two Dynamo commits (released in 0.19.0). Model Qwen/Qwen3-1.7B, 5 reps per arm.
[`e_dynamo.py`](../e_dynamo.py), run with `VLLM_USE_FLASHINFER_SAMPLER=0` exported
(the script now sets it). Raw: [json](2026-12-17-colab-l4-dynamo.json).

Setup: Dynamo's frontend (round-robin, file discovery) in front of two `dynamo.vllm` workers on the
one GPU (0.42 each), vLLM KV events on tcp://*:20080 and *:20081. Prefixwise in-process,
`--engine dynamo`, both streams. Each turn pinned with `x-dynamo-worker-instance-id`; which worker
served it is Dynamo's own answer (`nvext.worker_id`).

| check | result |
|---|---|
| every turn served by the pinned worker (Dynamo's answer) | 35/35 |
| moved (session header; turn 1 on A, turn 2 on B): turn 2 confirmed `routing_miss` | **5/5** |
| moved, turn 3 on B again: no `routing_miss`/`evicted` (all `none`) | 5/5 |
| stayed (turns 1-2 on A): turn 2 no `routing_miss`/`evicted` (all `none`) | 5/5 |
| noheader (no session header, A then B): no confirmed claim (all `unknown`) | 5/5 |

Evidence on a moved turn 2, as printed: "confirmed: served by 127.0.0.1:20081, while 127.0.0.1:20080,
which served this session's previous request, still held the prefix (99 of its blocks resident; KV
events). Route each session to the same cache".

What this shows: behind Dynamo's frontend, with real vLLM workers, Prefixwise sends no body
`session_id` (Dynamo would refuse it), its `vllm_xargs` reaches vLLM, the session Dynamo reads from
`x-dynamo-session-id` is on the workers' KV events, and a turn Dynamo sent to the other worker is
confirmed as a routing miss, with no false claim on turns that stayed or with no session header.

Not shown: Dynamo's KV router choosing the worker (turns were pinned, round-robin frontend); Claude
Code's or Codex's session headers (only `x-dynamo-session-id` was sent); prefill/decode
disaggregation; Kubernetes. One small model, one GPU, 5 reps.

Getting there (runs 1 to 4, setup only, none reached the test): Colab's Python 3.13 (Dynamo needs
3.11 or 3.12); `uv pip install` without `--python` went to the system Python; two workers downloading
the model at once raced on the Hugging Face cache lock; FlashInfer's sampler JIT build needs `ninja`,
absent on Colab. The script now downloads the model first and sets the sampler variable.
