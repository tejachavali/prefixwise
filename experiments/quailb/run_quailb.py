"""Run Quail's QUAIL-B runner (bench.quailb) with recording hooks; GPU pod only.

Run from the Quail checkout with its venv:
    QB_OUT=DIR python run_quailb.py --sf 0.1 --only BIO-4 --model qwen3-4b-fp8 \
        --device h100-sxm --backend stock_vllm --output-dir DIR/quailb

Hooks (all outside the timed window, except the opt-in KV events):
- DIR/window.json: epoch time around run_query and the runtime it reported.
- DIR/vllm_capacity.json: vLLM's KV capacity (tokens, blocks, block size).
- DIR/requests.pkl (QB_RECORD=1): every filter and join call stock vLLM made,
  in order, with prompt texts, pairs and answers, for the packing replay.
- QB_KV_EVENTS=tcp://*:5557: vLLM publishes KV cache events over ZMQ.
"""

import atexit
import json
import os
import pickle
import sys
import time
from pathlib import Path

import bench.quailb as qb
import quail.baselines.execution as qe
import quail.baselines.vllm as qv

OUT = Path(os.environ["QB_OUT"])
OUT.mkdir(parents=True, exist_ok=True)
CALLS = []

if os.environ.get("QB_KV_EVENTS"):
    _llm_kwargs = qv.VLLMEngine.llm_kwargs

    def llm_kwargs(self, spec, device=None):
        kwargs = _llm_kwargs(self, spec, device)
        config = {"enable_kv_cache_events": True, "publisher": "zmq",
                  "endpoint": os.environ["QB_KV_EVENTS"], "topic": "kv"}
        try:
            from vllm.config import KVEventsConfig
            config = KVEventsConfig(**config)
        except ImportError:  # older layout: EngineArgs takes the dict
            pass
        kwargs["kv_events_config"] = config
        return kwargs

    qv.VLLMEngine.llm_kwargs = llm_kwargs

_capacity = qv._capacity


def capacity(llm):
    value = _capacity(llm)
    (OUT / "vllm_capacity.json").write_text(json.dumps(value, indent=2))
    return value


qv._capacity = capacity

if os.environ.get("QB_RECORD"):
    _filter = qe.operator_at_a_time_filter
    _join = qe.run_join_grouped

    def operator_at_a_time_filter(client, sampling_params, bodies, questions,
                                  read_answer, **kwargs):
        result = _filter(client, sampling_params, bodies, questions,
                         read_answer, **kwargs)
        CALLS.append({"kind": "filter", "body_texts": kwargs.get("body_texts"),
                      "question_texts": kwargs.get("question_texts"),
                      "answers": result["answers"], "stages": result["stages"],
                      "wall_s": result["wall_s"],
                      "prompt_tokens": result["prompt_tokens"],
                      "cached_tokens": result["cached_tokens"]})
        return result

    def run_join_grouped(client, sampling_params, prefixes, suffixes,
                         read_answer, **kwargs):
        result = _join(client, sampling_params, prefixes, suffixes,
                       read_answer, **kwargs)
        pairs = kwargs.get("pairs") or [(a, s) for a in range(len(prefixes))
                                        for s in range(len(suffixes))]
        CALLS.append({"kind": "join", "prefix_texts": kwargs.get("prefix_texts"),
                      "suffix_texts": kwargs.get("suffix_texts"), "pairs": pairs,
                      "submission": result["submission"], "answers": result["answers"],
                      "allowed_token_ids": list(sampling_params.allowed_token_ids or []),
                      "true_ids": sorted(getattr(read_answer, "keywords", {}).get("true_ids", ())),
                      "wall_s": result["wall"], "prompt_tokens": result["prompt_tokens"],
                      "cached_tokens": result["cached_tokens"]})
        return result

    qe.operator_at_a_time_filter = operator_at_a_time_filter
    qe.run_join_grouped = run_join_grouped

    @atexit.register
    def _dump():
        with open(OUT / "requests.pkl", "wb") as f:
            pickle.dump(CALLS, f, protocol=5)

_run_query, _run_output = qb.run_query, qb.run_output
ANSWERED = {}


def run_output(result, info, tables):
    # run_query calls this right after query.run(); the reported runtime ends
    # when it returns (it includes this answer-preparation time)
    output = _run_output(result, info, tables)
    ANSWERED["t"] = time.time()
    return output


def run_query(session, spec, tables):
    started = time.time()
    output = _run_query(session, spec, tables)
    (OUT / "window.json").write_text(json.dumps({
        "query": spec.id, "call_start": started, "call_end": ANSWERED["t"],
        "returned": time.time(), "runtime_s": output.runtime_s}, indent=2))
    return output


qb.run_query, qb.run_output = run_query, run_output

if __name__ == "__main__":
    sys.argv[0] = "bench.quailb"
    qb.main()
