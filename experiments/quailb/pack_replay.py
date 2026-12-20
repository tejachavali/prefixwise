"""Replay stock vLLM's recorded BIO-4 requests, packing k join questions per prompt.

The blog's packing script is not public; this is our reconstruction of the
idea ("eight questions per prompt", each answer one token per decode step).
It replays the filters and the join pairs stock vLLM sent (a paired replay:
same pairs, same order), on vLLM booted with Quail's tuned settings.
--pack 1 is the unpacked control (the blog's paired-replay stock vLLM, 567.6 s).

    python pack_replay.py --requests DIR/requests.pkl --pack 8 --out DIR2
"""

import argparse
import json
import os
import pickle
import time
from pathlib import Path

ANCHOR_NOTE = "\n\n(The document above is DOCUMENT 0.)"
PACKED_QUESTION = (
    "\n\nBelow are DOCUMENTS 1 to {n}, each a reaction. For each one, in order, "
    "evaluate TRUE or FALSE for the following question: Does the medical report "
    "in DOCUMENT 0 describe that reaction as something the patient experienced? "
    "Give one answer per document, in order.")


def split_suffixes(suffixes):
    """Split join suffix texts into (common label, terms, common tail)."""
    common = os.path.commonprefix(suffixes)
    label = common[:common.rfind("\n") + 1]  # label ends with a newline
    m = len(os.path.commonprefix([s[::-1] for s in suffixes]))
    tail = suffixes[0][len(suffixes[0]) - m:]
    tail = tail[tail.find("\n"):]  # tail starts at its first newline
    return label, [s[len(label):len(s) - len(tail)] for s in suffixes], tail


def chunks_by_anchor(pairs, k):
    """Group pair indices into runs of <= k with one anchor each, in order."""
    chunks = []
    for i, (anchor, _) in enumerate(pairs):
        if chunks and pairs[chunks[-1][0]][0] == anchor and len(chunks[-1]) < k:
            chunks[-1].append(i)
        else:
            chunks.append([i])
    return chunks


def packed_prompt(prefix_text, terms, tail):
    """The report part of the stock prefix, then k numbered terms, then the tail."""
    cut = prefix_text.rfind("\n\n(The document above is DOCUMENT")
    if cut <= 0:
        raise ValueError("join prefix has no anchor note; Quail's prompt layout changed")
    report = prefix_text[:cut]
    docs = "".join(f"\n\nDOCUMENT {j}:\n{t}" for j, t in enumerate(terms, 1))
    return report + ANCHOR_NOTE + PACKED_QUESTION.format(n=len(terms)) + docs + tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True, type=Path)
    ap.add_argument("--pack", type=int, default=8)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    calls = pickle.loads(args.requests.read_bytes())

    from vllm import LLM, SamplingParams

    from quail.baselines.vllm import VLLMEngine, _capacity, register_gigatoken
    from quail.specs import DEVICES, MODELS
    from quail.specs.files import resolve_model_path

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    register_gigatoken()
    spec, device = MODELS["qwen3-4b-fp8"], DEVICES["h100-sxm"]
    llm = LLM(model=resolve_model_path(spec.hf_name, spec.revision),
              **VLLMEngine().llm_kwargs(spec, device))
    join0 = next(c for c in calls if c["kind"] == "join")
    allowed, true_ids = join0["allowed_token_ids"], set(join0["true_ids"])

    def params(n):
        return SamplingParams(temperature=0.0, max_tokens=n, min_tokens=n,
                              allowed_token_ids=allowed, detokenize=False)

    llm.generate(["TRUE"], params(1), use_tqdm=False)  # warm-up, as Quail's boot
    llm.reset_prefix_cache()
    stats = {"pack": args.pack, "requests": 0, "prompt_tokens": 0,
             "cached_tokens": 0, "join_answers": 0, "join_agree": 0, "phases": []}

    def generate(prompts, sp):
        outs = llm.generate(prompts, sp, use_tqdm=False)
        stats["requests"] += len(outs)
        stats["prompt_tokens"] += sum(len(o.prompt_token_ids) for o in outs)
        stats["cached_tokens"] += sum(o.num_cached_tokens or 0 for o in outs)
        return outs

    started = time.time()
    for call in calls:
        t0 = time.time()
        if call["kind"] == "filter":
            # same stages and survivors as the recorded run
            active = list(range(len(call["body_texts"])))
            for stage, question in enumerate(call["question_texts"]):
                generate([call["body_texts"][i] + question for i in active], params(1))
                active = [i for i in active if call["answers"][(i, stage)]]
        else:
            label, terms, tail = split_suffixes(call["suffix_texts"])
            pairs, prefixes = call["pairs"], call["prefix_texts"]
            if args.pack == 1:
                outs = generate([prefixes[a] + call["suffix_texts"][s] for a, s in pairs], params(1))
                got = [o.outputs[0].token_ids[0] in true_ids for o in outs]
            else:
                chunks = chunks_by_anchor(pairs, args.pack)
                # a chunk answers len(chunk) questions; vLLM takes one params per prompt
                outs = generate([packed_prompt(prefixes[pairs[c[0]][0]],
                                               [terms[pairs[i][1]] for i in c], tail)
                                 for c in chunks], [params(len(c)) for c in chunks])
                got = [t in true_ids for o in outs for t in o.outputs[0].token_ids]
            want = [bool(a) for a in call["answers"]]
            stats["join_answers"] += len(want)
            stats["join_agree"] += sum(g == w for g, w in zip(got, want))
        stats["phases"].append({"kind": call["kind"], "wall_s": round(time.time() - t0, 2)})
    ended = time.time()
    stats.update(runtime_s=round(ended - started, 2),
                 agreement_with_stock=round(stats["join_agree"] / max(1, stats["join_answers"]), 4),
                 capacity=_capacity(llm))
    (args.out / "window.json").write_text(json.dumps(
        {"call_start": started, "call_end": ended, "runtime_s": ended - started}))
    (args.out / "replay.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
