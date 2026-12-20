"""Count the BIO-4 (QUAIL-B, SF 0.1) join requests stock vLLM sends, on CPU.

Reads the published corpus tables and, for the "what-if" plan, the published
Qwen3-32B reference labels (the 4B model's own filter answers need a GPU).
The join plan follows Quail's request backend (quail/baselines/execution.py,
_execute_joins at commit 1a9964cf): anchor = reports, anchor-major order,
"full" join semantics, so join 2 only sees reports that matched in join 1.

The prompt text is a reconstruction of Quail's Rust lowering
(crates/quail-planner/src/prompts/mod.rs, render_join_frame / join_label) and
Qwen3 chat turn (quail/specs/prompts.py); token counts are estimates (+-few
tokens per request). The GPU run records the real prompts.

    python -I build_requests.py --data DIR --tokenizer tokenizer.json
"""

import argparse
import json
from pathlib import Path

TURN_PREFIX = ("<|im_start|>system\nYou are an expert at text analysis<|im_end|>\n"
               "<|im_start|>user\n")
TURN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
QUESTION = ("Does the medical report in DOCUMENT 0 describe the reaction in "
            "DOCUMENT 1 as something the patient experienced?")
ANCHOR_FRAME = ("\n\n(The document above is DOCUMENT 0.)\n\n"
                "Evaluate TRUE or FALSE for the following question: " + QUESTION)
PARTNER_LABEL = "\n\nDOCUMENT 1:\n"
TAIL = "\nANSWER:" + TURN_SUFFIX

# Published in the blog post (2026-12-14); used only for comparison.
BLOG = {"reports": 500, "terms": 1127, "join_requests": 248_198,
        "mean_request_tokens": 3_965, "kv_cache_tokens": 480_000}


def join_plan(serious, neuro, cardio, experienced):
    """Return the (report, term) pairs of join 1 and join 2, in submit order.

    serious/neuro/cardio map id -> filter answer; experienced maps
    (report, term) -> join answer (missing = False).
    """
    reports = [r for r, ok in serious.items() if ok]
    n_terms = [t for t, ok in neuro.items() if ok]
    c_terms = [t for t, ok in cardio.items() if ok]
    join1 = [(r, t) for r in reports for t in n_terms]
    matched = sorted({r for r, t in join1 if experienced.get((r, t), False)},
                     key=reports.index)
    join2 = [(r, t) for r in matched for t in c_terms]
    return {"reports": reports, "n_terms": n_terms, "c_terms": c_terms,
            "matched": matched, "join1": join1, "join2": join2}


def prefix_reuse(pairs, prefix_tokens, suffix_tokens):
    """Tokens sent vs tokens that must be computed if each prefix is cached once."""
    sent = sum(prefix_tokens[r] + suffix_tokens[t] for r, t in pairs)
    must = (sum(prefix_tokens[r] for r in {r for r, _ in pairs})
            + sum(suffix_tokens[t] for _, t in pairs))
    return {"prompt_tokens": sent, "must_compute": must, "cacheable": sent - must}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    reports = pq.read_table(args.data / "reports.parquet", columns=["id", "report"]).to_pydict()
    terms = pq.read_table(args.data / "terms.parquet", columns=["id", "term"]).to_pydict()
    tok = Tokenizer.from_file(args.tokenizer)
    enc = lambda texts: [len(tok.encode(t, add_special_tokens=False).ids) for t in texts]
    prefix = dict(zip(reports["id"], enc([TURN_PREFIX + r + ANCHOR_FRAME for r in reports["report"]])))
    report_only = dict(zip(reports["id"], enc(reports["report"])))
    suffix = dict(zip(terms["id"], enc([PARTNER_LABEL + t + TAIL for t in terms["term"]])))

    def labels(name, two_sided=False):
        t = pq.read_table(args.data / f"{name}.parquet",
                          columns=["left_id", "right_id", "answer"]).to_pydict()
        if two_sided:
            return {(l, r): a for l, r, a in zip(t["left_id"], t["right_id"], t["answer"])}
        return dict(zip(t["left_id"], t["answer"]))

    serious = labels("report_describes_serious_adverse_event")
    neuro = labels("reaction_is_neurological")
    cardio = labels("reaction_is_cardiovascular")
    experienced = labels("report_experienced_reaction", two_sided=True)
    # keep the corpus order, as Quail's survivors lists do
    serious = {r: serious[r] for r in reports["id"]}
    neuro = {t: neuro[t] for t in terms["id"]}
    cardio = {t: cardio[t] for t in terms["id"]}
    plan = join_plan(serious, neuro, cardio, experienced)
    pairs = plan["join1"] + plan["join2"]
    reuse1 = prefix_reuse(plan["join1"], prefix, suffix)
    reuse2 = prefix_reuse(plan["join2"], prefix, suffix)
    sent = reuse1["prompt_tokens"] + reuse2["prompt_tokens"]
    suffix_mean = sum(suffix[t] for _, t in pairs) / len(pairs)
    mean_report = sum(report_only.values()) / len(report_only)

    out = {
        "reports": len(reports["id"]), "terms": len(terms["id"]),
        "mean_report_tokens_all_500": round(mean_report, 1),
        "mean_join_prefix_tokens_all_500": round(sum(prefix.values()) / len(prefix), 1),
        "mean_join_suffix_tokens": round(suffix_mean, 1),
        "reports_per_480k_kv_tokens": round(BLOG["kv_cache_tokens"] / (sum(prefix.values()) / len(prefix)), 1),
        "what_if_32b_labels": {
            "serious_reports": len(plan["reports"]), "neuro_terms": len(plan["n_terms"]),
            "cardio_terms": len(plan["c_terms"]), "reports_matched_in_join1": len(plan["matched"]),
            "join1_requests": len(plan["join1"]), "join2_requests": len(plan["join2"]),
            "join_requests": len(pairs),
            "mean_request_tokens": round(sent / len(pairs), 1),
            "join1_reuse": reuse1, "join2_reuse": reuse2,
            "cacheable_share": round((reuse1["cacheable"] + reuse2["cacheable"]) / sent, 4),
        },
        "blog": BLOG,
        # With every serious report matching in join 1, count = R * (N + C).
        "blog_count_factorizations_R_times_NplusC": [
            (r, BLOG["join_requests"] // r) for r in range(1, 501)
            if BLOG["join_requests"] % r == 0 and BLOG["join_requests"] // r <= 2 * 1127],
    }
    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
