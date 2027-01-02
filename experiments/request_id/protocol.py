import json
import sys
from statistics import median

CALLS = 8
CLOSING = 'Reply with only the word OK.'


def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def render(tok, record, serial, policy):
    out = {'A': [], 'B': []}
    for turn_idx, turn in enumerate(record['turns']):
        history = turn['messages']
        digit = turn_idx + 1 if policy == 'changing' else 1
        id_msg = {'role': 'user', 'content': f'Request ID: {digit}{serial:07d}'}
        closing = {'role': 'user', 'content': CLOSING}
        variants = {
            'A': history[:1] + [id_msg] + history[1:] + [closing],
            'B': history + [id_msg, closing],
        }
        for layout, msgs in variants.items():
            ids = tok.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True,
                enable_thinking=False)
            if not isinstance(ids, list):
                ids = ids['input_ids']
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
                ids = list(ids)
            out[layout].append(ids)
    return out


def analyze(tok, records100, records99):
    per23 = render(tok, records100[22], 23, 'changing')
    print('excluded #23 max input:', {
        'changing': max(len(p) for p in per23['A']),
        'fixed': max(len(p) for p in render(tok, records100[22], 23, 'fixed')['A']),
    })
    summary = {}
    for policy in ('changing', 'fixed'):
        pairs = 0
        followups = 0
        max_input = 0
        before = []
        after = []
        diffs = []
        for serial, rec in enumerate(records99, start=1):
            per = render(tok, rec, serial, policy)
            for call in range(CALLS):
                pairs += 1
                max_input = max(max_input, len(per['A'][call]), len(per['B'][call]))
                if call >= 1:
                    b = lcp(per['A'][call - 1], per['A'][call])
                    a = lcp(per['B'][call - 1], per['B'][call])
                    before.append(b)
                    after.append(a)
                    diffs.append(a - b)
                    followups += 1
        summary[policy] = {
            'pairs': pairs,
            'followup_pairs': followups,
            'max_input': max_input,
            'median_lcp_before': median(before),
            'median_lcp_after': median(after),
            'median_paired_diff': median(diffs),
        }
    print(json.dumps(summary, indent=2))


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(sys.argv[1])
    records100 = [json.loads(l) for l in open(sys.argv[2]) if l.strip()]
    records99 = [json.loads(l) for l in open(sys.argv[3]) if l.strip()]
    analyze(tok, records100, records99)


if __name__ == '__main__':
    main()
