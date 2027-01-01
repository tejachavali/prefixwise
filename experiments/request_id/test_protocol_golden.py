import json
import sys

sys.path.insert(0, '/swe')

from transformers import AutoTokenizer

from prepare_traces import conversation, encode
from protocol import lcp, render


def synthetic_record():
    tc = {
        'id': 'chatcmpl-tool-0123456789abcdef01',
        'type': 'function',
        'function': {'name': 'bash', 'arguments': '{"command": "grep -rn \\"中文 關鍵字\\" /testbed --include=\\"*.py\\" | head -5"}'},
    }
    msgs = [
        {'role': 'system', 'content': 'You are a helpful assistant that can interact with a computer to solve tasks.'},
        {'role': 'user', 'content': 'Fix the failing test.'},
    ]
    for _ in range(7):
        msgs.append({'role': 'assistant', 'content': '', 'tool_calls': [tc]})
        msgs.append({'role': 'tool', 'content': 'src/app.py:12: 中文 關鍵字 found'})
    msgs.append({'role': 'assistant', 'content': 'Done.'})
    return conversation({'trajectory_id': 'synthetic', 'messages': msgs})


def lengths(per):
    return [len(p) for p in per['A']], [len(p) for p in per['B']]


def main():
    tok = AutoTokenizer.from_pretrained(sys.argv[1])
    recs = [json.loads(l) for l in open(sys.argv[2]) if l.strip()]

    per = render(tok, recs[0], 1, 'changing')
    assert lcp(per['A'][0], per['A'][1]) == 27, lcp(per['A'][0], per['A'][1])

    per23 = render(tok, recs[22], 23, 'changing')
    assert max(len(p) for p in per23['A']) == 71020
    per95 = render(tok, recs[95], 96, 'changing')
    assert max(len(p) for p in per95['A']) == 29605

    syn = synthetic_record()
    per_syn = render(tok, syn, 1, 'fixed')
    expected = [66, 171, 276, 381, 486, 591, 696, 801]
    la, lb = lengths(per_syn)
    assert la == expected, la
    assert lb == expected, lb

    for record in (syn, recs[0]):
        back = json.loads(encode(record))
        direct = render(tok, record, 1, 'fixed')
        returned = render(tok, back, 1, 'fixed')
        assert direct['A'] == returned['A'] and direct['B'] == returned['B']
    print('golden tests passed')


if __name__ == '__main__':
    main()
