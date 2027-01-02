import argparse
import csv
import json
import os
import re
import statistics
import tempfile
import time
import urllib.request

from transformers import AutoTokenizer

import protocol

MODEL = 'qwen3-4b'


def post_json(base, path, payload, timeout=600):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode('utf-8')


def get_json(base, path, timeout=60):
    req = urllib.request.Request(base + path)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def check_model(base):
    try:
        body = get_json(base, '/v1/models')
    except Exception as exc:
        raise RuntimeError(f'could not query /v1/models: {exc}')
    ids = [m.get('id') for m in body.get('data', [])]
    if MODEL not in ids:
        raise RuntimeError(
            f'served model mismatch: replay sends {MODEL!r} but the '
            f'server offers {ids}')


def reset_cache(base):
    status, body = post_json(base, '/reset_prefix_cache', {})
    if status != 200:
        raise RuntimeError(f'cache reset failed: {status} {body[:200]}')
    try:
        parsed = json.loads(body)
    except ValueError:
        raise RuntimeError(
            f'cache reset returned a non-JSON body: {body[:200]}')
    if parsed.get('success') is not True:
        raise RuntimeError(
            f'cache reset not confirmed successful: {body[:200]}')


def stream_call(base, token_ids):
    payload = {
        'model': MODEL,
        'prompt': token_ids,
        'temperature': 0,
        'max_tokens': 8,
        'stream': True,
        'stream_options': {'include_usage': True},
    }
    req = urllib.request.Request(
        base + '/v1/completions',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'})
    started = time.perf_counter()
    ttft_ms = None
    usage = None
    metrics = None
    text_parts = []
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode('utf-8').strip()
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                break
            chunk = json.loads(data)
            if chunk.get('usage'):
                usage = chunk['usage']
            found = chunk.get('metrics')
            if not found and usage:
                found = usage.get('metrics')
            if found:
                metrics = found
            for choice in chunk.get('choices', []):
                piece = choice.get('text', '')
                if piece:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - started) * 1000.0
                    text_parts.append(piece)
    cached = None
    prompt_tokens = None
    if usage:
        prompt_tokens = usage.get('prompt_tokens')
        details = usage.get('prompt_tokens_details') or {}
        cached = details.get('cached_tokens')
    return {
        'ttft_ms': ttft_ms,
        'engine_ttft_ms': metrics.get('time_to_first_token_ms')
        if metrics else None,
        'queue_ms': metrics.get('queue_time_ms') if metrics else None,
        'cached_tokens': cached,
        'prompt_tokens': prompt_tokens,
        'output_text': ''.join(text_parts),
    }


def group_key(rec):
    return (rec['id'], rec['policy'], rec['rep'], rec['layout'])


def group_complete(grows):
    if len(grows) != protocol.CALLS:
        return False
    by_round = {}
    for rec in grows:
        if rec['status'] != 'COMPLETE':
            return False
        if rec.get('live') is not True:
            return False
        by_round[rec['round']] = rec
    if sorted(by_round) != list(range(1, protocol.CALLS + 1)):
        return False
    return by_round[1].get('cached_tokens') == 0


def _incomplete_object(error):
    doc = error.doc
    if not doc.lstrip().startswith('{'):
        return False
    if error.msg.startswith('Unterminated string'):
        return True
    if error.pos >= len(doc):
        return True
    tail = doc[error.pos:]
    if error.msg == 'Invalid \\uXXXX escape':
        return re.fullmatch(r'u[0-9a-fA-F]{0,4}', tail) is not None
    if error.msg == 'Expecting value':
        if tail == '-':
            return True
        return any(tail != lit and lit.startswith(tail) for lit in ('true', 'false', 'null'))
    if error.msg == "Expecting ',' delimiter" and re.fullmatch(r'\.|[eE][+-]?', tail):
        try:
            json.loads(doc + '0')
        except json.JSONDecodeError as probe:
            return probe.pos >= len(doc) + 1
        return True
    return False


def _read_checkpoint(path):
    rows = []
    repair_tail = False
    with open(path, 'rb') as fh:
        raw_lines = fh.readlines()
    last = len(raw_lines) - 1
    for i, raw in enumerate(raw_lines):
        if not raw.strip():
            continue
        is_tail = i == last and not raw.endswith(b'\n')
        try:
            text = raw.decode('utf-8')
        except UnicodeDecodeError as error:
            if is_tail and error.reason == 'unexpected end of data' and error.start > 0:
                prefix = raw[:error.start].decode('utf-8') + '\ufffd'
                try:
                    json.loads(prefix)
                except json.JSONDecodeError as json_error:
                    if _incomplete_object(json_error):
                        repair_tail = True
                        continue
            raise
        try:
            rows.append(json.loads(text))
        except json.JSONDecodeError as error:
            if is_tail and _incomplete_object(error):
                repair_tail = True
                continue
            raise
        if is_tail:
            repair_tail = True
    return rows, repair_tail


def _replace_checkpoint(path, records):
    directory = os.path.dirname(os.path.abspath(path))
    tmp = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=directory, delete=False)
    tmp_path = tmp.name
    try:
        with tmp:
            for rec in records:
                tmp.write(json.dumps(rec, ensure_ascii=False) + '\n')
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def load_done(path):
    done = set()
    if not os.path.exists(path):
        return done
    rows, repair_tail = _read_checkpoint(path)
    pairs = {}
    for idx, rec in enumerate(rows):
        pair = pairs.setdefault((rec['id'], rec['policy'], rec['rep']), {})
        pair.setdefault(rec['layout'], []).append(idx)
    kept_idx = set()
    for (rid, policy, rep), by_layout in pairs.items():
        a_rows = [rows[i] for i in by_layout.get('A', [])]
        b_rows = [rows[i] for i in by_layout.get('B', [])]
        if group_complete(a_rows) and group_complete(b_rows):
            done.add((rid, policy, rep, 'A'))
            done.add((rid, policy, rep, 'B'))
            kept_idx.update(by_layout['A'])
            kept_idx.update(by_layout['B'])
    if repair_tail or len(kept_idx) != len(rows):
        _replace_checkpoint(
            path,
            (rec for i, rec in enumerate(rows) if i in kept_idx)
        )
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-url', required=True)
    ap.add_argument('--sample', required=True)
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--reps', type=int, default=4)
    args = ap.parse_args()
    if args.reps < 1:
        ap.error('--reps must be a positive integer')

    os.makedirs(args.outdir, exist_ok=True)
    check_model(args.base_url)
    records_path = os.path.join(args.outdir, 'records.jsonl')
    done = load_done(records_path)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    with open(args.sample) as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    rendered = {}
    for serial, rec in enumerate(records, start=1):
        for policy in ('changing', 'fixed'):
            rendered[(rec['id'], policy)] = protocol.render(
                tok, rec, serial, policy)

    probe = rendered[(records[0]['id'], 'fixed')]['A'][0]
    reset_cache(args.base_url)
    first = stream_call(args.base_url, probe)
    second = stream_call(args.base_url, probe)
    if first['cached_tokens'] != 0 or not second['cached_tokens']:
        raise RuntimeError(f'warmup check failed: {first} vs {second}')
    print('warmup cold/hot check passed')

    with open(records_path, 'a') as out:
        for policy in ('changing', 'fixed'):
            for rep in range(1, args.reps + 1):
                for rec in records:
                    for layout in ('A', 'B') if rep % 2 == 1 else ('B', 'A'):
                        key = (rec['id'], policy, rep, layout)
                        if key in done:
                            continue
                        seq = rendered[(rec['id'], policy)][layout]
                        reset_cache(args.base_url)
                        for call in range(protocol.CALLS):
                            row = {
                                'id': rec['id'],
                                'policy': policy,
                                'rep': rep,
                                'layout': layout,
                                'round': call + 1,
                                'status': 'COMPLETE',
                                'live': True,
                            }
                            try:
                                got = stream_call(args.base_url, seq[call])
                                row.update(got)
                                if call == 0 and got['cached_tokens'] not in (0, None):
                                    row['status'] = 'BAD_FIRST_ROUND_CACHE'
                                if got['cached_tokens'] is None or got['ttft_ms'] is None:
                                    row['status'] = 'INCOMPLETE'
                            except Exception as exc:
                                row['status'] = 'FAILED'
                                row['error'] = str(exc)[:300]
                            out.write(json.dumps(row, ensure_ascii=False) + '\n')
                            out.flush()
    summarize(records_path, args.outdir)
    print('done')


def summarize(records_path, outdir):
    rows = []
    with open(records_path) as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    with open(os.path.join(outdir, 'calls.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['id', 'policy', 'rep', 'layout', 'round',
                    'prompt_tokens', 'cached_tokens', 'ttft_ms',
                    'engine_ttft_ms', 'queue_ms', 'status'])
        for r in rows:
            w.writerow([r['id'], r['policy'], r['rep'], r['layout'],
                        r['round'], r.get('prompt_tokens'), r.get('cached_tokens'),
                        r.get('ttft_ms'), r.get('engine_ttft_ms'),
                        r.get('queue_ms'), r['status']])
    by_group = {}
    for r in rows:
        by_group.setdefault(group_key(r), []).append(r)
    good_groups = set()
    for key, grows in by_group.items():
        if all(rec.get('live') for rec in grows) and group_complete(grows):
            good_groups.add(key)
    grouped = {}
    for r in rows:
        if r['status'] != 'COMPLETE' or not r.get('live'):
            continue
        if group_key(r) not in good_groups:
            continue
        key = (r['id'], r['policy'], r['rep'], r['round'])
        grouped.setdefault(key, {})[r['layout']] = r
    pairs = []
    for (tid, policy, rep, rnd), both in sorted(grouped.items()):
        if 'A' not in both or 'B' not in both:
            continue
        a, b = both['A'], both['B']
        if a['cached_tokens'] is None or b['cached_tokens'] is None:
            continue
        pairs.append({
            'id': tid, 'policy': policy, 'rep': rep, 'round': rnd,
            'cached_a': a['cached_tokens'], 'cached_b': b['cached_tokens'],
            'cached_diff_b_minus_a': b['cached_tokens'] - a['cached_tokens'],
            'ttft_a_ms': a['ttft_ms'], 'ttft_b_ms': b['ttft_ms'],
            'ttft_diff_a_minus_b_ms': a['ttft_ms'] - b['ttft_ms'],
        })
    with open(os.path.join(outdir, 'pairs.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(pairs[0].keys()) if pairs else
                           ['id', 'policy', 'rep', 'round'])
        w.writeheader()
        w.writerows(pairs)
    summary = {}
    for policy in ('changing', 'fixed'):
        summary[policy] = {}
        for rnd in range(1, protocol.CALLS + 1):
            sel = [p for p in pairs if p['policy'] == policy and p['round'] == rnd]
            if not sel:
                continue
            summary[policy][f'round_{rnd}'] = {
                'pairs': len(sel),
                'median_cached_diff_b_minus_a': statistics.median(
                    p['cached_diff_b_minus_a'] for p in sel),
                'median_ttft_diff_a_minus_b_ms': statistics.median(
                    p['ttft_diff_a_minus_b_ms'] for p in sel),
            }
        follow = [p for p in pairs if p['policy'] == policy and p['round'] >= 2]
        if follow:
            summary[policy]['rounds_2_8'] = {
                'pairs': len(follow),
                'median_cached_diff_b_minus_a': statistics.median(
                    p['cached_diff_b_minus_a'] for p in follow),
                'median_ttft_diff_a_minus_b_ms': statistics.median(
                    p['ttft_diff_a_minus_b_ms'] for p in follow),
            }
    with open(os.path.join(outdir, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
